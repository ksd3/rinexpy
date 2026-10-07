"""Station weather observations in RINEX 2, 3 and 4 MET files.

The record layouts are defined in RINEX 2.11 Tables A5 and A6, 3.05 Tables
A20 and A21 and 4.02 Tables A42 and A43. Times are in GPS time. Measurements
are seven characters wide, with up to eight values on the epoch line.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import datetime, timedelta
from functools import lru_cache
from typing import IO, Any

import numpy as np
import xarray as xr

from ._io import opener
from ._time import datetime_to_ns, normalize_interval, normalize_tlim, observation_bounds
from ._types import FileLike, MeasSelection, TimeLimit

_QUANTITIES = {
    "PR": ("Barometric pressure", "hPa"),
    "TD": ("Dry-bulb air temperature", "degC"),
    "HR": ("Relative humidity", "%"),
    "ZW": ("Zenith wet delay", "mm"),
    "ZD": ("Zenith hydrostatic delay", "mm"),
    "ZT": ("Zenith total delay", "mm"),
    "WD": ("Wind direction from which the wind blows", "degree"),
    "WS": ("Wind speed", "m/s"),
    "RI": ("Rain accumulation since the previous observation", "0.1 mm"),
    "HI": ("Hail detected since the previous observation", "1"),
}


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _sensor(head: str, label: str, sensors: dict[str, dict[str, Any]]) -> None:
    """Associate each sensor with the observable named in columns 58 and 59."""
    code = head[57:59].strip()
    if not code:
        return
    metadata = sensors.setdefault(code, {})
    if label == "SENSOR MOD/TYPE/ACC":
        if model := head[:20].strip():
            metadata["sensor_model"] = model
        if instrument := head[20:40].strip():
            metadata["sensor_type"] = instrument
        accuracy = _number(head[46:53])
        if accuracy is not None:
            metadata["sensor_accuracy"] = accuracy
    else:
        xyz = tuple(_number(head[i : i + 14]) for i in (0, 14, 28))
        # The format permits blanks and a zero vector for unknown positions.
        if None not in xyz and any(xyz):
            metadata["sensor_position_ecef_m"] = xyz
        height = _number(head[42:56])
        if height is not None:
            metadata["sensor_height_m"] = height


def _parse_header(stream: IO[str]) -> dict:
    """Read one MET header through END OF HEADER."""
    version = None
    marker_name = marker_number = ""
    interval = None
    declared = None
    codes: list[str] = []
    sensors: dict[str, dict[str, Any]] = {}
    provenance: dict[str, str] = {}
    for line in stream:
        label = line[60:80].strip()
        if label == "END OF HEADER":
            break
        head = line[:60]
        if label == "RINEX VERSION / TYPE":
            version = float(head[:9])
            if head[20] != "M" or not 2 <= version < 5:
                raise ValueError("expected a RINEX 2, 3 or 4 meteorological file")
        elif label == "MARKER NAME":
            marker_name = head.strip()
        elif label == "MARKER NUMBER":
            marker_number = head.strip()
        elif label == "PGM / RUN BY / DATE":
            provenance["program"] = head[:20].strip()
            provenance["agency"] = head[20:40].strip()
            provenance["creation_date"] = head[40:60].strip()
        elif label in ("DOI", "LICENSE OF USE", "STATION INFORMATION"):
            key = label.lower().replace(" ", "_")
            provenance[key] = (provenance.get(key, "") + "\n" + head.strip()).strip()
        elif label in ("SENSOR MOD/TYPE/ACC", "SENSOR POS XYZ/H"):
            _sensor(head, label, sensors)
        elif label == "INTERVAL":
            interval = _number(head[:10])
        elif label == "# / TYPES OF OBSERV":
            if declared is None:
                declared = int(head[:6])
            codes.extend(head[6:].split())
    else:
        raise ValueError("RINEX MET missing END OF HEADER")
    if version is None:
        raise ValueError("RINEX MET missing RINEX VERSION / TYPE")
    if not codes or len(codes) != declared or len(set(codes)) != declared:
        raise ValueError("invalid RINEX MET observation type declaration")
    return {
        "obs_codes": codes,
        "version": version,
        "marker_name": marker_name,
        "marker_number": marker_number,
        "interval_s": interval,
        "time_system": "GPS",
        "sensors": sensors,
        **provenance,
    }


@lru_cache(maxsize=48)
def _hour_ns(prefix: str) -> int:
    """Validate and reuse the common date and hour of adjacent samples."""
    year = int(prefix[:-9])
    if len(prefix) == 12:  # RINEX 2 uses a two-digit year.
        year += 2000 if year < 80 else 1900
    epoch = datetime(year, int(prefix[-8:-6]), int(prefix[-5:-3]), int(prefix[-2:]))
    return datetime_to_ns(epoch)


def _epoch_ns(line: str, width: int) -> int:
    if len(line) < width or line[width - 15 : width : 3] != "     ":
        raise ValueError("invalid meteorological epoch width")
    minute = int(line[width - 5 : width - 3])
    second = int(line[width - 2 : width])
    if not (0 <= minute < 60 and 0 <= second < 60):
        raise ValueError("invalid GPS minute or second")
    ns = _hour_ns(line[: width - 6]) + (60 * minute + second) * 1_000_000_000
    if not -(1 << 63) < ns < 1 << 63:
        raise ValueError("meteorological epoch outside datetime64[ns] range")
    return ns


def _continued(line: str, stream: Iterator[str], width: int, count: int) -> str:
    """Append ten fields per continuation, preserving omitted trailing blanks."""
    # Also accept writers that place all measurements on one long line.
    if len(line.rstrip("\r\n")) >= width + 7 * count:
        return line
    end = width + 8 * 7
    parts = [line[:end].rstrip("\r\n").ljust(end)]
    for _ in range(8, count, 10):
        continuation = next(stream, None)
        if continuation is None or (not continuation.startswith("    ") and continuation.strip()):
            raise ValueError(f"missing RINEX MET continuation after {line[:width]!r}")
        parts.append(continuation[4:74].rstrip("\r\n").ljust(70))
    return "".join(parts)


def _records(stream: IO[str], width: int, count: int) -> Iterator[tuple[int, str]]:
    lines = iter(stream)
    for line in lines:
        if line.isspace():
            continue
        try:
            epoch = _epoch_ns(line, width)
        except ValueError as exc:
            raise ValueError(f"invalid RINEX MET epoch {line[:width]!r}") from exc
        if count > 8:
            line = _continued(line, lines, width, count)
        yield epoch, line


def _mettime(fn: FileLike) -> np.ndarray:
    """Read MET timestamps without converting any sensor values."""
    with opener(fn) as stream:
        header = _parse_header(stream)
        width = 18 if header["version"] < 3 else 20
        rows = _records(stream, width, len(header["obs_codes"]))
        ticks = np.fromiter((epoch for epoch, _ in rows), dtype=np.int64)
    return ticks.view("datetime64[ns]")


def load_met(
    fn: FileLike,
    *,
    tlim: TimeLimit = None,
    meas: MeasSelection = None,
    interval: float | int | timedelta | None = None,
    mask_missing: bool = True,
) -> xr.Dataset:
    """Read a RINEX 2, 3 or 4 meteorological file into a time-indexed Dataset.

    Pass a path or an open text stream. Compressed files are supported.
    The time labels are GPS calendar readings. Each declared weather
    observable is a separate one-dimensional variable. Blank or unreadable
    measurements become NaN. Some stations use -999.9 or -9999.9 for
    missing sensor readings. Set ``mask_missing=False`` to keep those
    numeric flags. Zero measurements are preserved.

    Select measurement prefixes with ``meas``, for example ``"PR"`` for
    pressure or ``["TD", "HR"]`` for temperature and humidity. The two
    ``tlim`` bounds are inclusive in the file's time system. As in the
    observation readers, explicit offsets are normalized to UTC clock
    readings without applying a leap second adjustment. ``interval``
    is the minimum spacing in seconds or a timedelta, starting at the
    first retained epoch. This selects individual samples. Rain increments
    still refer to the preceding measurement in the source file.

    Each variable carries its units and available sensor metadata.
    ``sensor_accuracy`` uses the measurement units. Rain increments retain
    the file's tenths of a millimetre. Sensor coordinates are ECEF metres,
    and ``sensor_height_m`` is the reported height. RINEX specifies an
    ellipsoidal height, but stations may report an instrument offset.
    Check the station log before applying a height correction.

    Invalid timestamps, incomplete headers and missing continuation
    records raise ValueError.
    """
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    spacing = normalize_interval(interval)
    if spacing is not None and spacing < timedelta(0):
        raise ValueError("time interval must be non-negative")
    step_ns = (spacing // timedelta(microseconds=1)) * 1000 if spacing else 0
    prefixes = (meas,) if isinstance(meas, str) else tuple(meas or ())
    if prefixes and not prefixes[0].strip():
        prefixes = ()
    with opener(fn) as stream:
        header = _parse_header(stream)
        codes = header["obs_codes"]
        width = 18 if header["version"] < 3 else 20
        times: list[int] = []
        columns: dict[str, list[float]] = {
            code: [] for code in codes if not prefixes or code.startswith(prefixes)
        }
        fields = [(width + i * 7, columns[code]) for i, code in enumerate(codes) if code in columns]
        header["obs_codes"] = list(columns)
        next_ns = None
        for epoch, line in _records(stream, width, len(codes)):
            if bounds and not bounds[0] <= epoch <= bounds[1]:
                continue
            if next_ns is not None and epoch < next_ns:
                continue
            if step_ns:
                next_ns = epoch + step_ns
            times.append(epoch)
            for start, column in fields:
                try:
                    value = float(line[start : start + 7])
                except ValueError:
                    value = math.nan
                column.append(value)

    time = np.asarray(times, dtype=np.int64).view("datetime64[ns]")
    sensors = header.pop("sensors")
    variables = {}
    for code, column in columns.items():
        values = np.asarray(column, dtype=float)
        if mask_missing:
            values[(values == -999.9) | (values == -9999.9)] = np.nan
        metadata = sensors.get(code, {})
        if code in _QUANTITIES:
            metadata["long_name"], metadata["units"] = _QUANTITIES[code]
        variables[code] = ("time", values, metadata)
    attrs = {key: value for key, value in header.items() if value is not None}
    attrs.update(rinex_version=header["version"], rinextype="met", filetype="met")
    return xr.Dataset(variables, coords={"time": time}, attrs=attrs)


__all__ = ["load_met"]
