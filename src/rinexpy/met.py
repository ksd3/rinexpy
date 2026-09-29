"""Station weather observations in RINEX 2, 3 and 4 MET files.

The record layouts are defined in RINEX 2.11 Tables A5 and A6, 3.05 Tables
A20 and A21 and 4.02 Tables A42 and A43. Times are in GPS time. Measurements
are seven characters wide, with up to eight values on the epoch line.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import datetime
from functools import lru_cache
from typing import IO

import numpy as np
import xarray as xr

from ._io import opener
from ._time import datetime_to_ns
from ._types import FileLike


def _parse_header(stream: IO[str]) -> dict:
    """Read one MET header through END OF HEADER."""
    version = None
    marker_name = marker_number = ""
    interval = None
    declared = None
    codes: list[str] = []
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
        elif label == "INTERVAL":
            try:
                interval = float(head[:10])
            except ValueError:
                pass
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


def load_met(fn: FileLike, *, mask_missing: bool = True) -> xr.Dataset:
    """Read a RINEX 2, 3 or 4 meteorological file into a time-indexed Dataset.

    Pass a path or an open text stream. Compressed files are supported.
    The time labels are GPS calendar readings. Each declared weather
    observable is a separate one-dimensional variable. Blank or unreadable
    measurements become NaN. Some stations use -999.9 or -9999.9 for
    missing sensor readings. Set ``mask_missing=False`` to keep those
    numeric flags. Zero measurements are preserved.

    Invalid timestamps, incomplete headers and missing continuation
    records raise ValueError.
    """
    with opener(fn) as stream:
        header = _parse_header(stream)
        codes = header["obs_codes"]
        width = 18 if header["version"] < 3 else 20
        times: list[int] = []
        columns: dict[str, list[float]] = {code: [] for code in codes}
        fields = [(width + i * 7, columns[code]) for i, code in enumerate(codes)]
        for epoch, line in _records(stream, width, len(codes)):
            times.append(epoch)
            for start, column in fields:
                try:
                    value = float(line[start : start + 7])
                except ValueError:
                    value = math.nan
                column.append(value)

    time = np.asarray(times, dtype=np.int64).view("datetime64[ns]")
    variables = {}
    for code, column in columns.items():
        values = np.asarray(column, dtype=float)
        if mask_missing:
            values[(values == -999.9) | (values == -9999.9)] = np.nan
        variables[code] = ("time", values)
    attrs = {key: value for key, value in header.items() if value is not None}
    attrs.update(rinex_version=header["version"], rinextype="met", filetype="met")
    return xr.Dataset(variables, coords={"time": time}, attrs=attrs)


__all__ = ["load_met"]
