"""Write filtered RINEX observations from a labelled xarray dataset.

Rebuild the observation header from retained metadata and the selected
signals. Source comments, special event records and arbitrary headers that
are absent from the dataset cannot be reconstructed.
"""

from __future__ import annotations

import bz2
import gzip
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import IO, TextIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import xarray as xr

from . import _native
from ._obs import (
    _APPLIED_FIELDS,
    _SNR_CODE,
    _STATION_FIELDS,
    applied_corrections,
    bds302_renames,
    signal_strength_unit,
    storage_factors,
)
from .glonass import _BIAS_LABEL, _code_phase_biases, _parse_slot_freq
from .phase_shifts import _export_shifts

_BLANK = " " * 16
_LEO_CODES = {"LA", "SA", "CH"}


def _record(label: str, value: str = "") -> str:
    if len(value) > 60 or "\n" in value or "\r" in value:
        raise ValueError(f"invalid or overlong {label} header field")
    return f"{value:<60}{label:<20}\n"


def _observation_types(obs: xr.Dataset, svs: list[str], version: int) -> dict[str, list[str]]:
    """Group fields by constellation, including declared but currently missing signals."""
    # A constellation can be declared without a visible satellite in a
    # short slice. Such codes still belong in a round-tripped header.
    declared_systems = {sv[0] for sv in svs}
    if version != 2:
        for var in obs.data_vars.values():
            declared_systems.update(var.attrs.get("systems", ""))
    systems = sorted(declared_systems)
    if any(not re.fullmatch("[A-Z]", system) for system in systems):
        raise ValueError("invalid constellation code")
    fields: dict[str, list[str]] = {s: [] for s in systems}
    for key, array in obs.data_vars.items():
        name = str(key)
        if name.endswith(("lli", "ssi")) or set(array.dims) != {"time", "sv"}:
            continue
        if not (
            (version == 2 and name in _LEO_CODES)
            or re.fullmatch("[A-Z][0-9]" if version == 2 else "[A-Z][0-9][A-Z0-9]", name)
        ):
            raise ValueError(f"invalid RINEX {version} observation code {name!r}")
        declared = array.attrs.get("systems") if version != 2 else None
        for system in systems:
            if declared is None or system in declared:
                fields[system].append(name)
    if not any(fields.values()):
        raise ValueError("no observation codes for the selected satellites")
    return fields


def _type_records(fields: dict[str, list[str]], version: int) -> Iterator[str]:
    if version == 2:
        codes = next(iter(fields.values()))
        for start in range(0, len(codes), 9):
            prefix = f"{len(codes):6d}" if start == 0 else " " * 6
            suffix = "".join(f"{code:>6}" for code in codes[start : start + 9])
            yield _record("# / TYPES OF OBSERV", prefix + suffix)
    else:
        for system, codes in fields.items():
            if len(codes) > 999:
                raise ValueError("more than 999 observation codes for one constellation")
            for start in range(0, len(codes), 13):
                prefix = f"{system}{len(codes):5d}" if start == 0 else " " * 6
                suffix = "".join(f" {code}" for code in codes[start : start + 13])
                yield _record("SYS / # / OBS TYPES", prefix + suffix)


def _storage_factors(
    obs: xr.Dataset, fields: dict[str, list[str]], version: int
) -> dict[str, dict[str, int]]:
    """Validate per-variable metadata before scaling any physical values."""
    factors: dict[str, dict[str, int]] = {}
    variables = obs.variables
    for code in dict.fromkeys(name for codes in fields.values() for name in codes):
        attrs = variables[code].attrs
        if "scale_factors" not in attrs:
            continue
        for system, factor in storage_factors(attrs["scale_factors"], code).items():
            valid = system == "*" if version == 2 else code in fields.get(system, [])
            if not valid:
                raise ValueError(f"invalid scale_factors for {code} in system {system}")
            if factor != 1:
                factors.setdefault(system, {})[code] = factor
    return factors


def _scale_records(
    scales: dict[str, dict[str, int]], fields: dict[str, list[str]]
) -> Iterator[str]:
    """Emit a fresh scale table for the retained measurements only."""
    for system, mapping in sorted(scales.items()):
        by_factor: dict[int, list[str]] = {}
        for name, factor in mapping.items():
            by_factor.setdefault(factor, []).append(name)
        for factor, codes in by_factor.items():
            if system == "*":
                for i in range(0, len(codes), 8):
                    group = codes[i : i + 8]
                    suffix = "".join(f"{name:>6}" for name in group)
                    yield _record("OBS SCALE FACTOR", f"{factor:6d}{len(group):6d}" + suffix)
            elif len(codes) == len(fields[system]):
                yield _record("SYS / SCALE FACTOR", f"{system} {factor:4d}   0")
            else:
                # I2 limits the total count on one declaration, with
                # twelve observation codes per physical record.
                for i in range(0, len(codes), 99):
                    group = codes[i : i + 99]
                    prefix = f"{system} {factor:4d}  {len(group):2d}"
                    for j in range(0, len(group), 12):
                        suffix = "".join(f" {code}" for code in group[j : j + 12])
                        yield _record("SYS / SCALE FACTOR", prefix + suffix)
                        prefix = " " * 10


def _strength_unit(obs: xr.Dataset, fields: dict[str, list[str]]) -> str | None:
    """RINEX supports just one unit for all signal strength observables."""
    names = {name for row in fields.values() for name in row if _SNR_CODE.fullmatch(name)}
    if not names:
        return None
    units = {signal_strength_unit(obs.variables[name].attrs.get("units")) for name in names}
    if len(units) > 1:
        raise ValueError(
            "SIGNAL STRENGTH UNIT must agree across all Snn observations. "
            "Select signals with the same unit or supply each missing units attribute."
        )
    unit = units.pop()
    return "DBHZ" if unit == "dB-Hz" else unit


def _header(
    obs: xr.Dataset,
    fields: dict[str, list[str]],
    version: int,
    times: np.ndarray,
    scales: dict[str, dict[str, int]],
) -> Iterator[str]:
    revision = {2: 2.11, 3: 3.05, 4: 4.02}[version]
    unit = _strength_unit(obs, fields) if version >= 3 else None
    renames: dict[str, str] = {}
    if version >= 3 and obs.attrs.get("version") in (3.02, "3.02") and "C" in fields:
        # Only the BeiDou header changes. The cells, indicators and scale
        # divisors still occupy their original positions in each SV row.
        renames = bds302_renames(fields["C"])
        fields = {**fields, "C": [renames.get(code, code) for code in fields["C"]]}
        if "C" in scales:
            scales = {**scales, "C": {renames.get(k, k): v for k, v in scales["C"].items()}}
    if version == 2 and (
        scales
        or obs.attrs.get("version") == 2.20
        or _LEO_CODES.intersection(next(iter(fields.values())))
    ):
        revision = 2.20
    system = next(iter(fields)) if len(fields) == 1 else "M"
    yield _record("RINEX VERSION / TYPE", f"{revision:9.2f}           OBSERVATION DATA    {system}")
    yield _record("PGM / RUN BY / DATE", "rinexpy             rinexpy")
    attrs = obs.attrs
    for label, key in _STATION_FIELDS.items():
        if key == "marker_type" and revision < 2.20:
            continue
        if key == "antenna_delta_hen" and "position" in attrs:
            xyz = np.asarray(attrs["position"], dtype=float)
            coords = "".join(f"{x:14.4f}" for x in xyz)
            if xyz.shape != (3,) or not np.isfinite(xyz).all() or len(coords) != 42:
                raise ValueError("invalid approximate position")
            yield _record("APPROX POSITION XYZ", coords)
        if key in attrs:
            yield _record(label, str(attrs[key]))
    yield from _type_records(fields, version)
    if unit:
        yield _record("SIGNAL STRENGTH UNIT", unit)
    yield from _scale_records(scales, fields)
    if times.size > 1 and "time_residual_ps" not in obs.coords:
        intervals = np.diff(times.astype(np.int64))
        if (
            (intervals == intervals[0]).all()
            and 0 < intervals[0] < 10**14
            and intervals[0] % 10**6 == 0
        ):
            yield _record("INTERVAL", f"{intervals[0] / 1e9:10.3f}")
    for label, stamp in (("TIME OF FIRST OBS", times[0]), ("TIME OF LAST OBS", times[-1])):
        dt = stamp.astype("datetime64[s]").astype(datetime)
        seconds = dt.second + (int(stamp.astype(np.int64)) % 10**9 // 100) / 1e7
        yield _record(
            label,
            f"{dt.year:6d}{dt.month:6d}{dt.day:6d}{dt.hour:6d}{dt.minute:6d}"
            f"{seconds:13.7f}     {attrs.get('time_system', ''):3s}",
        )
    if "receiver_clock_offset_applied" in attrs:
        yield _record("RCV CLOCK OFFS APPL", f"{int(attrs['receiver_clock_offset_applied']):6d}")
    for label, key in _APPLIED_FIELDS.items():
        if key in attrs:
            for payload in applied_corrections(attrs[key], label):
                if version == 2:
                    raise ValueError(f"RINEX 2 cannot represent {label}")
                if payload[0] in fields:
                    yield _record(label, payload)
    if version == 3:
        svs = set(obs.sv.values.astype(str, copy=False).tolist())
        for payload in _export_shifts(attrs.get("phase_shifts", ""), fields, svs, renames):
            yield _record("SYS / PHASE SHIFT", payload)
    if "glonass_slot_freq" in attrs:
        slots = _parse_slot_freq(attrs["glonass_slot_freq"])
        entries = [f" {sv} {channel:2d}" for sv, channel in slots.items()]
        for i in range(0, max(1, len(slots)), 8):
            prefix = f"{len(slots):3d}" if i == 0 else "   "
            yield _record("GLONASS SLOT / FRQ #", prefix + "".join(entries[i : i + 8]))
    if version == 3 and fields.get("R"):
        # A blank record is the prescribed unknown state. These offsets
        # describe how the data were generated and are never applied again.
        terms = _code_phase_biases(obs)
        yield _record(
            _BIAS_LABEL, "".join(f" {k} {v:8.3f}" for k, v in terms.items() if v is not None)
        )
    yield _record("END OF HEADER")


def _epoch(
    stamp: np.datetime64,
    version: int,
    satellites: list[str],
    flag: int,
    offset: float,
    residual: int | None,
) -> str:
    dt = stamp.astype("datetime64[s]").astype(datetime)
    ns = int(stamp.astype(np.int64)) % 10**9
    if version != 4 and (ns % 100 or residual):
        raise ValueError(f"timestamp {stamp} exceeds RINEX {version} precision")
    # Table A3 splits the fraction after seven digits. Rounding the
    # leading part can carry into the next second before we append it.
    seconds = dt.second + (ns // 100) / 1e7
    count = len(satellites)
    if count > 999:
        raise ValueError("more than 999 satellites at one epoch")
    trailer = f"{seconds:11.7f}  {flag:1d}{count:3d}"
    if version == 2:
        if not 1980 <= dt.year < 2080:
            raise ValueError("RINEX 2 supports years 1980 through 2079")
        row = f" {dt.year % 100:02d} {dt.month:2d} {dt.day:2d} {dt.hour:2d} {dt.minute:2d}"
        row += trailer + "".join(satellites[:12])
        if offset == offset:
            row = row.ljust(68) + f"{offset:12.9f}"
            if len(row) != 80:
                raise ValueError("RINEX 2 clock offset overflow")
        for i in range(12, count, 12):
            row += "\n" + " " * 32 + "".join(satellites[i : i + 12])
    else:
        row = f"> {dt.year:04d} {dt.month:02d} {dt.day:02d} {dt.hour:02d} {dt.minute:02d}" + trailer
        if offset == offset:
            row = row.ljust(41) + f"{offset:15.12f}"
            if len(row) != 56:
                raise ValueError("clock offset overflow")
        if version == 4 and (ns % 100 or residual is not None):
            extra = (ns % 100) * 1000 + (residual or 0)
            row = row.ljust(57) + f"{extra:05d}"
    return row + "\n"


def _epoch_values(obs: xr.Dataset, name: str, default: object) -> np.ndarray:
    if name in obs.coords:
        if obs[name].dims != ("time",):
            raise ValueError(f"{name} must have dimension time")
        values = obs[name].values
    else:
        values = np.asarray(default)
    if values.ndim == 0:
        return np.full(obs.sizes["time"], values)
    if values.shape != (obs.sizes["time"],):
        raise ValueError(f"{name} is not aligned with the observation times")
    return values


def _column(obs: xr.Dataset, name: str) -> np.ndarray:
    array = obs[name]
    if set(array.dims) != {"time", "sv"}:
        raise ValueError(f"{name} must have dimensions time and sv")
    data = np.asarray(array.transpose("time", "sv").values, dtype=float)
    if np.isinf(data).any():
        raise ValueError(f"non-finite {name} observation")
    return data


def _observations(
    obs: xr.Dataset, svs: list[str], fields: dict[str, list[str]]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Cache array views and identify populated satellite rows in one pass."""
    columns = {}
    present = np.zeros((obs.sizes["time"], len(svs)), dtype=bool)
    for name in dict.fromkeys(code for codes in fields.values() for code in codes):
        allowed = np.array([name in fields[sv[0]] for sv in svs])
        for suffix in ("", "lli", "ssi"):
            key = name + suffix
            if key not in obs:
                continue
            values = _column(obs, key)
            valid = ~np.isnan(values)
            if not allowed.all() and valid[:, ~allowed].any():
                raise ValueError(f"{key} has data outside its declared systems")
            present |= valid
            if suffix:
                digits = values[valid]
                if ((digits < 0) | (digits > 9) | (digits != np.floor(digits))).any():
                    raise ValueError(f"{key} indicators must be single digits")
            columns[key] = values
    return columns, present


def _wrap_phases(
    columns: dict[str, np.ndarray], svs: list[str], scales: dict[str, dict[str, int]]
) -> None:
    """Apply a constant whole-cycle shift until F14.3 would overflow again.

    RINEX 3.05 and 4.02 section 6.7 require LLI bit 0 at a phase
    discontinuity. Never edit input array views, even for eager datasets.
    """
    for code, original in list(columns.items()):
        if not re.fullmatch(r"L[0-9][A-Z0-9]?", code):
            continue
        factors = np.array([scales.get(s[0], scales.get("*", {})).get(code, 1) for s in svs])
        # Use a conservative prefilter. Exact width depends on how the last
        # digit rounds and the sign, including just below a power of ten.
        with np.errstate(over="ignore"):
            stored = original * factors
        suspect = ((stored <= -999999999.999) | (stored >= 9999999999.999)).any(axis=0)
        if not suspect.any():
            continue
        output = original.copy()
        lli = columns.get(code + "lli")
        flags = np.full(output.shape, np.nan) if lli is None else lli.copy()
        for j in np.flatnonzero(suspect):
            factor = int(factors[j])
            step = 10 ** (len(str(10**9 // factor)) - 1)
            shift = 0
            for i in np.flatnonzero(np.isfinite(original[:, j])):
                value = float(original[i, j])
                if abs(value) >= 2**52:
                    raise ValueError(f"{code} phase is too large for a precise whole-cycle shift")
                adjusted = value - shift
                if len(f"{adjusted * factor:14.3f}") > 14:
                    # Use a round number of physical cycles, even when the
                    # file stores tenths of cycles or a legacy scale factor.
                    shift = round(value / step) * step
                    adjusted = value - shift
                    # A fixed-width 0.000 can be a missing-value sentinel.
                    if abs(adjusted * factor) < 0.0005:
                        shift -= step
                        adjusted += step
                    old = flags[i, j]
                    flags[i, j] = 1 if np.isnan(old) else int(old) | 1
                output[i, j] = adjusted
        columns[code] = output
        columns[code + "lli"] = flags


def _rows(
    columns: dict[str, np.ndarray],
    codes: list[str],
    times: np.ndarray,
    satellites: np.ndarray,
    scales: dict[str, int] | None,
) -> list[str]:
    """Encode a block of visible satellites sharing a single layout."""
    n = len(codes)
    values = np.empty((len(times), n))
    flags = None
    for i, code in enumerate(codes):
        values[:, i] = columns[code][times, satellites]
        if scales and code in scales:
            # Only modify the bounded formatting buffer. A floating-point
            # overflow would otherwise fit in the field as a literal "inf".
            with np.errstate(over="ignore"):
                values[:, i] *= scales[code]
            if np.isinf(values[:, i]).any():
                raise ValueError(f"{code} measurement exceeds RINEX field width")
        for k, suffix in enumerate(("lli", "ssi")):
            array = columns.get(code + suffix)
            if array is None:
                continue
            if flags is None:
                flags = np.full((len(times), n, 2), 32, dtype=np.uint8)
            indicators = array[times, satellites]
            flags[:, i, k] = np.where(np.isnan(indicators), 32, 48 + indicators)

    width = 16 * n
    if _native.format_obs_rows is not None and width:
        text = _native.format_obs_rows(values, flags)
        return [text[i : i + width] for i in range(0, len(text), width)]

    # A single formatting operation per row avoids Python scalar access
    # and conditionals per cell. Each conversion is at least 14 columns
    # wide, so any overflow is detectable from the final row width.
    template = "%14.3f  " * n
    rows = [(template % tuple(row)).replace("           nan  ", _BLANK) for row in values.tolist()]
    if any(len(row) != width for row in rows):
        raise ValueError("measurement exceeds RINEX field width")
    if flags is not None:
        data = bytearray("".join(rows), "ascii")
        data[14::16] = flags[:, :, 0].tobytes()
        data[15::16] = flags[:, :, 1].tobytes()
        text = data.decode("ascii")
        rows = [text[i : i + width] for i in range(0, len(text), width)]
    return rows


def _encoded_observations(
    columns: dict[str, np.ndarray],
    fields: dict[str, list[str]],
    svs: list[str],
    present: np.ndarray,
    scales: dict[str, dict[str, int]],
) -> Iterator[str]:
    """Gather visible rows by constellation in bounded batches, then restore file order."""
    systems = np.array([sv[0] for sv in svs])
    # Limit the number of formatted fields kept live at one time.
    stride = max(1, 65536 // (len(svs) * max(map(len, fields.values()))))
    for start in range(0, len(present), stride):
        t, j = np.nonzero(present[start : start + stride])
        t += start
        labels = systems[j]
        output = np.empty(len(j), dtype=object)
        for system, codes in fields.items():
            indices = np.flatnonzero(labels == system)
            if indices.size:
                factors = scales.get(system, scales.get("*"))
                output[indices] = _rows(columns, codes, t[indices], j[indices], factors)
        yield from output


def _write_obs(
    obs: xr.Dataset,
    stream: TextIO,
    version: int,
    *,
    compact_stamps: list[str] | None = None,
    wrap_phase: bool = False,
) -> None:
    if any(key not in obs.coords or obs[key].dims != (key,) for key in ("time", "sv")):
        raise ValueError("OBS dataset must have time and sv coords")
    if obs.time.dtype.kind != "M":
        raise ValueError("observation time must contain datetime64 values")
    svs = obs.sv.values.astype(str).tolist()
    if len(svs) != len(set(svs)) or any(not re.fullmatch("[A-Z][0-9]{2}", sv) for sv in svs):
        raise ValueError("expected unique three-character satellite IDs")
    fields = _observation_types(obs, svs, version)
    scales = _storage_factors(obs, fields, version)
    times = obs.time.values.astype("datetime64[ns]")
    if np.isnat(times).any():
        raise ValueError("missing observation time")
    offsets = _epoch_values(obs, "receiver_clock_offset", obs.attrs.get("time_offset", np.nan))
    if np.isinf(offsets).any():
        raise ValueError("invalid receiver clock offset")
    residuals = None
    if "time_residual_ps" in obs.coords:
        residuals = _epoch_values(obs, "time_residual_ps", 0)
        if not np.isin(residuals, np.arange(1000)).all():
            raise ValueError("time_residual_ps must be an integer between 0 and 999")
    flags = _epoch_values(obs, "epoch_flag", 0)
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("only observation epoch flags 0 and 1 can be written")
    columns, present = _observations(obs, svs, fields)
    if wrap_phase:
        _wrap_phases(columns, svs, scales)
    keep = np.flatnonzero(present.any(axis=1))
    if keep.size == 0:
        raise ValueError("no observations to write")
    stream.writelines(_header(obs, fields, version, times[keep], scales))
    rows = _encoded_observations(columns, fields, svs, present, scales)
    for t in keep.tolist():
        indices = np.flatnonzero(present[t]).tolist()
        satellites = [svs[j] for j in indices]
        residual = None if residuals is None else int(residuals[t])
        epoch = _epoch(times[t], version, satellites, int(flags[t]), offsets[t], residual)
        if compact_stamps is not None:
            # Capture only emitted epochs. Older RNXCMP tools treat the
            # five extra RINEX 4.02 digits as part of the receiver clock.
            compact_stamps.append(epoch[57:62])
            epoch = epoch[:56].rstrip() + "\n"
        stream.write(epoch)
        if version == 2:
            for _ in satellites:
                row = next(rows)
                stream.write("\n".join(row[i : i + 80] for i in range(0, len(row), 80)) + "\n")
        else:
            stream.writelines(sv + next(rows) + "\n" for sv in satellites)


@contextmanager
def _output_stream(path: Path) -> Iterator[IO[bytes] | gzip.GzipFile]:
    """Open a binary stream with the optional outer compression layer."""
    suffix = path.suffix.lower()
    if suffix == ".zip":
        with (
            ZipFile(path, "w", compression=ZIP_DEFLATED) as archive,
            archive.open(path.stem, "w", force_zip64=True) as member,
        ):
            yield member
    elif suffix == ".gz":
        with gzip.open(path, "wb", compresslevel=6) as gz:
            yield gz
    elif suffix == ".bz2":
        with bz2.open(path, "wb") as bz:
            yield bz
    else:
        with path.open("wb") as raw:
            yield raw


def _compact(obs: xr.Dataset, version: int, *, wrap_phase: bool = False) -> Iterator[bytes]:
    try:
        from hatanaka import rnx2crx
    except ImportError as exc:
        raise ImportError("writing compact RINEX requires the rinexpy[hatanaka] extra") from exc
    # Pass a file descriptor to RNXCMP so it need only materialise the
    # smaller compressed result, even on a 1 Hz day.
    stamps: list[str] | None = [] if version == 4 else None
    with TemporaryFile("w+b") as raw, TextIOWrapper(raw, encoding="ascii", newline="\n") as text:
        _write_obs(obs, text, version, compact_stamps=stamps, wrap_phase=wrap_phase)
        text.flush()
        raw.seek(0)
        data = rnx2crx(raw)
    if stamps is None:
        yield data
    else:
        from .crinex import _encode_crinex31

        yield from _encode_crinex31(data, stamps)


def to_rinex_obs(
    obs: xr.Dataset,
    fn: Path | str,
    *,
    version: int | None = None,
    wrap_phase: bool = False,
) -> Path:
    """Write a filtered or edited observation dataset as RINEX text.

    Parameters
    ----------
    obs:
        Dataset returned by :func:`rinexpy.rinexobs`. Load with
        ``useindicators=True`` to retain loss-of-lock and strength indicators.
        Raw digits supplied in non-phase ``lli`` columns are also written.
        Drop those variables to restrict LLI output to carrier phases.
        Epochs without observations in the selected systems are omitted.
        RINEX 3 and 4 preserve the ``dcbs_applied`` and ``pcvs_applied``
        attributes for the declared systems. Each line stores the
        corresponding 60-column header payload without trailing spaces.
        RINEX 3 and 4 can declare one ``SIGNAL STRENGTH UNIT`` for all
        Snn variables. Supply the same ``units`` attribute on each or leave
        them all unlabelled. A declaration of ``dB-Hz`` becomes ``DBHZ``.
        RINEX 3 preserves already applied ``phase_shifts`` for selected
        phase signals and satellites. A system-only record indicates
        unknown alignment. RINEX 3 preserves ``glonass_code_phase_bias_m``
        on retained GLONASS code/phase pairs. RINEX 4 omits both
        deprecated records.
    fn:
        Destination path. A ``.gz``, ``.bz2`` or ``.zip`` suffix streams
        the output through the corresponding compressor. ZIP archives
        contain one member named after the destination without ``.zip``.
        A ``.crx`` or legacy ``.YYd`` suffix (before optional compression)
        requests Hatanaka encoding via the ``hatanaka`` extra. This uses
        a temporary text file and holds the compact result in memory.
        Version 4 exports use Compact RINEX 3.1, preserving all timestamp
        digits. With the GSI reference tools, use RNXCMP 4.2.0 or later
        to decode these files.
        The destination is replaced only when the whole export succeeds.
    version:
        Major version 2, 3 (3.05) or 4 (4.02). Version 2 uses 2.11 unless
        the source uses 2.20 or LEO signals or scale factors require it.
        Version 4 preserves
        nanoseconds plus any 0-999 picosecond remainder supplied in
        ``time_residual_ps(time)``. Defaults to the input version,
        or 3 for unlabelled data. Observation codes must be appropriate for
        the destination format. RINEX 3.02 BeiDou B1 signals using 1I/Q/X
        are written as 2I/Q/X so the carrier frequency stays at 1561.098 MHz.
        Simultaneous declarations of both aliases require selecting one
        first. Tracking modes cannot be inferred from two-character codes.

    wrap_phase:
        When a carrier phase overflows the F14.3 field, shift it by whole
        cycles and set bit 0 of the loss-of-lock indicator. Keep that shift
        for the satellite and signal until another overflow. The absolute
        cycle count cannot be recovered from the output. By default, fail
        on any overflow. Other measurements always have to fit.

    Returns
    -------
    pathlib.Path
        Output path.

    Raises
    ------
    ValueError
        For an unsupported version, incompatible layout or overflowing
        fixed-width field. Stored measurements are rounded to three decimal
        places after multiplying by any declared storage factors. Supply
        physical measurements and keep the per-variable ``scale_factors``
        attribute from the reader to retain finer resolution.
    """
    version = int(obs.attrs.get("version", 3)) if version is None else version
    if version not in {2, 3, 4}:
        raise ValueError(f"unsupported RINEX version {version}")
    out = Path(fn).expanduser()
    with TemporaryDirectory(dir=out.parent) as directory:
        path = Path(directory) / out.name
        name = path.with_suffix("") if path.suffix.lower() in {".gz", ".bz2", ".zip"} else path
        compact = re.fullmatch(r"\.(crx|[0-9]{2}d)", name.suffix.lower())
        with _output_stream(path) as binary:
            if compact:
                for block in _compact(obs, version, wrap_phase=wrap_phase):
                    binary.write(block)
            else:
                with TextIOWrapper(binary, encoding="ascii", newline="\n") as stream:
                    _write_obs(obs, stream, version, wrap_phase=wrap_phase)
        path.replace(out)
    return out


__all__ = ["to_rinex_obs"]
