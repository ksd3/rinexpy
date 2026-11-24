"""RINEX 3 and 4 observation file reader.

Each selected satellite contributes one row to a batch for its signal
layout. After the single pass through the file, assemble one dataset
using the union of the observed satellite labels.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np
import xarray as xr

from . import _jit, _native
from ._common import determine_time_system
from ._crinex_io import numeric_rows
from ._io import _index_stream, opener
from ._obs import (
    _APPLIED_FIELDS,
    ObservationRows,
    assemble_observations,
    attach_epoch_coords,
    attach_station_attrs,
    receiver_offset,
)
from ._obs3_blocks import BlockRows, Obs3Blocks, PackedEpochs
from ._time import _interval_ticks, normalize_tlim, observation_bounds, parse_obs3_epoch_ns
from ._types import FileLike, MeasSelection, SystemSelection, TimeLimit
from .crinex import _CompactRows
from .glonass import _BIAS_LABEL
from .headers import obsheader3
from .phase_shifts import _SHIFT_LABELS

log = logging.getLogger(__name__)

# Width of one OBS3 numeric field (14 cols + 1 LLI + 1 SSI = 16).
_FIELD_WIDTH = 14
_CELL_WIDTH = 16  # value + LLI + SSI
_NUMPY_MIN_BYTES = 1 << 18
_ReadMode = Literal["lines", "markers", "pack"]
_NONPHASE_LLI = "Raw digit in the non-phase LLI position"


def _can_read_blocks(source: FileLike, stream: IO[str]) -> bool:
    """Read ahead only on owned ASCII streams, never on a compact decoder."""
    return isinstance(source, (str, Path)) and isinstance(stream, io.TextIOWrapper)


def _read_mode(
    source: FileLike,
    stream: IO[str],
    hdr: Mapping[Hashable, Any],
    native: bool,
    compact: _CompactRows | None,
    spacing_ps: int,
    *,
    chunk_size: int | None = None,
) -> _ReadMode:
    """Select line reads, marker scans or packing without changing epoch selection."""
    if (
        not _can_read_blocks(source, stream)
        or compact is not None
        or hdr["Fmax"] > 999
        or chunk_size == 1
    ):
        return "lines"
    if native:
        return "pack" if _native.pack_obs3_rows is not None else "lines"
    # For short files, setting up vector operations per system costs
    # more than reading individual lines. The size is only a hint.
    if chunk_size is not None and chunk_size < 128:
        return "lines"
    assert isinstance(source, (str, Path))
    try:
        if Path(source).expanduser().stat().st_size < _NUMPY_MIN_BYTES:
            return "lines"
    except OSError:
        return "lines"
    if spacing_ps:
        # After heavy decimation a block may contribute just one or two
        # epochs. Scan past rejected rows and read those few lines directly.
        nominal = hdr.get("interval")
        if nominal is None or not 0 < nominal < float("inf"):
            return "lines"
        if spacing_ps > 2_000_000_000_000 * nominal:
            return "markers"
    return "pack"


def rinexobs3(
    fn: FileLike,
    use: SystemSelection = None,
    *,
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    fast: bool = False,
    interval: float | int | timedelta | None = None,
    use_jit: bool | None = None,
    use_native: bool | None = None,
) -> xr.Dataset:
    """Read a RINEX 3 or 4 OBS file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of a RINEX 3 or 4 OBS file.
    use:
        Optional set of single-letter system codes to keep.
    tlim:
        Inclusive datetimes, NumPy datetime64 values or ISO strings in
        the file's time system. ISO strings preserve up to twelve
        fractional digits including RINEX 4.02 picoseconds. Explicit
        offsets convert to UTC clock readings without applying any
        GPS/UTC leap-second correction.
    useindicators:
        If True, emit phase ``lli`` and signal strength ``ssi`` columns
        alongside the measurements. Some receivers also populate the
        first digit after non-phase measurements. Preserve such digits
        in optional columns like ``C1Clli``, without interpreting them
        as loss-of-lock indicators.
    meas:
        Optional list of measurement-label prefixes to keep.
    verbose:
        If True, prints the current epoch to stderr while parsing.
    fast:
        Reserved for parity with georinex; currently unused (the rewritten
        reader is always single-pass and no longer needs the speculative-
        preallocation hack).
    interval:
        Minimum time since the last retained epoch, as a timedelta or
        non-negative seconds. Decimal seconds are compared on the
        picosecond time grid of RINEX 4.02. A fractional picosecond in
        the minimum spacing rounds up.
    use_jit:
        If True, use the optional numba-jitted decoder from
        :mod:`rinexpy._jit` (requires the ``jit`` extra). If ``None``
        (default), follow the ``RINEXPY_USE_JIT`` environment variable.
        JIT compilation has a one-time cost on first use.
    use_native:
        If True, use the optional C++ decoder from
        :mod:`rinexpy._native` (requires the ``native`` extra, which
        installs ``rinexpy-native``). When ``True``
        and ``rinexpy_native`` is missing, raises ``ImportError``.
        ``None`` (default) follows the ``RINEXPY_USE_NATIVE`` env var.
        Takes precedence over ``use_jit`` when both are enabled. The in-tree
        Compact RINEX decoder delivers numeric rows directly by default.
        Explicit ``False`` keeps the intermediate RINEX text representation.

    Returns
    -------
    xarray.Dataset
        With coords ``time`` and ``sv``, one data variable per measurement
        label, plus measurement-specific ``ssi``/``lli`` columns when
        ``useindicators`` is set. RINEX 4.02 timestamps with extra digits
        are split into a ``datetime64[ns]`` time and a ``time_residual_ps``
        coordinate giving the remaining 0 to 999 picoseconds. The optional
        ``receiver_clock_offset`` coordinate gives seconds per epoch, with
        NaN for missing entries. The legacy ``attrs["time_offset"]`` list
        describes the original load.
        Each variable's ``systems`` attribute lists the constellations
        declaring that signal, including signals missing in the selected
        time range. When a power failure was reported, ``epoch_flag`` is 1 at the
        first affected epoch and 0 at the other epochs.
        Measurements are divided by declared ``SYS / SCALE FACTOR``
        divisors. A variable's optional ``scale_factors`` attribute records
        non-unit storage factors by constellation, e.g. ``G=10 R=100``.
        The ``units`` attribute on Snn signal strengths records the declared
        unit, with ``DBHZ`` written as ``dB-Hz``. Single-digit ``ssi``
        indicators have no such unit.
        The optional ``dcbs_applied`` and ``pcvs_applied`` attributes identify
        prior code-bias and antenna phase-center corrections. Each line
        holds a constellation, program and source as in the RINEX header.
        In RINEX 3, ``phase_shifts`` records already applied shifts.
        Query them with :func:`rinexpy.phase_shift_cycles`.
        A RINEX 3 GLONASS code/phase pair may also carry the
        ``glonass_code_phase_bias_m`` variable attribute. This is the
        separate correction in metres already applied to GLONASS phases
        at recording time. Unknown corrections are left unlabelled.
        Signals use disjoint writable arrays. Up to five signals may share
        one allocation of at most 12 MiB. Use ``meas`` to limit the read or
        ``data.C1C.copy(deep=True)`` to keep one signal independently.

    Raises
    ------
    TypeError
        If ``tlim`` contains an unsupported type.
    ValueError
        If a special event redefines the observation columns,
        corrections or GLONASS frequency table mid-file,
        or if a RINEX 4.02 timestamp extension is malformed.
    """
    spacing = _interval_ticks(interval, resolution_ps=1)

    systems = {use} if isinstance(use, str) else (set(use) if use is not None else None)
    if isinstance(meas, str):
        meas = [meas]
    if not meas or not meas[0].strip():
        meas = None

    tlim = normalize_tlim(tlim)

    # Backend selection: native > jit > pure-Python.
    if use_native is None:
        native = _native.is_enabled()
    else:
        native = bool(use_native) and _native.is_available()
    if use_native and not _native.is_available():
        raise ImportError(
            "use_native=True requires the rinexpy-native package; "
            "install with `uv add 'rinexpy[native]'`."
        )
    if native:
        jit = False
    elif use_jit is None:
        jit = _jit.is_enabled()
    else:
        jit = bool(use_jit) and _jit.is_available()
    with opener(fn) as f:
        hdr = obsheader3(f, use=systems, meas=meas)
        compact = (
            numeric_rows(f, fn, hdr["fields"], useindicators)
            if use_native is not False and not jit
            else None
        )
        epochs = _iter_obs3_epochs(
            f,
            hdr,
            tlim=tlim,
            spacing_ps=spacing,
            verbose=verbose,
            compact=compact,
            mode=_read_mode(fn, f, hdr, native, compact, spacing),
        )
        data = _assemble_obs3(
            epochs,
            hdr,
            useindicators=useindicators,
            use_jit=jit,
            use_native=native,
            numeric=compact is not None,
        )
    _attach_obs3_attrs(data, hdr, fn=fn)
    return data


# Timestamp (ns), SV names, text or float64 rows or a block reference, receiver clock (s),
# optional sub-nanosecond remainder (ps), epoch flag.
_Epoch = tuple[int, list[str], Sequence[str | bytes] | BlockRows, float | None, int | None, int]


def _extra_digits(line: str) -> tuple[int, int | None]:
    """Split the optional RINEX 4.02 extension into ns and residual ps."""
    tail = line[57:62]
    if not tail.strip():
        return 0, None
    if len(tail) != 5 or not tail.isdecimal():
        raise ValueError(f"invalid RINEX 4.02 picosecond field: {tail!r}")
    return divmod(int(tail), 1000)


def _iter_obs3_epochs(
    f: IO[str],
    hdr: Mapping[Hashable, Any],
    *,
    tlim: tuple[datetime, datetime] | None = None,
    spacing_ps: int = 0,
    verbose: bool = False,
    compact: _CompactRows | None = None,
    mode: _ReadMode = "lines",
    index_only: bool = False,
) -> Iterator[_Epoch]:
    """Yield the observation records shared by the bulk and streaming readers.

    Each epoch starts with '>'. This also gives us a way to resynchronize
    after a broken record, without interpreting a comment or a cycle-slip
    event as a measurement (RINEX 3.05, Table A3).
    """
    fields = hdr["fields"]
    if compact is not None:
        compact.index_only = index_only
    has_ps = hdr["version"] >= 4.02
    bounds = observation_bounds(tlim, resolution_ps=1)
    last_kept: int | None = None
    blocks = Obs3Blocks(f) if mode != "lines" else None
    read_header = blocks.next_header if blocks else f.readline
    read_record = blocks.readline if blocks else f.readline
    pending = ""
    while line := pending or read_header():
        pending = ""
        if line[0] != ">" or line.startswith("COMMENT", 60):
            continue
        try:
            flag = line[31]
            count = int(line[32:35])
        except (IndexError, ValueError):
            log.debug("invalid OBS3 epoch header: %r", line[:80])
            continue
        if count < 0:
            log.debug("negative OBS3 record count: %r", line[:80])
            continue
        if flag not in ("0", "1"):
            # Event records can have a blank timestamp. A new observation
            # layout cannot safely be decoded with the original column map.
            if flag in ("2", "3", "4", "5", "6"):
                for _ in range(count):
                    record = read_record()
                    if not record or (record[0] == ">" and not record.startswith("COMMENT", 60)):
                        pending = record
                        break
                    if "SYS / # / OBS TYPES" in record[60:80]:
                        raise ValueError("mid-file changes to SYS / # / OBS TYPES are unsupported")
                    if "SYS / SCALE FACTOR" in record[60:80]:
                        raise ValueError("mid-file changes to SYS / SCALE FACTOR are unsupported")
                    label = record[60:80].strip()
                    if label in _APPLIED_FIELDS or label == "SIGNAL STRENGTH UNIT":
                        raise ValueError(f"mid-file changes to {label} are unsupported")
                    if (label in _SHIFT_LABELS or label == _BIAS_LABEL) and hdr["version"] < 4:
                        raise ValueError(f"mid-file changes to {label} are unsupported")
                    if "GLONASS SLOT / FRQ #" in record[60:80]:
                        raise ValueError("mid-file changes to GLONASS SLOT / FRQ # are unsupported")
            continue

        try:
            t_ns = parse_obs3_epoch_ns(line)
        except ValueError:
            log.debug("invalid OBS3 epoch time: %r", line[:80])
            continue

        # RINEX 4.02 Table A3 appends five decimal digits to F11.7.
        # Use Python integers for filtering, as absolute picoseconds would
        # overflow an int64 for modern dates.
        residual = None
        if has_ps and len(line) > 57:
            extra_ns, residual = _extra_digits(line)
            t_ns += extra_ns
        t_ps = t_ns * 1000 + (residual or 0)

        # For skipped epochs just scan to the next marker, without creating
        # satellite strings, arrays or clock entries for the rejected rows.
        if bounds is not None:
            if t_ps < bounds[0]:
                continue
            if t_ps > bounds[1]:
                break
        if spacing_ps and last_kept is not None and t_ps - last_kept < spacing_ps:
            continue
        last_kept = t_ps

        if verbose:
            print(t_ns, end="\r")

        # Some receivers start the optional F15.12 one column
        # early after a two-character satellite count.
        offset = receiver_offset(line[40:56])

        if compact is not None:
            if index_only:
                yield t_ns, compact.labels(), (), offset, residual, int(flag)
            else:
                labels, values = compact.read()
                yield t_ns, labels, values, offset, residual, int(flag)
            continue
        if mode == "pack":
            assert blocks is not None
            yield t_ns, [], blocks.rows(count), offset, residual, int(flag)
            continue

        svs: list[str] = []
        raws: list[str] = []
        for _ in range(count):
            row = read_record()
            if not row or row[0] == ">":
                log.warning("truncated OBS3 epoch: %r", line[:80])
                pending = row
                break
            if row[0] in fields and len(row) >= 3:
                svs.append(row[:3].replace(" ", "0"))
                if not index_only:
                    raws.append(row[3:])
        yield t_ns, svs, raws, offset, residual, int(flag)


def _field_indices(hdr: Mapping[Hashable, Any], system: str) -> list[int]:
    """Return the on-disk column of each selected observation type."""
    mask = hdr["fields_ind"][system]
    if isinstance(mask, np.ndarray):
        return np.flatnonzero(mask[::3]).tolist()
    return list(range(len(hdr["fields"][system])))


def _assemble_obs3(
    epochs: Iterable[_Epoch],
    hdr: Mapping[Hashable, Any],
    *,
    useindicators: bool = False,
    use_jit: bool = False,
    use_native: bool = False,
    numeric: bool = False,
) -> xr.Dataset:
    """Assemble a whole file or a chunk of selected epochs."""
    systems: dict[str, ObservationRows] = {}
    layouts: list[tuple[str, list[int]]] = []
    declared_by: dict[str, str] = {}
    measurements: list[str] = []
    lli: list[str] = []
    ssi: list[str] = []
    nonphase: set[str] = set()
    for system, labels in sorted(hdr["fields"].items()):
        indices = _field_indices(hdr, system)
        layouts.append((system, indices))
        indicators: dict[str, int] = {}
        optional: set[str] = set()
        measurements.extend(labels)
        if useindicators:
            for i, label in enumerate(labels):
                lli.append(f"{label}lli")
                indicators[f"{label}lli"] = i * 3 + 1
                if not label.startswith("L"):
                    optional.add(f"{label}lli")
                ssi.append(f"{label}ssi")
                indicators[f"{label}ssi"] = i * 3 + 2
            nonphase.update(optional)
        systems[system] = ObservationRows(
            labels,
            indices,
            indicators,
            use_native=use_native,
            use_jit=use_jit,
            numeric=numeric,
            optional=optional,
            scales=hdr.get("scale_factors", {}).get(system),
        )
        # A variable can be shared by several constellations. Inferring
        # this from finite values loses signals in short or sparse slices.
        for name in dict.fromkeys(systems[system].names):
            declared_by[name] = declared_by.get(name, "") + system

    times = []
    offsets = []
    residuals = []
    flags = []
    packed = None
    for i, (t_ns, svs, raws, offset, residual, flag) in enumerate(epochs):
        times.append(t_ns)
        offsets.append(offset)
        residuals.append(residual)
        flags.append(flag)
        if isinstance(raws, BlockRows):
            if packed is None:
                packed = PackedEpochs(list(systems.values()), layouts, native=use_native)
            packed.append(i, raws)
            continue
        for sv, raw in zip(svs, raws):
            systems[sv[0]].append(i, sv, raw)
    if packed is not None:
        packed.flush()
    # RINEX 3.05 section 6.7.1 defines LLI for phase only. Keep other
    # receiver digits just where supplied, including explicit zeros.
    # A shared code may be populated by only one constellation.
    missing = nonphase
    for group in systems.values():
        if not missing:
            break
        missing = group.empty_indicators(missing)
    if missing:
        lli = [name for name in lli if name not in missing]
    data = assemble_observations(
        list(systems.values()), times, measurements + lli + ssi, systems=declared_by
    )
    for name in nonphase - missing:
        data.variables[name].attrs["long_name"] = _NONPHASE_LLI
    attach_epoch_coords(data, offsets, flags)
    _add_residuals(data, residuals)
    return data


def _add_residuals(data: xr.Dataset | xr.DataArray, residuals: list[int | None]) -> None:
    """Expose the same time coordinate on full and timestamp-only reads."""
    if any(r is not None for r in residuals):
        data.coords["time_residual_ps"] = (
            "time",
            np.asarray([r or 0 for r in residuals], dtype=np.int16),
            {"units": "ps"},
        )


def _decode_sv_line(raw: str, n_obs: int) -> np.ndarray:
    """Decode one SV's measurement line into ``(n_obs, 3)`` float array.

    Each measurement occupies a 16-byte cell: 14 chars of value, 1 char LLI,
    1 char SSI. Empty cells (whitespace) become ``NaN``.
    """
    out = np.full((n_obs, 3), np.nan, dtype=float)
    # Pad the line to the full width so we don't have to bounds-check below.
    padded = raw.ljust(n_obs * _CELL_WIDTH)
    for k in range(n_obs):
        cell = padded[k * _CELL_WIDTH : (k + 1) * _CELL_WIDTH]
        value_part = cell[:_FIELD_WIDTH]
        if value_part.strip():
            try:
                out[k, 0] = float(value_part)
            except ValueError:
                pass
        lli = cell[_FIELD_WIDTH : _FIELD_WIDTH + 1]
        if lli.strip():
            try:
                out[k, 1] = float(lli)
            except ValueError:
                pass
        ssi = cell[_FIELD_WIDTH + 1 : _CELL_WIDTH]
        if ssi.strip():
            try:
                out[k, 2] = float(ssi)
            except ValueError:
                pass
    return out


def _attach_obs3_attrs(
    data: xr.Dataset,
    hdr: Mapping[Hashable, Any],
    *,
    fn: FileLike,
) -> None:
    """Populate the OBS3 attribute keys (interval, position, time_system, ...)."""
    attach_station_attrs(data, hdr)
    data.attrs["version"] = hdr.get("version", 0)
    if "interval" in hdr:
        data.attrs["interval"] = hdr["interval"]
    elif "time" in data.coords and data.time.size >= 2:
        try:
            steps = np.diff(data.time.values) / np.timedelta64(1, "ns")
            if "time_residual_ps" in data.coords:
                steps = steps * 1000 + np.diff(data.time_residual_ps.values)
                data.attrs["interval"] = float(np.median(steps) / 1e12)
            else:
                data.attrs["interval"] = float(np.median(steps) / 1e9)
        except (TypeError, ValueError):
            data.attrs["interval"] = float("nan")
    else:
        data.attrs["interval"] = float("nan")

    data.attrs["rinextype"] = "obs"
    data.attrs["fast_processing"] = 0
    data.attrs["time_system"] = determine_time_system(hdr)
    if isinstance(fn, Path):
        data.attrs["filename"] = fn.name
    if "position" in hdr:
        data.attrs["position"] = hdr["position"]
        if "position_geodetic" in hdr:
            data.attrs["position_geodetic"] = hdr["position_geodetic"]
    if "RCV CLOCK OFFS APPL" in hdr:
        try:
            data.attrs["receiver_clock_offset_applied"] = int(hdr["RCV CLOCK OFFS APPL"])
        except (KeyError, ValueError):
            pass


def obstime3(
    fn: FileLike, *, verbose: bool = False, precise: bool = False
) -> np.ndarray | xr.DataArray:
    """Read just the RINEX 3/4 observation epochs, excluding special events.

    The default returns a NumPy ``datetime64[us]`` array in file order.
    Set ``precise=True`` for an xarray ``datetime64[ns]`` DataArray with
    optional receiver offset and flag coordinates. If
    RINEX 4.02 extra digits are present the ``time_residual_ps`` coordinate
    gives the remaining 0 to 999 picoseconds for each epoch. Compact
    RINEX scans check record boundaries and clock differences and skip
    the observation values.
    """
    times_ns: list[int] = []
    residuals: list[int | None] = []
    offsets: list[float | None] = []
    flags: list[int] = []
    with _index_stream(fn) as f:
        # Consume the header even on microsecond scans. A COMMENT can
        # start with a verbatim epoch and the product type must match.
        header = obsheader3(f)
        has_ps = precise and header["version"] >= 4.02
        compact = numeric_rows(f, fn, (), False)
        if compact is not None:
            compact.index_only = True
        # Scanning for epoch markers works without any native extension.
        # Leave caller streams and compact differential state line-oriented.
        lines = (
            iter(Obs3Blocks(f, markers_only=True).next_header, "")
            if _can_read_blocks(fn, f)
            else iter(f)
        )
        for line in lines:
            if not line.startswith("> ") or line[31:32] not in ("0", "1"):
                continue
            if line.startswith("COMMENT", 60):
                continue
            try:
                if int(line[32:35]) < 0:
                    continue
                ns = parse_obs3_epoch_ns(line)
            except (ValueError, IndexError):
                log.debug("not a time line: %r", line[:80])
                continue
            if has_ps:
                extra_ns, residual = _extra_digits(line)
                ns += extra_ns
                residuals.append(residual)
            if precise:
                offsets.append(receiver_offset(line[40:56]))
                flags.append(int(line[31]))
            times_ns.append(ns)
    arr_ns = np.asarray(times_ns, dtype="int64").view("datetime64[ns]")
    if precise:
        data = xr.DataArray(arr_ns, dims="time", coords={"time": arr_ns}, name="time")
        attach_epoch_coords(data, offsets, flags)
        _add_residuals(data, residuals)
        return data
    return arr_ns.astype("datetime64[us]")


__all__ = ["obstime3", "rinexobs3"]
