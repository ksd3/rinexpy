"""Single-pass RINEX 2 observation reader.

All constellations share the OBS2 header's measurement list. Collect one
row per selected satellite and form the sorted time-by-SV arrays once,
without predicting file length or placing bounds on satellite numbers.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from datetime import datetime, timedelta
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import IO, Any

import numpy as np
import xarray as xr

from . import _jit, _native
from ._common import check_ram, check_unique_times, determine_time_system
from ._crinex_io import numeric_rows
from ._io import _index_stream, opener
from ._obs import (
    ObservationRows,
    assemble_observations,
    attach_epoch_coords,
    attach_station_attrs,
    receiver_offset,
)
from ._time import (
    _interval_ticks,
    normalize_tlim,
    observation_bounds,
    parse_obs2_epoch_ns,
)
from ._types import FileLike, MeasSelection, SystemSelection, TimeLimit
from .headers import obsheader2

# All single-letter satellite-system codes we recognize for SV labels.
_DEFAULT_SYSTEMS: frozenset[str] = frozenset({"C", "E", "G", "I", "J", "R", "S"})


def rinexobs2(
    fn: FileLike,
    use: SystemSelection = None,
    *,
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    fast: bool = True,
    interval: float | int | timedelta | None = None,
) -> xr.Dataset:
    """Read RINEX-2 OBS data, merging across all selected systems.

    Parameters
    ----------
    fn:
        Path or open text stream of a RINEX-2 OBS file.
    use:
        Optional set/iterable of single-letter system codes to keep
        (e.g. ``{"G", "R"}`` for GPS+GLONASS only). ``None`` means all.
    tlim:
        Inclusive datetimes, NumPy datetime64 values or ISO strings
        in the file's time system. ISO bounds preserve all seven OBS2
        fractional digits. Explicit offsets convert to UTC clock
        readings without applying any GPS/UTC leap-second correction.
    useindicators, meas, verbose, fast:
        Same semantics as in georinex; see :func:`rinexsystem2` for details.
    interval:
        Minimum time since the last retained epoch, as a timedelta or
        non-negative seconds. All seven fractional digits of the epoch
        participate in the comparison.

    Returns
    -------
    xarray.Dataset
        Combined dataset with ``time`` and ``sv`` coords, one data variable
        per observation type (plus optional ``L1lli`` / ``C1ssi`` columns
        when ``useindicators`` is set). Populated code indicators such as
        ``P2lli`` preserve the RINEX 2 anti-spoofing flag (bit 2).
        Measurements with a RINEX 2.20 ``OBS SCALE FACTOR`` are divided by
        that factor. The variable's ``scale_factors`` attribute preserves
        the original storage precision, e.g. ``*=10``.
        The optional ``receiver_clock_offset``
        coordinate gives seconds per epoch, with NaN for missing entries.
        The legacy ``attrs["time_offset"]`` list describes the original load.
        The optional ``epoch_flag`` coordinate marks power failures with 1.
        Signals use disjoint writable arrays. Up to five signals may share
        one allocation of at most 12 MiB. Use ``meas`` to limit the read or
        ``data.C1.copy(deep=True)`` to keep one signal independently.

    Raises
    ------
    ValueError
        If a satellite list is malformed, an observation block ends
        before all its rows arrive, or a special event redefines the
        observation columns or GLONASS frequency table mid-file.
    """
    (observations,) = _iter_obs2_chunks(
        fn,
        use=use,
        tlim=tlim,
        useindicators=useindicators,
        meas=meas,
        verbose=verbose,
        fast=fast,
        interval=interval,
    )
    return observations


def _iter_obs2_chunks(
    fn: FileLike,
    *,
    chunk_size: int | None = None,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    fast: bool = True,
    interval: float | int | timedelta | None = None,
) -> Iterator[xr.Dataset]:
    """Read selected OBS2 epochs in bounded batches or one bulk dataset.

    Keep a single epoch iterator across all chunks. Decimation, event
    handling and midnight crossings therefore do not reset at boundaries.
    Empty batches are omitted except in bulk mode (``chunk_size=None``).
    """
    if chunk_size is not None and (
        isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    tlim = normalize_tlim(tlim)
    spacing = _interval_ticks(interval, resolution_ps=1000)
    systems = _DEFAULT_SYSTEMS if use is None else frozenset([use] if isinstance(use, str) else use)
    with opener(fn) as f:
        hdr = obsheader2(f, useindicators=useindicators, meas=meas)
        if hdr["systems"] != "M":
            systems = systems.intersection({hdr["systems"]})
        if not systems:
            if chunk_size is None:
                yield _empty_observations([])
            return

        fields = hdr["fields"]
        names, optional = _build_field_list(fields, useindicators)
        indicators = {name: i for i, name in enumerate(names) if i % 3} if useindicators else {}
        # A filtered signal can occur entirely on a continuation line.
        # Avoid padding and joining records outside the requested span.
        nl_sv = hdr["Nl_sv"]
        indices = hdr["fields_ind"]
        leading = int(indices[0]) // 5 if fields else 0
        stop = int(indices[-1]) // 5 + 1 if fields else 0
        needed = stop - leading
        native = _native.is_enabled()
        jit = not native and _jit.is_enabled()
        compact = numeric_rows(f, fn, systems, bool(indicators)) if not jit else None
        epochs = (
            _epoch_headers(f, nl_sv, tlim, spacing, numeric=compact is not None)
            if fields
            else iter(())
        )
        while True:
            batch = epochs if chunk_size is None else islice(epochs, chunk_size)
            group = ObservationRows(
                fields,
                indices if compact is not None else indices - leading * 5,
                indicators,
                use_native=native,
                use_jit=jit,
                numeric=compact is not None,
                optional=optional,
                scales=hdr.get("scale_factors", {}).get("*"),
            )
            times: list[int] = []
            offsets: list[float | None] = []
            flags: list[int] = []
            for t_ns, line, count in batch:
                if verbose:
                    print(np.datetime64(t_ns, "ns"), end="\r")
                epoch = len(times)
                times.append(t_ns)
                flags.append(int(line[28]))
                offsets.append(receiver_offset(line[68:80]))
                if compact is not None:
                    labels, rows = compact.read()
                    for sv, row in zip(labels, rows):
                        group.append(epoch, sv, row)
                    continue
                svs = _read_sv_list(f, line, count)
                records = _observation_records(f, count * nl_sv)
                for i, sv in enumerate(svs):
                    if sv[0] not in systems:
                        continue
                    start = i * nl_sv + leading
                    # Pad each record separately. Using readline(80) would
                    # leave the newline or trailing spaces for the next SV.
                    if needed == 1:
                        raw = records[start]
                    elif needed == 2:
                        raw = records[start][:80].ljust(80) + records[start + 1]
                    elif needed == 3:
                        raw = (
                            records[start][:80].ljust(80)
                            + records[start + 1][:80].ljust(80)
                            + records[start + 2]
                        )
                    elif needed == 4:
                        # Mixed L1/L2/L5 and other bands often occupy four
                        # lines. The decoder already clamps the final line.
                        raw = "".join(
                            (
                                records[start][:80].ljust(80),
                                records[start + 1][:80].ljust(80),
                                records[start + 2][:80].ljust(80),
                                records[start + 3],
                            )
                        )
                    else:
                        raw = "".join(row[:80].ljust(80) for row in records[start : start + needed])
                    group.append(epoch, sv, raw)
                del records

            if not times and chunk_size is not None:
                return
            selected = names
            if optional:
                empty = group.empty_indicators(optional)
                selected = [name for name in names if name not in empty]
            obs = _assemble_obs2(group, times, selected, offsets, flags, fn)
            if chunk_size is None or obs.sizes["time"]:
                _attach_obs_attrs(obs, hdr, fast=fast, fn=fn)
                yield obs
            if chunk_size is None or len(times) < chunk_size:
                return


def _assemble_obs2(
    group: ObservationRows,
    times: list[int],
    names: list[str],
    offsets: list[float | None],
    flags: list[int],
    fn: FileLike,
) -> xr.Dataset:
    """Assemble one block and align receiver metadata after pruning it."""
    if group.satellites:
        check_ram(len(names) * len(times) * len(group.satellites) * 8, source=fn)
        obs = assemble_observations([group], times, names)
        # Only keep epochs and satellites containing a selected value.
        # In particular, a narrow signal mask can remove a constellation.
        # Direct access avoids building a DataArray and coordinate map
        # for every field. Once both axes are populated no later field
        # can change the selection.
        arrays = obs.variables
        keep_time = np.zeros(len(times), dtype=bool)
        keep_sv = np.zeros(len(group.satellites), dtype=bool)
        valid = np.empty((keep_time.size, keep_sv.size), dtype=bool)
        for name in dict.fromkeys(names):
            np.isnan(arrays[name].values, out=valid)
            np.logical_not(valid, out=valid)
            keep_time |= valid.any(axis=1)
            keep_sv |= valid.any(axis=0)
            if keep_time.all() and keep_sv.all():
                break
        if not keep_time.all() or not keep_sv.all():
            obs = obs.isel(time=keep_time, sv=keep_sv)
        # Keep receiver metadata aligned with the actual output times,
        # including when a measurement filter removed whole epochs.
        attach_epoch_coords(
            obs,
            np.asarray(offsets, dtype=np.float64)[keep_time],
            np.asarray(flags, dtype=np.int8)[keep_time],
        )
    else:
        obs = _empty_observations(names)
    return obs


def _empty_observations(names: list[str]) -> xr.Dataset:
    return xr.Dataset(
        {name: (("time", "sv"), np.empty((0, 0))) for name in names},
        coords={"time": np.empty(0, "datetime64[ns]"), "sv": np.empty(0, "<U3")},
    )


def rinexsystem2(
    fn: FileLike,
    system: str,
    *,
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    fast: bool = True,
    interval: float | int | timedelta | None = None,
) -> xr.Dataset:
    """Read RINEX-2 OBS data for a single satellite system.

    Parameters
    ----------
    fn:
        Path or open text stream of a RINEX-2 OBS file.
    system:
        Single-letter system code (``G``, ``R``, ``E``, ``C``, ``J``, ``S``, ``I``).
    tlim:
        Inclusive datetime or ISO bounds, as for :func:`rinexobs2`.
    useindicators:
        If True, include LLI and SSI indicator columns in the output.
    meas:
        Optional list of measurement-label prefixes (e.g. ``["L1", "C1"]``)
        to keep.
    verbose:
        If True, print progress to stderr.
    fast:
        Retained for API and metadata compatibility. Both modes read the
        file once and size the arrays from observed epochs and SVs.
    interval:
        Optional decimation: only keep epochs whose spacing is at least this
        far from the previous kept epoch.

    Returns
    -------
    xarray.Dataset
    """
    if not isinstance(system, str):
        raise TypeError("`system` must be a single-letter str")
    return rinexobs2(
        fn,
        use=system,
        tlim=tlim,
        useindicators=useindicators,
        meas=meas,
        verbose=verbose,
        fast=fast,
        interval=interval,
    )


def _build_field_list(fields: list[str], useindicators: bool) -> tuple[list[str], set[str]]:
    """Retain uncommon indicators only where the receiver supplies them.

    RINEX 2.11 Table A2 restricts bits 0 and 1 of LLI to phase. Bit 2
    can mark a code observation taken under anti-spoofing (e.g. P2).
    Keep the historical variable list when those columns are all blank.
    """
    if not useindicators:
        return fields, set()
    names = [field + suffix for field in fields for suffix in ("", "lli", "ssi")]
    optional = {field + "lli" for field in fields if not field.startswith("L")}
    optional.update(field + "ssi" for field in fields if field in {"S1", "S2", "S5"})
    return names, optional


def _attach_obs_attrs(
    obs: xr.Dataset, hdr: dict[Hashable, Any], *, fast: bool, fn: FileLike
) -> None:
    """Attach OBS attribute keys (version, interval, position, ...)."""
    attach_station_attrs(obs, hdr)
    obs.attrs["version"] = hdr["version"]
    if "interval" in hdr:
        obs.attrs["interval"] = hdr["interval"]
    elif "time" in obs.coords and obs.time.size >= 2:
        try:
            obs.attrs["interval"] = float(np.median(np.diff(obs.time) / np.timedelta64(1, "s")))
        except (TypeError, ValueError):
            obs.attrs["interval"] = float("nan")
    else:
        obs.attrs["interval"] = float("nan")
    obs.attrs["rinextype"] = "obs"
    obs.attrs["fast_processing"] = int(fast)
    obs.attrs["time_system"] = determine_time_system(hdr)
    if "RCV CLOCK OFFS APPL" in hdr:
        try:
            obs.attrs["receiver_clock_offset_applied"] = int(hdr["RCV CLOCK OFFS APPL"])
        except ValueError:
            pass
    if isinstance(fn, Path):
        obs.attrs["filename"] = fn.name
    if "rxmodel" in hdr:
        obs.attrs["rxmodel"] = hdr["rxmodel"]
    if "position" in hdr:
        obs.attrs["position"] = hdr["position"]
    if "position_geodetic" in hdr:
        obs.attrs["position_geodetic"] = hdr["position_geodetic"]


@lru_cache(maxsize=256)
def _satellite_labels(text: str, count: int) -> tuple[str, ...]:
    """Normalize a repeated group of up to twelve on-disk satellite names."""
    svs = []
    for i in range(0, 3 * count, 3):
        label = text[i : i + 3]
        number = label[1:].strip()
        if len(label) < 3 or not number.isdigit():
            raise ValueError(f"invalid OBS2 satellite label {label!r}")
        # Blank system and space-padded identifiers are both common.
        if label[0] == " " or len(number) < 2:
            label = ("G" if label[0] == " " else label[0]) + number.zfill(2)
        svs.append(label)
    return tuple(svs)


def _read_sv_list(f: IO[str], line: str, count: int) -> Sequence[str]:
    """Reuse unchanged satellite lists without retaining epoch times or clocks."""
    if count <= 12:
        return _satellite_labels(line[32 : 32 + 3 * count], count)
    svs = list(_satellite_labels(line[32:68], 12))
    for start in range(12, count, 12):
        line = f.readline()
        if not line or line[:32].strip():
            raise ValueError("truncated OBS2 satellite list")
        n = min(count - start, 12)
        svs.extend(_satellite_labels(line[32 : 32 + 3 * n], n))
    return svs


def _observation_records(f: IO[str], count: int) -> list[str]:
    """Require a complete OBS2 epoch before associating values with SVs.

    Unlike modern observations these rows carry no satellite ID. One
    missing row can shift every subsequent measurement to a different
    satellite or signal and cause the next epoch to vanish.
    """
    records = list(islice(f, count))
    if len(records) != count:
        raise ValueError(f"truncated OBS2 block, expected {count} rows and found {len(records)}")
    for row in records:
        # A non-empty second F14.3 has a decimal point in column 27.
        # In an epoch that column is blank and column 29 holds a flag.
        if (
            len(row) >= 32
            and row[26] == " "
            and row[28] != " "
            and row[27] == " "
            and row[28] in "0123456"
            and row[29:32].strip().isdigit()
            and (
                (row[18] == "." and row[3] == row[6] == row[9] == " ")
                or (row[28] in "2345" and not row[:26].strip())
            )
        ):
            raise ValueError(f"truncated OBS2 block before epoch {row[:32]!r}")
    return records


def _skip_block(f: IO[str], count: int, nl_sv: int) -> None:
    """Skip satellite-list continuations, then satellite observations."""
    extra = (count - 1) // 12 if count else 0
    _observation_records(f, extra + count * nl_sv)


def _epoch_headers(
    f: IO[str],
    nl_sv: int,
    tlim: tuple[datetime, datetime] | None = None,
    spacing_ns: int = 0,
    *,
    numeric: bool = False,
) -> Iterator[tuple[int, str, int]]:
    """Yield selected headers. The caller consumes each corresponding block."""
    bounds = observation_bounds(tlim, resolution_ps=1000)
    last_kept: int | None = None
    for line in f:
        if len(line) < 32 or line[3] != " " or line[6] != " " or line[9] != " ":
            continue
        try:
            count = int(line[29:32])
        except ValueError:
            continue
        if count < 0:
            continue
        # Special events have a record count in place of the number of
        # satellites. Flag 6 uses the observation layout for cycle slips.
        if line[28] in "2345":
            for _ in range(count):
                label = f.readline()[60:80]
                if "# / TYPES OF OBSERV" in label:
                    raise ValueError("mid-file changes to # / TYPES OF OBSERV are unsupported")
                if "OBS SCALE FACTOR" in label:
                    raise ValueError("mid-file changes to OBS SCALE FACTOR are unsupported")
                if "GLONASS SLOT / FRQ #" in label:
                    raise ValueError("mid-file changes to GLONASS SLOT / FRQ # are unsupported")
            continue
        if line[28] == "6":
            _skip_block(f, count, nl_sv)
            continue
        try:
            t_ns = parse_obs2_epoch_ns(line)
        except ValueError:
            continue
        if bounds is not None and t_ns > bounds[1]:
            break
        if (bounds is not None and t_ns < bounds[0]) or (
            spacing_ns and last_kept is not None and t_ns - last_kept < spacing_ns
        ):
            # Compact rows are advanced by the decoder automatically
            # when the next header is requested.
            if not numeric:
                _skip_block(f, count, nl_sv)
            continue
        last_kept = t_ns
        yield t_ns, line, count


def obstime2(
    fn: FileLike, *, verbose: bool = False, precise: bool = False
) -> np.ndarray | xr.DataArray:
    """Read just the RINEX 2 observation epochs in file order.

    The default returns a NumPy ``datetime64[us]`` array. Set
    ``precise=True`` for an xarray ``datetime64[ns]`` DataArray retaining
    the seventh fractional digit and optional receiver offset and flag
    coordinates. Compact RINEX scans check record boundaries and clock
    differences and skip the observation values.
    """
    times: list[int] = []
    offsets: list[float | None] = []
    flags: list[int] = []
    with _index_stream(fn) as f:
        hdr = obsheader2(f)
        compact = numeric_rows(f, fn, (), False)
        if compact is not None:
            compact.index_only = True
        for t_ns, line, count in _epoch_headers(f, hdr["Nl_sv"], numeric=compact is not None):
            times.append(t_ns)
            if precise:
                offsets.append(receiver_offset(line[68:80]))
                flags.append(int(line[28]))
            if compact is None:
                _skip_block(f, count, hdr["Nl_sv"])
    arr = np.asarray(times, dtype=np.int64).view("datetime64[ns]")
    check_unique_times(arr)
    if precise:
        data = xr.DataArray(arr, dims="time", coords={"time": arr}, name="time")
        attach_epoch_coords(data, offsets, flags)
        return data
    return arr.astype("datetime64[us]")


__all__ = ["obstime2", "rinexobs2", "rinexsystem2"]
