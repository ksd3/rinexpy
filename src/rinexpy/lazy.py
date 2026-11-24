"""Defer RINEX observation files to Dask without retaining the measurements."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import xarray as xr

from . import _native
from ._crinex_io import numeric_rows
from ._io import _index_stream, opener
from ._obs import _CELL, attach_epoch_coords
from ._obs3_blocks import BlockRows, PackedEpochs
from ._time import _interval_ticks, normalize_tlim
from ._types import MeasSelection, SystemSelection, TimeLimit
from .api import load
from .headers import obsheader2, obsheader3, rinexinfo
from .obs2 import _iter_obs2_chunks
from .obs3 import (
    _NONPHASE_LLI,
    _add_residuals,
    _attach_obs3_attrs,
    _field_indices,
    _iter_obs3_epochs,
    _read_mode,
)
from .tools import _combine_products, concat_files

log = logging.getLogger(__name__)

_Stamp = tuple[int, int, int, int]
_Schema = dict[str, dict[str, Any]]
_COMPACT_BATCH_BYTES = 1 << 18


def _stamp(path: Path) -> _Stamp:
    """Identify a version of a path without shipping open files to workers."""
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _check(path: Path, stamp: _Stamp) -> None:
    if _stamp(path) != stamp:
        raise RuntimeError(f"{path} changed after indexing, rebuild the dataset with load_lazy")


def _read_checked(path: Path, stamp: _Stamp, options: dict[str, Any]) -> xr.Dataset:
    _check(path, stamp)
    day = load(path, **options)
    _check(path, stamp)
    return day


def _column(day: xr.Dataset, name: str, count: int, positions: np.ndarray | None) -> np.ndarray:
    values = day.variables[name].values
    if positions is None:
        return values
    # Align only requested columns and avoid materializing a full grid
    # of lookup masks and where() tasks on every file during indexing.
    result = np.full((values.shape[0], count), np.nan)
    result[:, positions] = values
    return result


class _FileIndex(NamedTuple):
    path: Path
    stamp: _Stamp
    coordinates: xr.Dataset
    schema: _Schema


class _LabelIndex:
    """Find satellites and optional non-phase LLI digits without dense signal arrays."""

    def __init__(
        self,
        satellites: set[str],
        present: set[str],
        fields: list[tuple[str, int]],
    ) -> None:
        self.satellites = satellites
        self.present = present
        self.indices = [position for _, position in fields]
        self._names = [code + "lli" for code, _ in fields]
        self._offsets = [(16 * j + 14, name) for j, name in zip(self.indices, self._names)]
        self._compact: list[bytes] = []

    def append_packed(
        self, labels: list[str], positions: bytes | np.ndarray, cells: bytes | np.ndarray
    ) -> None:
        self.satellites.update(labels)
        if labels and self._names:
            lli = np.frombuffer(cells, dtype=_CELL)["lli"].reshape(-1, len(self._names))
            seen = ((lli >= ord("0")) & (lli <= ord("9"))).any(axis=0)
            self.present.update(self._names[i] for i in np.flatnonzero(seen))

    def append_text(self, raw: str) -> None:
        for i, name in self._offsets:
            if i < len(raw) and "0" <= raw[i] <= "9":
                self.present.add(name)

    def append_compact(self, raw: bytes) -> None:
        """Compact indicator state depends on previous rows, even across gaps."""
        if not self._names or not raw:
            return
        if self._compact and len(self._compact[0]) != len(raw):
            self.flush_compact()
        self._compact.append(raw)
        if len(self._compact) * len(raw) >= _COMPACT_BATCH_BYTES:
            self.flush_compact()

    def flush_compact(self) -> None:
        if not self._compact:
            return
        # These rows already contain native float64 triples. Read just
        # the selected LLI entries, allowing for short signal counts.
        rows = np.frombuffer(b"".join(self._compact), dtype=np.float64)
        lli = rows.reshape(len(self._compact), -1)[:, 1::3]
        columns = [i for i in self.indices if i < lli.shape[1]]
        seen = np.isfinite(lli[:, columns]).any(axis=0)
        self.present.update(self._names[i] for i in np.flatnonzero(seen))
        self._compact.clear()


def _scan_modern(path: Path, options: dict[str, Any]) -> tuple[xr.Dataset, _Schema]:
    """Scan OBS3/4 epoch headers, satellite IDs and any optional flag columns."""
    use = options["use"]
    systems = {use} if isinstance(use, str) else set(use) if use is not None else None
    svs: set[str] = set()
    indicators = options["useindicators"]
    present: set[str] = set()
    times: list[int] = []
    offsets = []
    residuals = []
    flags = []
    open_index = opener if indicators else _index_stream
    with open_index(path) as stream:
        header = obsheader3(stream, use=systems, meas=options["meas"])
        compact = numeric_rows(stream, path, header["fields"], indicators)
        native = _native.is_enabled()
        spacing = _interval_ticks(options["interval"], resolution_ps=1)
        mode = _read_mode(path, stream, header, native, compact, spacing)
        groups = {}
        layouts = []
        for system, codes in header["fields"].items():
            # Phase LLI and all SSI columns are known from the header.
            # Only non-phase LLI columns depend on the observation text.
            fields = []
            if indicators:
                indices = _field_indices(header, system)
                fields = [(c, i) for c, i in zip(codes, indices) if not c.startswith("L")]
            group = _LabelIndex(svs, present, fields)
            groups[system] = group
            layouts.append((system, group.indices))
        packed = (
            PackedEpochs(list(groups.values()), layouts, native=native) if mode == "pack" else None
        )
        epochs = _iter_obs3_epochs(
            stream,
            header,
            tlim=normalize_tlim(options["tlim"]),
            spacing_ps=spacing,
            compact=compact,
            index_only=not indicators,
            mode=mode,
        )
        for time_ns, labels, rows, offset, remainder, flag in epochs:
            if packed is not None:
                assert isinstance(rows, BlockRows)
                packed.append(len(times), rows)
            else:
                svs.update(labels)
                if indicators and compact is not None:
                    for label, row in zip(labels, cast(list[bytes], rows)):
                        groups[label[0]].append_compact(row)
                elif indicators:
                    for label, raw in zip(labels, cast(list[str], rows)):
                        groups[label[0]].append_text(raw)
            times.append(time_ns)
            offsets.append(offset)
            residuals.append(remainder)
            flags.append(flag)
        if packed is not None:
            packed.flush()
        if indicators and compact is not None:
            for group in groups.values():
                group.flush_compact()

    # Use scalar placeholders so the bulk attribute helper can annotate
    # shared and scaled signals without allocating a time-by-SV array.
    declared: dict[str, str] = {}
    if svs:
        for system, codes in sorted(header["fields"].items()):
            for code in dict.fromkeys(codes):
                declared[code] = declared.get(code, "") + system
        if indicators:
            measurements = declared.copy()
            for code, declared_by in measurements.items():
                if code.startswith("L") or code + "lli" in present:
                    declared[code + "lli"] = declared_by
            for code, declared_by in measurements.items():
                declared[code + "ssi"] = declared_by
    ds = xr.Dataset(
        {key: ((), np.nan, {"systems": value}) for key, value in declared.items()},
        coords={"sv": sorted(svs), "time": np.asarray(times, dtype="datetime64[ns]")},
    )
    attach_epoch_coords(ds, offsets, flags)
    _add_residuals(ds, residuals)
    for key in present:
        ds.variables[key].attrs["long_name"] = _NONPHASE_LLI
    _attach_obs3_attrs(ds, header, fn=path)
    schema = {key: ds.variables[key].attrs for key in declared}
    return ds.drop_vars(list(declared)), schema


def _scan_chunks(path: Path, options: dict[str, Any]) -> tuple[xr.Dataset, _Schema]:
    """Index OBS2 in bounded batches because it removes all-empty rows and columns."""
    svs: set[str] = set()
    schema: _Schema = {}
    times: list[np.ndarray] = []
    offsets: list[np.ndarray] = []
    flags: list[np.ndarray] = []
    attrs: dict[str, Any] = {}
    for block in _iter_obs2_chunks(path, chunk_size=256, **options):
        if not times:
            attrs = block.attrs.copy()
            attrs.pop("time_offset", None)
        svs.update(block.sv.values.tolist())
        for name, variable in block.data_vars.items():
            schema.setdefault(str(name), variable.attrs.copy())
        n = block.sizes["time"]
        times.append(block.time.values)
        offsets.append(
            block.receiver_clock_offset.values
            if "receiver_clock_offset" in block.coords
            else np.full(n, np.nan)
        )
        flags.append(block.epoch_flag.values if "epoch_flag" in block.coords else np.zeros(n, "i1"))
    if not times:
        # Preserve the bulk reader's empty schema.
        empty = load(path, **options)
        return empty.drop_vars(list(empty.data_vars)), {
            str(k): v.attrs.copy() for k, v in empty.data_vars.items()
        }
    ds = xr.Dataset(coords={"time": np.concatenate(times), "sv": sorted(svs)}, attrs=attrs)
    if len(times) > 1:
        # A missing INTERVAL header is inferred from the complete selected
        # time axis. The first block alone can have a different cadence.
        header = obsheader2(path)
        if "interval" not in header:
            ds.attrs["interval"] = float(
                np.median(np.diff(ds.time.values) / np.timedelta64(1, "s"))
            )
    attach_epoch_coords(ds, np.concatenate(offsets), np.concatenate(flags))
    return ds, schema


def _file_index(path: Path, version: int, options: dict[str, Any]) -> _FileIndex:
    stamp = _stamp(path)
    if version in (3, 4):
        index, schema = _scan_modern(path, options)
    else:
        index, schema = _scan_chunks(path, options)
    _check(path, stamp)
    return _FileIndex(path, stamp, index, schema)


def _deferred(
    source: _FileIndex, satellites: np.ndarray, options: dict[str, Any], chunks: dict[str, int]
) -> xr.Dataset:
    import dask.array as da
    from dask import delayed

    path, stamp, index, schema = source
    positions = None
    if not np.array_equal(index.sv.values, satellites):
        positions = np.searchsorted(satellites, index.sv.values)
        index = index.assign_coords(sv=satellites)
    # All fields depend on one key. A multi-signal computation reads each
    # selected file once. Chunk *inside* each file to avoid crossing midnight.
    day = delayed(_read_checked, pure=True)(path, stamp, options)
    dims = ("time", "sv")
    shape = (index.sizes["time"], index.sizes["sv"])
    fields = {}
    for name, attrs in schema.items():
        values = delayed(_column, pure=True)(day, name, len(satellites), positions)
        fields[name] = (dims, da.from_delayed(values, shape=shape, dtype=np.float64), attrs)
    data = xr.Dataset(fields, coords=index.coords, attrs=index.attrs)
    # Only rechunk measurements. Eager receiver metadata is needed for
    # deduplication, including equal nanosecond labels in RINEX 4.02.
    if chunks:
        data = data.chunk(chunks).assign_coords(index.coords)
    return data


def load_lazy(
    files: Iterable[Path | str],
    *,
    chunk_size: int | dict[str, int] | None = None,
    use: SystemSelection = None,
    meas: MeasSelection = None,
    tlim: TimeLimit = None,
    interval: float | int | timedelta | None = None,
    useindicators: bool = False,
    strict: bool = False,
) -> xr.Dataset:
    """Index observation files and defer their measurement arrays to Dask.

    Parameters
    ----------
    files:
        RINEX paths visible to every worker under the same absolute names.
        Keep the files unchanged until computation finishes.
    chunk_size:
        Time chunk length or a dimension mapping, default 1000 epochs.
        Chunk boundaries restart per file. Each active worker still decodes
        a whole selected file. Use :func:`rinexpy.iter_obs_chunks` when a
        single file exceeds memory.
    use, meas, tlim, interval, useindicators:
        Select observations as in :func:`rinexpy.load`. Decimation starts
        separately in each file. Supply signal prefixes here to avoid
        decoding unwanted fields on workers. A computed signal can retain
        up to four neighbors in a shared allocation of at most 12 MiB.
        Use ``.compute().copy(deep=True)`` for independent storage.
    strict:
        Raise on unreadable files or conflicting station identifiers. By
        default indexing errors are logged and those inputs are skipped.
        Incompatible clock, bias or antenna corrections and conflicting
        GLONASS channels for observed satellites always raise.
        Changes or read errors at compute time always raise.

    Returns
    -------
    xarray.Dataset
        Time-sorted and deduplicated, keeping the first input at exact ties.
        Mixed revisions follow :func:`rinexpy.tools.concat_files`, including
        the RINEX 3.02 BeiDou B1 signal rename after source filtering.
        OBS3/4 indexing scans epochs, satellite IDs and any requested
        optional indicator positions. Compact signals are decoded and
        validated at compute time unless indicators are requested.
        Compact indicator selections restore differential state during
        indexing. Older formats need bounded measurement batches to
        discover empty columns. Time slices can skip other files. Non-observation
        inputs retain eager loading followed by chunking. Without the
        ``lazy`` extra the result is a regular eager dataset.

    Examples
    --------
    >>> import rinexpy as rp
    >>> data = rp.load_lazy(["tests/data/demo.10o"], use="G", meas="C1")
    >>> data.C1.isel(time=0).compute().size > 0
    True
    """
    options: dict[str, Any] = {
        "use": tuple(sorted(use)) if use is not None and not isinstance(use, str) else use,
        "meas": tuple(meas) if isinstance(meas, list) else meas,
        "tlim": tlim,
        "interval": interval,
        "useindicators": useindicators,
    }
    try:
        import dask.array  # noqa: F401
    except ImportError:
        log.warning("dask not installed; load_lazy returns eager dataset")
        return concat_files(files, strict=strict, **options)

    if chunk_size is None:
        chunks = {"time": 1000}
    elif isinstance(chunk_size, int):
        chunks = {"time": chunk_size}
    else:
        chunks = chunk_size
    if "time" in chunks and (isinstance(chunks["time"], bool) or chunks["time"] == 0):
        raise ValueError("time chunk size must be positive or -1")
    paths = [Path(file).expanduser().absolute() for file in files]
    inputs = []
    for path in paths:
        try:
            info = None if path.suffix.lower() == ".nc" else rinexinfo(path)
        except (ValueError, LookupError, OSError) as exc:
            if strict:
                raise
            log.warning("%s: %s", path, exc)
            continue
        if info is None or info["rinextype"] != "obs":
            return concat_files(paths, strict=strict, **options).chunk(chunks)
        inputs.append((path, int(info["version"])))

    sources: list[_FileIndex] = []
    for path, version in inputs:
        try:
            sources.append(_file_index(path, version, options))
        except (ValueError, LookupError, OSError) as exc:
            if strict:
                raise
            log.warning("%s: %s", path, exc)
    satellites = np.asarray(
        sorted({sv for src in sources for sv in src.coordinates.sv.values.tolist()})
    )
    parts = [_deferred(src, satellites, options, chunks) for src in sources]
    # Deferred parts are already padded to the global satellite axis.
    # Retain the original labels to check each file's applied corrections.
    return _combine_products(
        parts, dim="time", strict=strict, source_svs=[src.coordinates.sv.values for src in sources]
    )


__all__ = ["load_lazy"]
