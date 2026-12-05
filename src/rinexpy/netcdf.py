"""NetCDF / HDF5 round-trip helpers.

The wire format is the same NetCDF4 layout georinex emits: one HDF5 group
per RINEX kind (``OBS``, ``NAV``), light zlib compression on every variable,
fletcher32 checksums for tamper detection.

Round-tripping a `.nc` file produced by georinex is a tested invariant — see
``tests/test_netcdf.py``.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import xarray as xr

from ._obs import _APPLIED_FIELDS, applied_corrections, storage_factors
from ._time import _interval_ticks, observation_bounds
from ._types import FileLike, MeasSelection
from .glonass import _BIAS_ATTR
from .phase_shifts import _parse_shifts, _shift_lines

log = logging.getLogger(__name__)

#: Compression encoding applied to every data variable. ``complevel=1`` is
#: the cost/benefit sweet spot — higher levels save very little space at
#: significant CPU cost (georinex defaulted here too).
ENC = {"zlib": True, "complevel": 1, "fletcher32": True}


_GROUPS = ("OBS", "NAV", "SP3", "CLK", "SINEX", "TRO", "MET")


def _restore_header(attrs: dict) -> None:
    """Restore structured clock attributes and list-valued MET labels."""
    if attrs.get("rinextype") == "clk" and "rinexpy_clock_metadata" in attrs:
        attrs.update(json.loads(attrs.pop("rinexpy_clock_metadata")))
    elif attrs.get("rinextype") == "met" and "obs_codes" in attrs:
        codes = attrs["obs_codes"]
        attrs["obs_codes"] = [codes] if isinstance(codes, str) else list(codes)


def _catalog(path: Path) -> dict[str, tuple[str | None, dict]]:
    """Inspect available products once without opening their xarray variables."""
    entries: dict[str, tuple[str | None, dict]] = {}
    try:
        import netCDF4
    except ImportError:
        # Opening one xarray Dataset per candidate group decodes the
        # coordinates twice, even for a simple header query.
        if "h5netcdf" in xr.backends.list_engines():
            with path.open("rb") as raw:
                is_hdf5 = raw.read(8) == b"\x89HDF\r\n\x1a\n"
            if is_hdf5:
                import h5netcdf

                with h5netcdf.File(path, mode="r") as file:
                    kind = str(file.attrs.get("rinextype", "")).upper()
                    if kind in _GROUPS and file.variables:
                        entries[kind.lower()] = (None, dict(file.attrs))
                    for name in _GROUPS:
                        if name in file.groups:
                            entries[name.lower()] = (name, dict(file.groups[name].attrs))
                return entries
        # Keep supporting installations with only an alternative xarray
        # engine, including ungrouped NetCDF3 products.
        with xr.open_dataset(path) as root:
            attrs = dict(root.attrs)
            kind = str(attrs.get("rinextype", "")).upper()
            if kind in _GROUPS and root.variables:
                entries[kind.lower()] = (None, attrs)
        for name in _GROUPS:
            try:
                with xr.open_dataset(path, group=name) as dataset:
                    entries[name.lower()] = (name, dict(dataset.attrs))
            except (OSError, ValueError):
                continue
    else:
        with netCDF4.Dataset(path) as root:
            kind = str(getattr(root, "rinextype", "")).upper()
            if kind in _GROUPS and root.variables:
                entries[kind.lower()] = (None, {k: root.getncattr(k) for k in root.ncattrs()})
            for name in _GROUPS:
                if name in root.groups:
                    product = root.groups[name]
                    attrs = {k: product.getncattr(k) for k in product.ncattrs()}
                    entries[name.lower()] = (name, attrs)
    return entries


def netcdf_info(path: Path) -> dict:
    """Read product attributes and close the file before returning."""
    entries = _catalog(path)
    attrs = {}
    for _, metadata in entries.values():
        _restore_header(metadata)
        attrs.update(metadata)
    attrs["rinextype"] = list(entries)
    return attrs


def open_products(path: Path) -> xr.Dataset | dict[str, xr.Dataset]:
    """Open all recognised products lazily, closing partial results on error."""
    opened = _open_by_kind(path)
    return next(iter(opened.values())) if len(opened) == 1 else opened


def _open_by_kind(path: Path) -> dict[str, xr.Dataset]:
    entries = _catalog(path)
    if not entries:
        raise ValueError(f"no recognised rinexpy products in {path}")
    opened = {}
    try:
        for kind, (group, _) in entries.items():
            opened[kind] = xr.open_dataset(path, group=group)
            _restore_header(opened[kind].attrs)
    except BaseException:
        for dataset in opened.values():
            dataset.close()
        raise
    return opened


def open_product(path: Path, group: str) -> xr.Dataset:
    """Open a requested group, accepting a labelled root for the matching product."""
    try:
        return xr.open_dataset(path, group=group)
    except OSError as exc:
        if group in _GROUPS and _catalog(path).get(group.lower(), ("",))[0] is None:
            return xr.open_dataset(path)
        raise LookupError(f"group {group} not found in {path}: {exc}") from exc


def check_destination(source: FileLike, path: Path | None) -> None:
    """Protect a file used as both input and output, including aliases."""
    if path is None:
        return
    name = source if isinstance(source, (str, Path)) else getattr(source, "name", None)
    if isinstance(name, (str, Path)):
        original = Path(name).expanduser()
        if path.exists() and original.exists() and path.samefile(original):
            raise ValueError(f"output would replace the input file {original}")


def _regular_time_slice(
    ns: np.ndarray,
    ps: np.ndarray | None,
    bounds: tuple[int, int] | None,
    spacing_ps: int,
) -> slice | None:
    """Use a storage-level stride only after verifying the entire time grid."""
    if ns.size < 2 or ns[0] == np.iinfo(np.int64).min:
        return None
    step = int(ns[1]) - int(ns[0])
    # Endpoint checks quickly rule out many real recordings with gaps.
    # They are insufficient by themselves for late or jittery samples.
    if not 0 < step < 1 << 63 or int(ns[-1]) - int(ns[0]) != (ns.size - 1) * step:
        return None
    if not np.all(np.diff(ns) == step):
        return None
    first = int(ns[0]) * 1000
    if ps is not None:
        if (
            ps.shape != ns.shape
            or ps.dtype.kind not in "iu"
            or not 0 <= int(ps[0]) < 1000
            or not np.all(ps == ps[0])
        ):
            return None
        first += int(ps[0])
    period = step * 1000
    start, stop = 0, ns.size
    if bounds is not None:
        start = max(start, (bounds[0] - first + period - 1) // period)
        stop = min(stop, (bounds[1] - first) // period + 1)
        if start >= stop:
            return slice(0, 0)
    stride = max(1, (spacing_ps + period - 1) // period)
    return slice(start, stop, min(stride, stop - start))


def _time_indices(
    ds: xr.Dataset, tlim: tuple[datetime, datetime] | None, spacing_ps: int
) -> np.ndarray | slice:
    """Keep actual epochs, including any fractional nanoseconds from RINEX 4."""
    ns = ds.time.values.astype("datetime64[ns]", copy=False).view("i8")
    extra = ds.coords.get("time_residual_ps")
    ps = extra.values if extra is not None else None
    bounds = observation_bounds(tlim, resolution_ps=1)
    regular = _regular_time_slice(ns, ps, bounds, spacing_ps)
    if regular is not None:
        return regular
    if ps is None:
        ps = np.zeros(ns.size, dtype=np.int16)
    indices = np.arange(ns.size)
    if bounds:
        (begin, first), (end, last) = (divmod(bound, 1000) for bound in bounds)
        inside = ((ns > begin) | ((ns == begin) & (ps >= first))) & (
            (ns < end) | ((ns == end) & (ps <= last))
        )
        indices = indices[inside]
    if not spacing_ps:
        return indices
    kept = []
    next_ps = None
    for i in indices:
        stamp = int(ns[i]) * 1000 + int(ps[i])
        if next_ps is None or stamp >= next_ps:
            kept.append(i)
            next_ps = stamp + spacing_ps
    return np.asarray(kept, dtype=np.intp)


def _selected_obs_metadata(ds: xr.Dataset, use: set[str] | None) -> xr.Dataset:
    """Apply text-reader metadata selection without inspecting any signal values.

    A stored signal may describe several constellations. Taking only its
    GPS columns must also drop GLONASS-only corrections and divisors, even
    when every selected value is missing in the requested time range.
    """
    if not use and "phase_shifts" not in ds.attrs:
        return ds
    selected = ds.copy(deep=False)
    attrs = selected.attrs
    variables = selected.variables
    metadata = {name: variables[name].attrs for name in selected.data_vars}
    if use:
        for label, key in _APPLIED_FIELDS.items():
            if key in attrs:
                rows = applied_corrections(attrs.pop(key), label)
                kept = [row for row in rows if row[0] in use]
                if kept:
                    attrs[key] = "\n".join(kept)
        for name, meta in metadata.items():
            if "systems" in meta:
                meta["systems"] = "".join(s for s in meta["systems"] if s in use)
            if "R" not in use:
                meta.pop(_BIAS_ATTR, None)
            if "scale_factors" in meta:
                factors = storage_factors(meta.pop("scale_factors"), str(name))
                # RINEX 2.20 has one wildcard divisor for all systems.
                kept = [f"{s}={v}" for s, v in factors.items() if s == "*" or s in use]
                if kept:
                    meta["scale_factors"] = " ".join(kept)
    if "phase_shifts" in attrs:
        shifts = _parse_shifts(attrs.pop("phase_shifts"))
        fields = {
            system: [
                name
                for name, meta in metadata.items()
                if isinstance(name, str)
                and len(name) == 3
                and name.startswith("L")
                and system in meta.get("systems", system)
            ]
            for system in shifts
            if not use or system in use
        }
        records = "\n".join(_shift_lines(shifts, fields))
        if records:
            attrs["phase_shifts"] = records
    return selected


def select_product(
    ds: xr.Dataset,
    kind: str,
    *,
    use: set[str] | None,
    tlim: tuple[datetime, datetime] | None,
    meas: MeasSelection = None,
    interval: float | int | timedelta | None = None,
) -> xr.Dataset:
    """Subset a product without reading unrelated measurement arrays."""
    # Project signals first so xarray only constructs time and satellite
    # indexers for the small set of variables the caller will access.
    if kind in ("obs", "met") and (use or meas):
        prefixes = (meas,) if isinstance(meas, str) else tuple(meas or ())
        if prefixes and not prefixes[0].strip():
            prefixes = ()
        drop = []
        variables = ds.variables
        for name in ds.data_vars:
            systems = variables[name].attrs.get("systems", "")
            if (prefixes and not str(name).startswith(prefixes)) or (
                use and systems and use.isdisjoint(systems)
            ):
                drop.append(name)
        if drop:
            ds = ds.drop_vars(drop)
            if kind == "met":
                ds = ds.assign_attrs(obs_codes=list(ds.data_vars))
        if kind == "obs" and (use or prefixes):
            ds = _selected_obs_metadata(ds, use)
    if use and "sv" in ds.coords and ds.sv.ndim == 1:
        # SP3-a uses bare GPS satellite numbers.
        labels = ds.sv.values.astype(str, copy=False)
        mask = [(s.isdigit() and "G" in use) or s[:1] in use for s in labels]
        positions = np.flatnonzero(mask)
        if positions.size != labels.size:
            # Most archives group satellite labels by constellation.
            indexer: np.ndarray | slice = positions
            if not positions.size:
                indexer = slice(0, 0)
            elif positions[-1] - positions[0] + 1 == positions.size:
                indexer = slice(int(positions[0]), int(positions[-1]) + 1)
            ds = ds.isel({ds.sv.dims[0]: indexer})
    spacing = _interval_ticks(interval, resolution_ps=1) if kind in ("obs", "met") else 0
    if (tlim or spacing) and "time" in ds.coords and ds.time.ndim == 1:
        n_times = ds.time.size
        indices = _time_indices(ds, tlim, spacing)
        ds = ds.isel({ds.time.dims[0]: indices})
        if kind == "obs" and "time_offset" in ds.attrs:
            if "receiver_clock_offset" in ds.coords:
                ds = ds.assign_attrs(time_offset=ds.receiver_clock_offset.values.tolist())
            else:
                # Older caches only carry the original offsets as an
                # attribute. A scalar or unrelated metadata has no time
                # dimension and must remain unchanged.
                offsets = np.asarray(ds.attrs["time_offset"])
                if offsets.shape == (n_times,) and offsets.dtype.kind in "iuf":
                    ds = ds.assign_attrs(time_offset=offsets[indices].tolist())
    return ds


def read_selected(
    source: Path,
    out: Path | None,
    *,
    group: str | None = None,
    use: set[str] | None,
    tlim: tuple[datetime, datetime] | None,
    overwrite: bool,
    meas: MeasSelection = None,
    interval: float | int | timedelta | None = None,
) -> xr.Dataset | dict[str, xr.Dataset]:
    """Filter a single group or an archive, retaining lazy file ownership."""
    products = {group.lower(): open_product(source, group)} if group else _open_by_kind(source)
    selected = {}
    try:
        for name, original in products.items():
            kind = str(original.attrs.get("rinextype", name)).lower()
            part = select_product(original, kind, use=use, tlim=tlim, meas=meas, interval=interval)
            if part is not original:
                part.set_close(original.close)
            selected[name] = part
        if out is not None:
            _write_products(
                {group or name.upper(): ds for name, ds in selected.items()},
                out,
                overwrite=overwrite,
            )
    except BaseException:
        for dataset in products.values():
            dataset.close()
        raise
    return next(iter(selected.values())) if len(selected) == 1 else selected


def write_dataset(
    ds: xr.Dataset, path: Path, *, group: str | None, overwrite: bool = False
) -> Path:
    """Write a parsed RINEX dataset to a NetCDF4 file.

    Parameters
    ----------
    ds:
        The parsed dataset to persist.
    path:
        Output ``.nc`` path. Parent directories are not created.
    group:
        The HDF5 group name, e.g. ``"OBS"``, or None for a new root dataset.
    overwrite:
        If True, replace any existing file. If False and the file already
        contains a dataset under ``group``, a ``ValueError`` is raised.

    Returns
    -------
    pathlib.Path
        The (resolved) path that was written to.

    Raises
    ------
    ValueError
        If ``overwrite=False`` and ``group`` already exists in the file.
    """
    path = Path(path).expanduser()
    _write_products({group: ds}, path, overwrite=overwrite)
    return path


def _write_products(
    products: Mapping[str | None, xr.Dataset], path: Path, *, overwrite: bool
) -> None:
    """Stage a complete replacement, preserving unrelated groups on append.

    Updates require enough space for a copy of the existing archive. Each
    archive should have just one writer. Readers see the old file until
    every new group has been encoded and closed successfully.
    """
    if not products:
        raise ValueError("no NetCDF products to write")
    if path.is_symlink():
        path = path.resolve(strict=True)
    existing = path.exists()
    append = existing and not overwrite
    if append:
        if None in products:
            raise ValueError(f"{path} already exists. Pass overwrite=True to replace")
        catalog = _catalog(path)
        for group in products:
            assert group is not None
            if group in _GROUPS:
                present = group.lower() in catalog
            else:
                try:
                    with xr.open_dataset(path, group=group):
                        present = True
                except OSError:
                    present = False
            if present:
                raise ValueError(
                    f"{group!r} already present in {path}. Pass overwrite=True to replace"
                )
    with TemporaryDirectory(dir=path.parent, prefix=".rinexpy-") as scratch:
        staged = Path(scratch) / "archive.nc"
        if append:
            shutil.copyfile(path, staged)
        for group, ds in products.items():
            _encode_product(ds, staged, group=group, append=append)
            append = True
        if existing:
            shutil.copymode(path, staged)
            staged.replace(path)
        else:
            # An exclusive publish also protects a file created during encoding.
            path.hardlink_to(staged)


def _encode_product(ds: xr.Dataset, path: Path, *, group: str | None, append: bool) -> None:
    """Encode one product in a private staging file."""

    # Some xarray releases default to scipy even when h5netcdf is
    # available. Only a NetCDF4 writer supports groups and compression.
    engines = xr.backends.list_engines()
    engine: Literal["netcdf4", "h5netcdf"]
    if "netcdf4" in engines:
        engine = "netcdf4"
    elif "h5netcdf" in engines:
        engine = "h5netcdf"
    else:
        raise ValueError("NetCDF export requires netCDF4 or h5netcdf. Install rinexpy[netcdf]")

    # Pandas >= 0.25 forces datetime64[ns]; xarray respects that when writing.
    if "time" in ds.coords and ds.time.dtype != "datetime64[ns]":
        ds = ds.assign_coords(time=ds.time.astype("datetime64[ns]"))

    if ds.attrs.get("rinextype") == "clk":
        # Clock labels contain slashes and leading number signs. Also preserve the
        # station list when it has only zero or one element.
        ds = ds.copy(deep=False)
        special = {
            k: ds.attrs.pop(k)
            for k in list(ds.attrs)
            if not str(k).isidentifier() or k == "stations"
        }
        ds.attrs["rinexpy_clock_metadata"] = json.dumps(special)
    enc = dict.fromkeys(ds.data_vars, ENC)
    ds.to_netcdf(
        path,
        group=group,
        mode="a" if append else "w",
        encoding=enc,
        format="NETCDF4",
        engine=engine,
    )


__all__ = ["ENC", "write_dataset"]
