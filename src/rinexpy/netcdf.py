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
from pathlib import Path
from typing import Literal

import xarray as xr

log = logging.getLogger(__name__)

#: Compression encoding applied to every data variable. ``complevel=1`` is
#: the cost/benefit sweet spot — higher levels save very little space at
#: significant CPU cost (georinex defaulted here too).
ENC = {"zlib": True, "complevel": 1, "fletcher32": True}


_GROUPS = ("OBS", "NAV", "SP3", "CLK", "SINEX", "TRO")


def _restore_clock_header(attrs: dict) -> None:
    """Restore only the clock attributes encoded by write_dataset."""
    if attrs.get("rinextype") == "clk" and "rinexpy_clock_metadata" in attrs:
        attrs.update(json.loads(attrs.pop("rinexpy_clock_metadata")))


def _catalog(path: Path) -> dict[str, tuple[str | None, dict]]:
    """Inspect available products once without opening their xarray variables."""
    entries: dict[str, tuple[str | None, dict]] = {}
    try:
        import netCDF4
    except ImportError:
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
        _restore_clock_header(metadata)
        attrs.update(metadata)
    attrs["rinextype"] = list(entries)
    return attrs


def open_products(path: Path) -> xr.Dataset | dict[str, xr.Dataset]:
    """Open all recognised products lazily, closing partial results on error."""
    entries = _catalog(path)
    if not entries:
        raise ValueError(f"no recognised rinexpy products in {path}")
    opened = {}
    try:
        for kind, (group, _) in entries.items():
            opened[kind] = xr.open_dataset(path, group=group)
            _restore_clock_header(opened[kind].attrs)
    except BaseException:
        for dataset in opened.values():
            dataset.close()
        raise
    if len(opened) == 1:
        return next(iter(opened.values()))
    return opened


def open_product(path: Path, group: str) -> xr.Dataset:
    """Open a requested group, accepting a labelled root for the matching product."""
    try:
        return xr.open_dataset(path, group=group)
    except OSError as exc:
        if group in _GROUPS and _catalog(path).get(group.lower(), ("",))[0] is None:
            return xr.open_dataset(path)
        raise LookupError(f"group {group} not found in {path}: {exc}") from exc


def write_dataset(ds: xr.Dataset, path: Path, *, group: str, overwrite: bool = False) -> Path:
    """Write a parsed RINEX dataset to a NetCDF4 file.

    Parameters
    ----------
    ds:
        The parsed dataset to persist.
    path:
        Output ``.nc`` path. Parent directories are not created.
    group:
        The HDF5 group name, e.g. ``"OBS"``, ``"SP3"`` or ``"SINEX"``.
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
    mode = _resolve_mode(path, group, overwrite)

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
    ds.to_netcdf(path, group=group, mode=mode, encoding=enc, format="NETCDF4")
    return path


def _resolve_mode(path: Path, group: str, overwrite: bool) -> Literal["w", "a"]:
    """Return the right ``mode`` argument for ``Dataset.to_netcdf``.

    - ``"w"`` if the file does not exist or ``overwrite=True``.
    - ``"a"`` if the file exists and the requested ``group`` is *not* there.
    - Raises ``ValueError`` if the group is already present and we shouldn't
      clobber it.
    """
    if overwrite or not path.is_file():
        return "w"
    try:
        with xr.open_dataset(path, group=group):
            pass
    except OSError:
        return "a"
    raise ValueError(f"{group!r} already present in {path}; pass overwrite=True to replace")


__all__ = ["ENC", "write_dataset"]
