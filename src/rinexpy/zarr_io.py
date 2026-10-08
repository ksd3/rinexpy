"""Write portable chunked observation stores with xarray."""

from __future__ import annotations

import inspect
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any, Literal

import xarray as xr


def _chunked(ds: xr.Dataset, chunks: Mapping[str, int] | None) -> xr.Dataset:
    """Regularize file-edge Dask blocks and match the stored chunk encoding."""
    widths: dict[Hashable, int] = {}
    for dim, width in (chunks or {}).items():
        if dim not in ds.dims:
            raise ValueError(f"unknown chunk dimension {dim!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"chunk size for {dim!r} must be a positive integer")
        widths[dim] = width
    lazy = False
    for var in ds.variables.values():
        if var.chunks is None:
            continue
        lazy = True
        for axis, blocks in zip(var.dims, var.chunks, strict=True):
            # Zarr permits only the very last block to be shorter. Keep
            # normal layouts intact, including an already short final block.
            if blocks[-1] > blocks[0] or any(n != blocks[0] for n in blocks[:-1]):
                widths.setdefault(axis, max(blocks))
    if not widths:
        return ds

    # Eager inputs can be chunked on disk without installing Dask. Never
    # update a caller's encoding in place, even when reopening another store.
    result = ds.chunk(widths) if lazy else ds.copy(deep=False)
    for var in result.variables.values():
        if any(dim in widths for dim in var.dims):
            if var.chunks is not None:
                shape = tuple(blocks[0] or 1 for blocks in var.chunks)
            else:
                shape = tuple(
                    widths.get(dim, n or 1) for dim, n in zip(var.dims, var.shape, strict=True)
                )
            var.encoding = {**var.encoding, "chunks": shape}
    return result


def to_zarr(
    ds: xr.Dataset,
    store: Path | str,
    *,
    mode: Literal["w", "w-", "a", "r+"] = "w",
    consolidated: bool | None = None,
    zarr_format: Literal[2, 3] | None = None,
    chunks: Mapping[str, int] | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> Path | str:
    """Write a parsed RINEX dataset to a Zarr store.

    Parameters
    ----------
    ds:
        Dataset to write.
    store:
        Filesystem path or URL supported by the installed Zarr and
        fsspec backends, for example ``"memory://staging/obs.zarr"``.
    mode:
        ``"w"`` replaces the store, ``"w-"`` fails on an existing path,
        and ``"a"`` adds or replaces variables. Default ``"w"``.
    consolidated:
        Write consolidated metadata. Defaults to true on new format-2
        stores and false for an explicit format-3 request.
    zarr_format:
        Use format 2 for new stores by default, even with Zarr 3 installed.
        This keeps satellite strings and consolidated metadata readable by
        older clients. Set 3 to opt into the newer on-disk representation
        with compatible xarray and Zarr versions. When updating a store
        without a format choice, xarray detects its format.
    chunks:
        Positive on-disk chunk lengths by dimension, for example
        ``{"time": 2880}`` for days of 30-second measurements. Irregular
        Dask chunks at file boundaries are automatically made uniform.
        Eager arrays need no Dask dependency.
    storage_options:
        Filesystem options passed to xarray for URL stores. The matching
        filesystem driver must be installed separately.

    Returns
    -------
    pathlib.Path or str
        Local path after home directory expansion or the original URL.
    """
    if zarr_format is not None and zarr_format not in (2, 3):
        raise ValueError("zarr_format must be 2 or 3")
    if zarr_format is None and mode in ("w", "w-"):
        zarr_format = 2
    if consolidated is None and zarr_format is not None:
        consolidated = zarr_format == 2

    kwargs: dict[str, Any] = {}
    if zarr_format is not None:
        # Older supported xarray releases only accept zarr_version.
        params = inspect.signature(xr.Dataset.to_zarr).parameters
        kwargs["zarr_format" if "zarr_format" in params else "zarr_version"] = zarr_format
    if "time" in ds.coords and ds.time.dtype != "datetime64[ns]":
        ds = ds.assign_coords(time=ds.time.astype("datetime64[ns]"))
    ds = _chunked(ds, chunks)
    path: Path | str
    if isinstance(store, str) and "://" in store:
        path = store
        if storage_options:
            kwargs["storage_options"] = dict(storage_options)
    else:
        if storage_options:
            raise ValueError("storage_options require a URL store")
        path = Path(store).expanduser()
    ds.to_zarr(path, mode=mode, consolidated=consolidated, **kwargs)
    return path


__all__ = ["to_zarr"]
