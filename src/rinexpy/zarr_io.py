"""Write portable chunked observation stores with xarray."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Literal

import xarray as xr


def to_zarr(
    ds: xr.Dataset,
    store: Path | str,
    *,
    mode: Literal["w", "w-", "a", "r+"] = "w",
    consolidated: bool | None = None,
    zarr_format: Literal[2, 3] | None = None,
) -> Path:
    """Write a parsed RINEX dataset to a Zarr store.

    Parameters
    ----------
    ds:
        Dataset to write.
    store:
        Filesystem path for the store.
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

    Returns
    -------
    pathlib.Path
        Path of the store after home directory expansion.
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
    path = Path(store).expanduser()
    ds.to_zarr(path, mode=mode, consolidated=consolidated, **kwargs)
    return path


__all__ = ["to_zarr"]
