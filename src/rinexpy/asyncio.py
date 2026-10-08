"""asyncio-friendly variants of the synchronous loaders.

Each ``aload``/``aload_many`` runs the synchronous reader in a thread
pool, so it composes with other ``async`` workflows without blocking the
event loop. There's no actual concurrency speedup over a thread per file
because the readers are CPU-bound, but the API is convenient when the
calling app is already async (web servers, agents, etc.).

For CPU-parallel batch reads, prefer
:func:`rinexpy.batch_convert(..., workers=N)` which uses
``multiprocessing``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .api import load

# The first submission starts this thread. Keep open, read and close in
# the same worker, even when clients use separate asyncio event loops.
# https://unidata.github.io/netcdf4-python/#module-netCDF4
_NETCDF_IO = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rinexpy-netcdf")


def _netcdf_load(fn: Path | str, options: dict[str, Any]):
    products = load(fn, **options)
    datasets = list(products.values()) if isinstance(products, dict) else [products]
    try:
        for ds in datasets:
            ds.load()
    finally:
        for ds in datasets:
            ds.close()
    return products


async def aload(fn: Path | str, **kwargs: Any):
    """Async wrapper around :func:`rinexpy.load`.

    Reads ordinary text and compressed files in the default executor.
    NetCDF input and output share a dedicated worker because the native
    NetCDF library does not support concurrent access. That worker eagerly
    loads and closes every selected group before returning it. Avoid
    concurrent direct NetCDF calls outside this module.
    """
    if Path(fn).suffix.lower() == ".nc" or kwargs.get("out") is not None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_NETCDF_IO, _netcdf_load, fn, kwargs)
    return await asyncio.to_thread(load, fn, **kwargs)


async def aload_many(files: Iterable[Path | str], **kwargs: Any) -> list:
    """Concurrently load multiple files (one task per file).

    Returns the parsed datasets in input order, with exceptions
    propagated as ``Exception`` instances inside the result list (so a
    bad file doesn't kill the whole batch).
    """
    tasks = [asyncio.create_task(aload(f, **kwargs)) for f in files]
    return await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["aload", "aload_many"]
