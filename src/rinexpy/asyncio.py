"""Async readers for individual files, batches and bounded streams.

Reads run outside the event loop. Use :func:`rinexpy.batch_convert` for
process-parallel conversion of CPU-heavy workloads to NetCDF.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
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


async def aiter_load(
    files: Iterable[Path | str],
    *,
    max_concurrency: int = 4,
    ordered: bool = True,
    **kwargs: Any,
) -> AsyncIterator[tuple[Path | str, Any]]:
    """Read files with a bounded number of outstanding tasks.

    Parameters
    ----------
    files:
        An iterable of file paths. It is consumed as the caller makes
        progress, so a generator need not list an entire archive up front.
    max_concurrency:
        Maximum number of outstanding files, including completed results
        waiting for the caller. Default four. NetCDF I/O is serialized.
    ordered:
        Preserve input order by default. False yields available results
        without waiting for earlier files.
    **kwargs:
        Options forwarded to :func:`rinexpy.load`.

    Yields
    ------
    tuple
        Input path and its loaded dataset, product dictionary or exception.
        A bad file does not interrupt the rest of the batch.

    Notes
    -----
    For early exit, use ``contextlib.aclosing`` to cancel pending work
    immediately. Synchronous reads or writes that have already started in
    a worker thread may still finish after cancellation.
    """
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError("max_concurrency must be a positive integer")
    source = iter(files)
    pending: dict[asyncio.Task[Any], Path | str] = {}
    exhausted = False
    try:
        while True:
            while len(pending) < max_concurrency and not exhausted:
                try:
                    path = next(source)
                except StopIteration:
                    exhausted = True
                    break
                pending[asyncio.create_task(aload(path, **kwargs))] = path
            if not pending:
                break
            if ordered:
                task = next(iter(pending))
            else:
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                task = next(work for work in pending if work.done())
            path = pending.pop(task)
            try:
                result = await task
            except Exception as exc:
                result = exc
            yield path, result
            del result, task
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


async def aload_many(
    files: Iterable[Path | str], *, max_concurrency: int = 4, **kwargs: Any
) -> list:
    """Read a batch in input order with at most four outstanding files by default.

    Parameters
    ----------
    files:
        Paths to read.
    max_concurrency:
        Positive limit on outstanding files.
    **kwargs:
        Options forwarded to :func:`rinexpy.load`.

    Returns
    -------
    list
        Each element contains the loaded product or its exception. For
        archives too large to retain all results, iterate :func:`aiter_load`.
    """
    return [item async for _, item in aiter_load(files, max_concurrency=max_concurrency, **kwargs)]


__all__ = ["aiter_load", "aload", "aload_many"]
