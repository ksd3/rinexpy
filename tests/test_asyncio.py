"""Exercise file ownership and failure cleanup in asynchronous workloads."""

from __future__ import annotations

import asyncio
import threading

import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import asyncio as reader

from .conftest import fixture


def test_async_netcdf_materializes_multiple_groups_before_returning(tmp_path):
    pytest.importorskip("netCDF4")
    path = tmp_path / "archive.nc"
    for source in ("demo.10o", "demo.10n"):
        rp.load(fixture(source), out=path)
    results = asyncio.run(rp.aload_many([path] * 8))
    path.unlink()
    for products in results:
        xr.testing.assert_equal(products["obs"], rp.load(fixture("demo.10o")))
        xr.testing.assert_equal(products["nav"], rp.load(fixture("demo.10n")))


def test_async_netcdf_uses_one_thread_even_on_failure(monkeypatch, tmp_path):
    thread_ids = []
    closed = []

    class Product:
        def __init__(self, name, *, damaged=False):
            self.name = name
            self.damaged = damaged

        def load(self):
            thread_ids.append(threading.get_ident())
            if self.damaged:
                raise OSError("damaged")

        def close(self):
            thread_ids.append(threading.get_ident())
            closed.append(self.name)

    def fake_load(fn, **options):
        thread_ids.append(threading.get_ident())
        if fn == "bad.NC":
            return {"obs": Product("obs", damaged=True), "nav": Product("nav")}
        return Product(fn)

    monkeypatch.setattr(reader, "load", fake_load)
    results = asyncio.run(rp.aload_many(["good.nc", "bad.NC", "last.nc"]))
    assert isinstance(results[1], OSError)
    asyncio.run(rp.aload("demo.10o", out=tmp_path / "out.nc"))
    assert len(set(thread_ids)) == 1 and thread_ids[0] != threading.get_ident()
    assert sorted(closed) == sorted(["good.nc", "obs", "nav", "last.nc", "demo.10o"])


def test_stream_consumes_paths_on_demand_and_bounds_active_work(monkeypatch):
    active = peak = consumed = 0

    def files():
        nonlocal consumed
        for i in range(18):
            consumed += 1
            yield str(i)

    async def probe(path, *, use):
        nonlocal active, peak
        assert use == "G"
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        if path == "4":
            raise ValueError("damaged")
        return path

    async def run():
        data = []
        async for path, result in rp.aiter_load(files(), max_concurrency=3, use="G"):
            assert consumed <= len(data) + 3
            assert path == str(len(data))
            assert isinstance(result, ValueError) if path == "4" else result == path
            data.append(result)
        assert len(data) == 18

    monkeypatch.setattr(reader, "aload", probe)
    asyncio.run(run())
    assert peak == 3 and active == 0


def test_stream_unordered_and_early_close_cancels_pending(monkeypatch):
    retained = []

    async def probe(path):
        if path == "quick":
            return 1
        try:
            await asyncio.Event().wait()
        finally:
            retained.append(path)

    async def run():
        stream = rp.aiter_load(["slow", "quick", "never"], max_concurrency=2, ordered=False)
        assert await anext(stream) == ("quick", 1)
        await stream.aclose()

    monkeypatch.setattr(reader, "aload", probe)
    asyncio.run(run())
    assert retained == ["slow"]


def test_stream_closes_started_tasks_if_input_generator_raises():
    def files():
        yield "a"
        yield "b"
        raise OSError("cannot list more files")

    async def run():
        with pytest.raises(OSError, match="cannot list"):
            await rp.aload_many(files(), max_concurrency=2)
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(run())


@pytest.mark.parametrize("limit", [False, True, -1, 0, 0.5])
def test_concurrency_limit_checked_before_reading(limit):
    with pytest.raises(ValueError, match="positive integer"):
        asyncio.run(rp.aload_many([], max_concurrency=limit))


def test_stream_empty_and_real_measurement_selection():
    async def run():
        assert await rp.aload_many([]) == []
        paths = [fixture("demo.10o"), fixture("minimal3.10o")]
        results = await rp.aload_many(paths, max_concurrency=1, meas="L1", use="G")
        for path, result in zip(paths, results, strict=True):
            xr.testing.assert_identical(result, rp.load(path, meas="L1", use="G"))

    asyncio.run(run())
