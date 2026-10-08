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
