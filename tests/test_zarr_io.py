"""Verify archives with and without Dask, including legacy xarray."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture

zarr = pytest.importorskip("zarr")


def test_default_writes_consolidated_v2_and_preserves_epoch_precision(tmp_path):
    src = rp.load(fixture("demo.10o"), useindicators=True)
    precise = src.time.values.copy()
    precise[1] = precise[0] + np.timedelta64(1, "ns")
    src = src.assign_coords(time=precise, time_residual_ps=("time", [9, 701]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        path = rp.to_zarr(src, str(tmp_path / "week.zarr"))
        assert (path / ".zgroup").is_file()
        assert (path / ".zmetadata").is_file()
        with xr.open_zarr(path, consolidated=True, chunks=None) as actual:
            xr.testing.assert_identical(actual, src)
    with pytest.raises((ValueError, FileExistsError, zarr.errors.ContainsGroupError)):
        rp.to_zarr(src, path, mode="w-")
    with pytest.raises(ValueError, match="zarr_format"):
        rp.to_zarr(src, path, zarr_format=4)
    with xr.open_zarr(path, consolidated=True, chunks=None) as saved:
        xr.testing.assert_identical(saved, src)


@pytest.mark.skipif(int(zarr.__version__.split(".")[0]) < 3, reason="requires Zarr 3")
def test_explicit_v3_without_consolidation(tmp_path):
    ds = xr.Dataset(
        {"bias": ("time", [3e-9, 4e-9])},
        coords={"time": np.array(["2010-01-01", "2010-01-02"], dtype="datetime64[ns]")},
    )
    path = rp.to_zarr(ds, tmp_path / "clocks.zarr", zarr_format=3)
    assert (path / "zarr.json").is_file()
    with xr.open_zarr(path, consolidated=False, chunks=None) as actual:
        xr.testing.assert_identical(actual, ds)


def test_direct_chunk_layout_needs_no_dask_or_mutation(tmp_path):
    ds = rp.load(fixture("demo.10o"))
    before = {key: var.encoding.copy() for key, var in ds.variables.items()}
    path = rp.to_zarr(ds, tmp_path / "small", chunks={"time": 1, "sv": 4})
    group = zarr.open_group(str(path), mode="r")
    assert group["C1"].chunks == (1, 4)
    assert group["time"].chunks == (1,)
    with xr.open_zarr(path, chunks=None) as saved:
        xr.testing.assert_identical(saved, ds)
    assert before == {key: var.encoding for key, var in ds.variables.items()}
    for chunks in ({"other": 1}, {"time": 0}, {"time": True}):
        with pytest.raises(ValueError, match="chunk"):
            rp.to_zarr(ds, path, chunks=chunks)
    with xr.open_zarr(path, chunks=None) as saved:
        xr.testing.assert_identical(saved, ds)


@pytest.mark.parametrize("requested, expected", [(None, (2, 4)), ({"time": 3, "sv": 2}, (3, 2))])
def test_write_uneven_lazy_days_and_stale_chunk_encoding(tmp_path, requested, expected):
    pytest.importorskip("dask.array")
    times = np.datetime64("2024-01-01", "ns") + np.arange(6) * np.timedelta64(30, "s")
    original = xr.Dataset(
        {"C1C": (("time", "sv"), np.arange(24, dtype=float).reshape(6, 4))},
        coords={"time": times, "sv": ["G01", "G02", "G03", "G04"]},
    )
    lazy = original.chunk({"time": (2, 1, 2, 1)})
    lazy.C1C.encoding["chunks"] = (5, 4)
    path = rp.to_zarr(lazy, tmp_path / "mixed", chunks=requested)
    group = zarr.open_group(str(path), mode="r")
    assert group["C1C"].chunks == expected
    with xr.open_zarr(path, chunks=None) as actual:
        xr.testing.assert_identical(actual, original)
    assert lazy.C1C.encoding["chunks"] == (5, 4)
    assert lazy.C1C.chunks[0] == (2, 1, 2, 1)


def test_memory_url_never_becomes_a_local_directory(tmp_path, monkeypatch):
    from uuid import uuid4

    pytest.importorskip("fsspec")
    monkeypatch.chdir(tmp_path)
    url = f"memory://rinexpy-{uuid4().hex}/day.zarr"
    ds = rp.load(fixture("demo.10o"))
    assert rp.to_zarr(ds, url, storage_options={}) == url
    with xr.open_zarr(url, consolidated=True, chunks=None) as restored:
        xr.testing.assert_identical(ds, restored)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="URL"):
        rp.to_zarr(ds, tmp_path / "day.zarr", storage_options={"some_option": True})
