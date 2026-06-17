"""NetCDF group lookup, root products and resource lifetimes."""

from __future__ import annotations

import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture

pytestmark = pytest.mark.needs_netcdf
pytest.importorskip("netCDF4")


@pytest.mark.parametrize(
    ("name", "kind"), [("demo.10o", "obs"), ("demo.10n", "nav"), ("igs19362.sp3c", "sp3")]
)
def test_netcdf_labelled_root(tmp_path, name, kind):
    path = tmp_path / "archive.nc"
    if kind == "sp3":
        source = rp.load(fixture(name), out=path)
    else:
        source = rp.load(fixture(name))
        source.to_netcdf(path)
    assert rp.rinexinfo(path)["rinextype"] == [kind]
    with rp.load(path) as restored:
        xr.testing.assert_equal(restored, source)
    if kind != "sp3":
        reader = rp.rinexnav if kind == "nav" else rp.rinexobs
        with reader(path) as restored:
            xr.testing.assert_equal(source, restored)


def test_multiple_products_including_groups_and_root(tmp_path):
    path = tmp_path / "archive.nc"
    orbit = rp.load(fixture("example1.sp3a"), out=path)
    nav = rp.load(fixture("demo.10n"), out=path)
    obs = rp.load(fixture("demo.10o"), out=path)
    products = rp.load(path)
    try:
        assert set(rp.rinexinfo(path)["rinextype"]) == {"obs", "nav", "sp3"}
        xr.testing.assert_equal(products["sp3"], orbit)
        xr.testing.assert_equal(products["obs"], obs)
        xr.testing.assert_equal(products["nav"], nav)
    finally:
        for dataset in products.values():
            dataset.close()


def test_grouped_sp3_and_closed_metadata(tmp_path, monkeypatch):
    source = rp.load(fixture("example1.sp3a"))
    path = tmp_path / "orbit.nc"
    source.to_netcdf(path, group="SP3")
    original = xr.open_dataset
    calls = []

    def track(*args, **kwargs):
        calls.append(kwargs.get("group"))
        return original(*args, **kwargs)

    monkeypatch.setattr(xr, "open_dataset", track)
    assert rp.rinexinfo(path)["rinextype"] == ["sp3"]
    assert not calls
    with rp.load(path) as opened:
        assert calls == ["SP3"]
        xr.testing.assert_equal(opened, source)
    with pytest.raises(LookupError):
        rp.rinexobs(path)


def test_unrelated_netcdf_does_not_masquerade_as_rinex(tmp_path):
    file = tmp_path / "unrelated.nc"
    xr.Dataset({"data": ("x", [1, 2])}).to_netcdf(file)
    assert rp.rinexinfo(file)["rinextype"] == []
    with pytest.raises(ValueError, match="no recognised"):
        rp.load(file)
