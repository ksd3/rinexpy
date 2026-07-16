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


def test_cannot_hide_an_existing_labelled_root(tmp_path):
    path = tmp_path / "observations.nc"
    rp.load(fixture("demo.10o")).to_netcdf(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="already present"):
        rp.load(fixture("minimal2.10o"), out=path)
    assert original == path.read_bytes()


@pytest.mark.parametrize("mode", ["new", "append", "overwrite", "orbit"])
def test_failed_write_leaves_previous_archive_intact(tmp_path, mode, monkeypatch):
    path = tmp_path / "archive.nc"
    if mode != "new":
        rp.load(fixture("demo.10n"), out=path)
    original = path.read_bytes() if path.exists() else None
    source = fixture("example1.sp3a" if mode == "orbit" else "demo.10o")

    def fail(self, target, **kwargs):
        target.write_bytes(b"partial write")
        raise OSError("simulated full disk")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", fail)
    with pytest.raises(OSError, match="full disk"):
        rp.load(source, out=path, overwrite=mode in {"overwrite", "orbit"})
    if original is None:
        assert not list(tmp_path.iterdir())
    else:
        assert list(tmp_path.iterdir()) == [path]
        assert path.read_bytes() == original


def test_publishing_new_file_cannot_replace_another_writer(tmp_path, monkeypatch):
    path = tmp_path / "archive.nc"
    original = xr.Dataset.to_netcdf

    def competing_write(self, *args, **kwargs):
        original(self, *args, **kwargs)
        path.write_bytes(b"other results")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", competing_write)
    with pytest.raises(FileExistsError):
        rp.load(fixture("demo.10n"), out=path)
    assert path.read_bytes() == b"other results"
