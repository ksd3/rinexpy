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


@pytest.mark.parametrize("reader", [rp.load, rp.rinexobs])
def test_observation_subset_and_copy(tmp_path, reader):
    source, target = tmp_path / "source.nc", tmp_path / "copy.nc"
    obs = rp.load(fixture("obs3.01gage.10o"), out=source, useindicators=True)
    with reader(source, target, use="G", meas="L1", interval=60) as subset:
        assert set(subset) == {"L1C", "L1Clli", "L1Cssi"}
        assert subset.sizes == {"time": 1, "sv": 10}
        xr.testing.assert_equal(subset.L1C, obs.L1C.sel(sv=subset.sv).isel(time=[0]))
        with rp.load(target) as copy:
            xr.testing.assert_equal(subset, copy)
    with rp.load(source) as full:
        xr.testing.assert_equal(obs, full)


@pytest.mark.parametrize("reader", [rp.load, rp.rinexnav])
def test_navigation_records_select_on_record_dimension(tmp_path, reader):
    source = tmp_path / "source.nc"
    nav = rp.load(fixture("demo_nav3.17n"), out=source, records=True)
    times = nav.time.values
    with reader(source, tlim=(times[0], times[0])) as subset:
        xr.testing.assert_equal(subset, nav.isel(record=times == times[0]))


def test_subnanosecond_bounds_on_archive(tmp_path):
    import numpy as np

    source = tmp_path / "archive.nc"
    times = np.array(["2026-01-01", "2026-01-01"], dtype="datetime64[ns]")
    ds = xr.Dataset(
        {"C1C": (("time", "sv"), [[1.0], [2.0]])},
        coords={"time": times, "time_residual_ps": ("time", [123, 124]), "sv": ["G01"]},
        attrs={"rinextype": "obs"},
    )
    ds.to_netcdf(source)
    label = "2026-01-01T00:00:00.000000000124"
    with rp.load(source, tlim=(label, label)) as selected:
        assert selected.C1C.item() == 2
        assert selected.time_residual_ps.item() == 124


def test_grouped_copy_to_directory_filters_observations_only(tmp_path):
    source = tmp_path / "archive.nc"
    directory = tmp_path / "out"
    directory.mkdir()
    nav = rp.load(fixture("demo.10n"), out=source)
    rp.load(fixture("demo.10o"), out=source)
    products = rp.load(source, directory, meas="P1", interval=60)
    for dataset in products.values():
        dataset.close()
    target = directory / source.name
    with rp.rinexobs(target) as subset, rp.rinexnav(target) as restored_nav:
        assert set(subset) == {"P1"}
        assert subset.time.size == 1
        xr.testing.assert_equal(nav, restored_nav)


def test_copy_all_groups_or_none(tmp_path):
    source, target = tmp_path / "source.nc", tmp_path / "copy.nc"
    rp.load(fixture("demo.10o"), out=source)
    rp.load(fixture("demo.10n"), out=source)
    rp.load(fixture("demo.10n"), out=target)
    original = target.read_bytes()
    with pytest.raises(ValueError, match="already present"):
        rp.load(source, target)
    assert target.read_bytes() == original


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_output_cannot_alias_input_even_on_overwrite(tmp_path, alias):
    path = tmp_path / "original.nc"
    rp.load(fixture("demo.10o"), out=path)
    original = path.read_bytes()
    out = tmp_path / "output.nc"
    if alias == "symlink":
        out.symlink_to(path)
    elif alias == "hardlink":
        out.hardlink_to(path)
    else:
        out = path
    with pytest.raises(ValueError, match="replace the input"):
        rp.load(path, out, interval=60, overwrite=True)
    assert path.read_bytes() == original


def test_sp3_selection_survives_round_trip(tmp_path):
    source = fixture("example1.sp3a")
    path = tmp_path / "orbit.nc"
    orbit = rp.load(source)
    stamp = orbit.time.values[1]
    selected = rp.load(source, path, tlim=(stamp, stamp), use="G")
    xr.testing.assert_equal(selected, orbit.isel(time=[1]))
    with rp.load(path) as reopened:
        xr.testing.assert_equal(reopened, selected)
