"""MET detection and common reading paths for text, pipes and NetCDF."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture
from .test_crinex_stream import OneWaySource
from .test_met import _extra, _fields, _header, _sequence


def _station():
    xyz = [4100000.5, 1240000.0, 4478000.2, 124.7]
    extra = _extra("".join(f"{v:14.4f}" for v in xyz) + " PR", "SENSOR POS XYZ/H")
    text = _header(2.11, extra=extra)
    return text + " 18  7 19  0  0  0" + _fields(989.4, 23.4, 56) + "\n"


@pytest.mark.parametrize("text", [_station(), _sequence()])
def test_station_pipe_and_precise_times(text):
    station = rp.load_met(io.StringIO(text))
    for reader in [rp.load, rp.rinexinfo, rp.rinexheader, rp.gettime]:
        stream = OneWaySource(text)
        result = reader(stream)
        assert not stream.closed
        if reader is rp.load:
            xr.testing.assert_identical(result, station)
        elif reader is rp.gettime:
            assert result.dtype == "datetime64[us]"
            np.testing.assert_array_equal(result, station.time)
        else:
            assert result["rinextype"] == "met" and result["filetype"] == "M"
            assert result["systems"] == ""
            assert result["version"] == station.attrs["version"]
    times = rp.gettime(OneWaySource(text), precise=True)
    xr.testing.assert_identical(times, station.time)


def test_gzip_met_header_and_selection(tmp_path):
    source = tmp_path / "station.18m.gz"
    source.write_bytes(gzip.compress(_station().encode()))
    header = rp.rinexheader(source)
    assert header["sensors"]["PR"]["sensor_height_m"] == 124.7
    assert header["obs_codes"] == ["PR", "TD", "HR"]
    data = rp.load(source, meas="PR", tlim=("2018-07-19", "2018-07-19"))
    assert list(data.data_vars) == ["PR"]
    assert data.PR.item() == 989.4 and data.PR.attrs["sensor_height_m"] == 124.7


@pytest.mark.needs_netcdf
@pytest.mark.parametrize("meas", [None, "PR", "XX"])
def test_met_groups_restore_codes_sensor_attributes_and_mixed_archives(tmp_path, meas):
    pytest.importorskip("netCDF4")
    path = tmp_path / "station.nc"
    source = rp.load(io.StringIO(_station()), out=path, meas=meas)
    info = rp.rinexinfo(path)
    assert info["rinextype"] == ["met"]
    assert info["obs_codes"] == list(source.data_vars)
    with rp.load(path) as loaded:
        xr.testing.assert_identical(loaded, source)
    with pytest.raises(ValueError, match="already present"):
        rp.load(io.StringIO(_station()), out=path)
    nav = rp.load(fixture("demo.10n"), out=path)
    groups = rp.load(path)
    try:
        assert set(groups) == {"met", "nav"}
        xr.testing.assert_identical(groups["met"], source)
        xr.testing.assert_equal(groups["nav"], nav)
    finally:
        for dataset in groups.values():
            dataset.close()


@pytest.mark.needs_netcdf
def test_met_netcdf_subset_matches_text_and_remains_readable(tmp_path):
    pytest.importorskip("netCDF4")
    full = tmp_path / "full.nc"
    selected = tmp_path / "filtered.nc"
    source = _sequence()
    rp.load(io.StringIO(source), out=full)
    options = {
        "tlim": ("2024-02-29T12:00:00.000000000001", "2024-02-29T12:00:30"),
        "interval": 10,
        "meas": ["RI", "H"],
    }
    expected = rp.load_met(io.StringIO(source), **options)
    with rp.load(full, out=selected, **options) as data:
        xr.testing.assert_identical(data, expected)
    with rp.load(selected) as data:
        xr.testing.assert_identical(data, expected)
    root = tmp_path / "root.nc"
    expected.to_netcdf(root)
    with rp.load(root) as data:
        xr.testing.assert_identical(data, expected)
