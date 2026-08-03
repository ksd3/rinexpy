"""IONEX 1.0 auxiliary maps, thin-shell heights and altitude-resolved products."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.ionex import interp_tec

from .test_ionex_grid import _epoch, _fields, _header, _map, _read, _record, _row

LON = (0, 10, 5)
SHELL = (
    _record("MAP DIMENSION", "     2")
    + _record("BASE RADIUS", "  6371.0")
    + _record("HGT1 / HGT2 / DHGT", _fields(450, 450, 0))
)
LAYERS = _record("MAP DIMENSION", "     3") + _record("HGT1 / HGT2 / DHGT", _fields(200, 400, 100))


def test_read_auxiliary_maps_on_demand_align_by_epoch_and_add_height_offsets():
    start = _header(lat=(0, 0, 0), lon=LON, extra=SHELL)
    tec = "".join(_map(i, _row(0, [100, 110, 120], lon=LON)) for i in (1, 2, 3))
    rms1 = _map(1, _row(0, [30, 9999, 32], lon=LON), kind="RMS")
    rms3 = _map(3, _row(0, [10, 11, 12], lon=LON), kind="RMS").replace(_epoch(2), "")
    h2 = _map(2, _row(0, [-150, 300, 9999], lon=LON), kind="HEIGHT").replace(_epoch(1), "")
    text = start + tec + rms1 + rms3 + h2
    default = _read(text)
    assert set(default.data_vars) == {"tec"}
    assert default.attrs["height_km"] == 450
    assert default.attrs["BASE RADIUS"] == 6371
    only_rms = _read(text, include_rms=True)
    both = _read(text, include_rms=True, include_height=True)
    assert set(only_rms.data_vars) == {"tec", "rms"}
    xr.testing.assert_identical(only_rms.rms, both.rms)
    xr.testing.assert_identical(default.tec, both.tec)
    assert both.rms.attrs["units"] == "TECU"
    assert both.height_map.attrs["units"] == "km"
    np.testing.assert_allclose(both.rms.values[0, 0], [3, np.nan, 3.2])
    np.testing.assert_allclose(both.rms.values[2, 0], [1, 1.1, 1.2])
    assert np.isnan(both.rms.values[1]).all()
    np.testing.assert_allclose(both.height_map.values[1, 0], [435, 480, np.nan])
    assert np.isnan(both.height_map.values[[0, 2]]).all()


def test_first_occurrence_may_be_an_associated_map_before_tec():
    text = _header(lat=(0, 0, 0), lon=LON, extra=SHELL)
    for i in (1, 2):
        text += _map(i, _row(0, [3, 4, 5], lon=LON), kind="RMS")
        text += _map(i, _row(0, [230, 250, 280], lon=LON)).replace(_epoch(i - 1), "")
    result = _read(text)
    np.testing.assert_equal(
        result.time.values, np.array(["2018-05-13T00", "2018-05-13T01"], "M8[ns]")
    )
    np.testing.assert_allclose(result.tec.values[:, 0, 2], [28, 28])


def test_three_dimensional_maps_keep_each_layer_and_missing_rows_separate():
    start = _header(lat=(5, 0, -5), lon=LON, extra=LAYERS)
    tec = ""
    rms = ""
    # Reversed layer order, different latitude order, one absent row.
    for height in (400, 300, 200):
        for lat in (0, 5):
            if height == 300 and lat == 5:
                continue
            data = [height + lat + offset for offset in (0, 10, 20)]
            tec += _row(lat, data, lon=LON, height=height)
            rms += _row(lat, [2, 3, 4], lon=LON, height=height)
    ds = _read(start + _map(1, tec) + _map(1, rms, kind="RMS"), include_rms=True)
    assert ds.tec.dims == ds.rms.dims == ("time", "height", "lat", "lon")
    np.testing.assert_equal(ds.height.values, [200, 300, 400])
    assert ds.height.attrs["units"] == "km"
    assert ds.attrs["height_step_km"] == 100
    assert np.isnan(ds.tec.sel(height=300, lat=5)).all()
    assert np.isnan(ds.rms.sel(height=300, lat=5)).all()
    np.testing.assert_allclose(ds.tec.values[0, :, 1, 2], [22, 32, 42])
    np.testing.assert_allclose(ds.rms.values[0, :, 1, 2], 0.4)
    total = ds.tec.sum("height", skipna=False)
    np.testing.assert_allclose(total.values[0, 1], [90, 93, 96])
    assert np.isnan(total.values[0, 0]).all()
    assert interp_tec(ds.sel(height=200), 5, 0, ds.time.values[0]) == 20.5
    with pytest.raises(ValueError, match="height"):
        interp_tec(ds, 5, 0, ds.time.values[0])


def test_reject_inconsistent_layer_and_associated_map_metadata():
    three = _header(lat=(0, 0, 0), lon=LON, extra=LAYERS)
    with pytest.raises(ValueError, match="outside"):
        _read(three + _map(1, _row(0, [100], lon=LON, height=350)))
    with pytest.raises(ValueError, match="height"):
        _read(_header(extra=_record("MAP DIMENSION", "     3")))
    with pytest.raises(ValueError, match="HGT1"):
        _read(_header(extra=_record("HGT1 / HGT2 / DHGT", _fields(300, 400, 50))))
    simple = _header() + _map(1, _row(0, [100]))
    with pytest.raises(ValueError, match="corresponding"):
        _read(simple + _map(2, _row(0, [100]), kind="RMS"), include_rms=True)
    with pytest.raises(ValueError, match="conflicting"):
        _read(simple + _map(1, _row(0, [100]), kind="RMS", hour=3), include_rms=True)
    with pytest.raises(ValueError, match="HGT1"):
        _read(simple + _map(1, _row(0, [1]), kind="HEIGHT"), include_height=True)
