"""Interpolation at exact nodes, antimeridian cells and real map times."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

from rinexpy.ionex import interp_tec

from .test_ionex_grid import _header, _map, _read, _record, _row

T0 = np.datetime64("2018-05-13T00:00:00", "ns")
T1 = T0 + np.timedelta64(1, "h")


def _grid(values, *, lat=(0, 5), lon=(-105, -100), time=(T0, T1)):
    return xr.Dataset(
        {"tec": (("time", "lat", "lon"), np.asarray(values, dtype=float))},
        coords={"time": list(time), "lat": list(lat), "lon": list(lon)},
    )


def test_exact_cell_with_missing_neighbors_in_three_dimensions():
    values = np.full((2, 2, 2), np.nan)
    values[1, 1, 1] = 18.5
    ds = _grid(values)
    assert interp_tec(ds, 5, -100, T1) == 18.5
    assert np.isnan(interp_tec(ds, 4.99, -100, T1))
    assert np.isnan(interp_tec(ds, 5, -100.01, T1))
    assert np.isnan(interp_tec(ds, 5, -100, T1 - np.timedelta64(1, "ns")))
    values[1, 1, 0] = 10.5
    assert interp_tec(ds, 5, -102.5, T1) == 14.5
    assert np.isnan(interp_tec(ds, 0, -105, T1))


def test_known_codg_values_next_to_missing_longitude_and_initial_hour():
    values = np.array([[[np.nan, 31.3]], [[27.6, 29.1]]])
    ds = _grid(values, lat=(0,))
    assert interp_tec(ds, 0, -100, T0) == 31.3
    assert interp_tec(ds, 0, -105, T1) == 27.6
    assert interp_tec(ds, 0, -100, T0 + np.timedelta64(30, "m")) == pytest.approx(30.2)
    assert np.isnan(interp_tec(ds, 0, -105, T0 + np.timedelta64(30, "m")))


@pytest.mark.parametrize("reverse", [False, True])
def test_full_bilinear_linear_interpolation_reordered_axes_and_aware_utc(reverse):
    # Linear in every dimension separately, including all cross-terms.
    def model(hours, lat, lon):
        return (2 + hours) * (3 - lat / 10) * (1 + (lon + 100) / 20)

    values = model(*np.ix_([0, 1], [0, 5], [-105, -100]))
    ds = _grid(values)
    if reverse:
        ds = ds.isel(time=[1, 0], lat=[1, 0], lon=[1, 0]).transpose("lon", "time", "lat")
    target = datetime(2018, 5, 13, 5, 45, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert interp_tec(ds, 3, -104, target) == pytest.approx(model(0.25, 3, -104))
    assert interp_tec(ds, 3, -104, datetime(2018, 5, 13, 0, 15)) == pytest.approx(
        model(0.25, 3, -104)
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("origin", [-180, 0])
def test_regular_global_grid_wraps_missing_terminal_meridian(origin, reverse):
    lon = origin + np.arange(4) * 90
    ds = _grid([[[10, 20, 30, 40]]], lon=lon, lat=(0,), time=(T0,))
    if reverse:
        ds = ds.isel(lon=slice(None, None, -1))
    for turns in (-2, -1, 0, 1, 2):
        assert interp_tec(ds, 0, origin + 360 * turns, T0) == 10
        assert interp_tec(ds, 0, origin - 45 + 360 * turns, T0) == 25
    ds.tec.loc[{"lon": origin}] = np.nan
    assert np.isnan(interp_tec(ds, 0, origin - 45, T0))
    assert interp_tec(ds, 0, origin - 90, T0) == 40


def test_explicit_endpoints_and_regional_grid_extent():
    globe = _grid([[[5, 10, 15]]], lat=(0,), lon=(-180, 0, 180), time=(T0,))
    assert interp_tec(globe, 0, -180, T0) == 5
    assert interp_tec(globe, 0, 180, T0) == 15
    assert interp_tec(globe, 0, 270, T0) == 7.5
    region = globe.assign_coords(lon=[170, 180, 190])
    assert interp_tec(region, 0, -175, T0) == 12.5
    assert np.isnan(interp_tec(region, 0, 150, T0))
    assert np.isnan(interp_tec(region, 1, -175, T0))


def test_gap_policy_uses_nominal_cadence_and_keeps_exact_endpoints():
    maps = _map(1, _row(0, [100]), hour=0) + _map(3, _row(0, [140]), hour=2)
    regular = _read(_header(extra=_record("INTERVAL", "  3600")) + maps)
    variable = _read(_header(extra=_record("INTERVAL", "     0")) + maps)
    assert interp_tec(regular, 0, -180, T0) == 10
    assert np.isnan(interp_tec(regular, 0, -180, T1))
    assert interp_tec(regular, 0, -180, T1 + np.timedelta64(1, "h")) == 14
    assert interp_tec(regular, 0, -180, T1, max_gap_s=7200) == 12
    assert interp_tec(regular, 0, -180, T1, max_gap_s=np.inf) == 12
    assert interp_tec(variable, 0, -180, T1) == 12
    for limit in [-1, 0, np.nan, False]:
        with pytest.raises(ValueError, match="max_gap_s"):
            interp_tec(regular, 0, -180, T1, max_gap_s=limit)


def test_empty_singleton_nonfinite_queries_and_invalid_axes():
    assert np.isnan(interp_tec(_read(_header()), 0, -180, T0))
    ds = _grid([[[12]]], lat=(5,), lon=(7,), time=(T0,))
    assert interp_tec(ds, 5, 7, T0) == 12
    assert np.isnan(interp_tec(ds, 5, 7, np.datetime64("NaT")))
    assert np.isnan(interp_tec(ds, 5, 7, T1))
    assert np.isnan(interp_tec(ds, np.nan, 7, T0))
    assert np.isnan(interp_tec(ds, 5, np.inf, T0))
    repeated = _grid(np.ones((2, 2, 2)), lon=(1, 1))
    with pytest.raises(ValueError, match="monotonic"):
        interp_tec(repeated, 0, 1, T0)
