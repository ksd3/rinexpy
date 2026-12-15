"""Interpolation at exact nodes, antimeridian cells and real map times."""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

from rinexpy import _native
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


def test_pandas_timestamps_keep_ns_utc_and_missing_queries():
    import pandas as pd

    times = [T0, T0 + np.timedelta64(2, "ns")]
    ds = _grid([[[1]], [[5]]], lat=(0,), lon=(0,), time=times)
    mid = pd.Timestamp(T0 + np.timedelta64(1, "ns"))
    aware = mid.tz_localize("UTC").tz_convert(timezone(timedelta(hours=-5)))
    assert interp_tec(ds, 0, 0, mid) == 3
    assert interp_tec(ds, 0, 0, aware) == 3
    assert np.isnan(interp_tec(ds, 0, 0, pd.NaT))
    np.testing.assert_equal(interp_tec(ds, 0, 0, [mid, aware, pd.NaT]), [3, 3, np.nan])
    ds.tec.values[1] = np.nan
    assert np.isnan(interp_tec(ds, 0, 0, aware))


def test_mixed_datetime_units_do_not_wrap_to_another_century():
    far = np.datetime64("2500-01-01", "s")
    wrapped = np.datetime64("1915-06-14T00:25:26.290448384", "ns")
    ds = _grid([[[2]], [[6]]], lat=(0,), lon=(0,), time=(wrapped, T0))
    assert np.isnan(interp_tec(ds, 0, 0, far))
    np.testing.assert_equal(interp_tec(ds, 0, 0, [wrapped, far, T0]), [2, np.nan, 6])
    np.testing.assert_equal(interp_tec(ds, 0, 0, [[far, T0]]), [[np.nan, 6]])
    seconds = np.array([far, T0], dtype="datetime64[s]")
    np.testing.assert_equal(interp_tec(ds, 0, 0, seconds), [np.nan, 6])
    try:
        # This intentional out-of-range fixture must stay in seconds.
        # Older xarray warns before it rejects its own conversion to ns.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Converting non-nanosecond precision datetime values to nanosecond precision",
                category=UserWarning,
            )
            future = ds.assign_coords(time=np.array([far, far + np.timedelta64(1, "h")]))
    except (ValueError, OverflowError):
        # Older xarray enforces the nanosecond time range on construction.
        return
    with pytest.raises(ValueError, match="datetime64"):
        interp_tec(future, 0, 0, wrapped)


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("numpy_only", [False, True])
def test_valid_far_apart_times_cannot_overflow_differences(monkeypatch, rotate, numpy_only):
    if numpy_only:
        monkeypatch.setattr(_native, "have_interpolate_ionex", lambda: False)
    start, target, end = np.array(["1700-01-01", "2000-01-01", "2200-01-01"], dtype="M8[D]")
    expected = (target - start) / (end - start)
    ds = _grid(
        [[[0, 0]], [[1, 1]]],
        lat=(0,),
        lon=(0, 180),
        time=np.array([start, end], dtype="M8[ns]"),
    )
    assert interp_tec(ds, 0, 0, target, rotate=rotate) == pytest.approx(expected)
    assert np.isnan(interp_tec(ds, 0, 0, target, max_gap_s=3600, rotate=rotate))
    stamps = np.array([start, target, end])
    actual = interp_tec(ds, 0, 0, stamps, rotate=rotate)
    np.testing.assert_allclose(actual, [0, expected, 1])
    actual = interp_tec(ds, 0, 0, stamps, max_gap_s=3600, rotate=rotate)
    np.testing.assert_equal(actual, [0, np.nan, 1])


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
    assert np.isnan(interp_tec(ds, 5, 7, np.datetime64("NaT", "ns")))
    assert np.isnan(interp_tec(ds, 5, 7, T1))
    assert np.isnan(interp_tec(ds, np.nan, 7, T0))
    assert np.isnan(interp_tec(ds, 5, np.inf, T0))
    repeated = _grid(np.ones((2, 2, 2)), lon=(1, 1))
    with pytest.raises(ValueError, match="monotonic"):
        interp_tec(repeated, 0, 1, T0)


def test_broadcast_exact_nodes_reproduce_missing_cells_on_all_axes():
    rng = np.random.default_rng(429)
    values = rng.uniform(0, 100, (5, 37, 72))
    values[rng.random(values.shape) < 0.15] = np.nan
    ds = _grid(
        values,
        lat=np.linspace(90, -90, 37),
        lon=np.arange(0, 360, 5),
        time=T0 + np.arange(5).astype("timedelta64[h]"),
    )
    result = interp_tec(
        ds,
        ds.lat.values[None, :, None],
        ds.lon.values[None, None, :],
        ds.time.values[:, None, None],
    )
    np.testing.assert_equal(result, values)


def test_batch_multidimensional_chunks_match_independent_trilinear_model():
    def model(hours, lat, lon):
        return (2 + hours) * (3 - lat / 10) * (1 + (lon + 100) / 20)

    values = model(*np.ix_([0, 1], [0, 5], [-105, -100]))
    ds = _grid(values).transpose("lon", "lat", "time")
    rng = np.random.default_rng(2018)
    y = rng.uniform(0, 5, (537, 1))
    x = rng.uniform(-105, -100, (1, 129))
    t = rng.integers(0, 3600, (537, 129))[:, ::-1]  # Reverse strides and cross block boundaries.
    epochs = T0 + t.astype("timedelta64[s]")
    expected = model(t / 3600, y, x)
    before = epochs.copy()
    np.testing.assert_allclose(interp_tec(ds, y, x, epochs), expected, rtol=2e-15, atol=1e-14)
    np.testing.assert_equal(epochs, before)
    np.testing.assert_allclose(interp_tec(ds, y, x, epochs.astype("M8[s]")), expected)


def test_mixed_validity_timezone_and_fractional_seconds_in_broadcast_queries():
    times = [T0, T0 + np.timedelta64(4, "ns")]
    ds = _grid([[[1, 5]], [[5, 9]]], lat=(0,), lon=(0, 180), time=times)
    x = [0, 90, 180, 270, np.nan, 720, 0, np.inf]
    t = T0 + np.array([0, 1, 2, 3, 4, 4, 5, 1], dtype="timedelta64[ns]")
    np.testing.assert_allclose(interp_tec(ds, 0, x, t), [1, 4, 7, 6, np.nan, 5, np.nan, np.nan])
    dates = [
        datetime(2018, 5, 13, 2, tzinfo=timezone(timedelta(hours=2))),
        datetime(2018, 5, 13),
        np.datetime64("NaT", "ns"),
    ]
    np.testing.assert_allclose(interp_tec(ds, 0, [0, 90, 180], dates), [1, 3, np.nan])
    assert isinstance(interp_tec(ds, np.array(0.0), 0, T0), float)
    assert interp_tec(ds, np.empty((0, 2)), 0, T0).shape == (0, 2)
    saved = ds.time.values.copy()
    mismatch = ds.assign_coords(time=[T0, T1])
    mismatch.attrs["interval"] = 60
    t = T0 + np.array([0, 30, 60], dtype="timedelta64[m]")
    np.testing.assert_allclose(interp_tec(mismatch, 0, 0, t), [1, np.nan, 5])
    np.testing.assert_equal(ds.time.values, saved)


def test_batch_partial_grid_and_invalid_shapes():
    ds = _grid(np.arange(8).reshape(2, 2, 2))
    ys = np.array([1, 2, -10, np.nan, 3, 1])
    xs = np.array([-103, -100, -100, 300, 500, 257])
    result = interp_tec(ds, ys, xs, T0)
    expected = [interp_tec(ds, y, x, T0) for y, x in zip(ys, xs, strict=True)]
    np.testing.assert_allclose(result, expected)
    assert np.isnan(interp_tec(_read(_header()), ys, xs, T0)).all()
    with pytest.raises(ValueError):
        interp_tec(ds, [1, 2], [3, 4, 5], T0)


def test_rotated_global_interpolation_tracks_a_moving_field_across_the_dateline():
    # A field that moves west by 15 degrees per hour. After one hour
    # each original extremum is exactly one grid cell farther west.
    lon = np.arange(-180, 180, 15)
    pattern = 15 + 8 * np.cos(np.deg2rad(lon))
    times = [T0, T0 + np.timedelta64(2, "h")]
    values = np.stack([pattern, np.roll(pattern, -2)])[:, None, :]
    ds = _grid(values, lon=lon, lat=(0,), time=times)
    expected = np.roll(pattern, -1)
    rotated = interp_tec(ds, 0, lon, T1, rotate=True)
    np.testing.assert_allclose(rotated, expected, rtol=0, atol=1e-13)
    assert interp_tec(ds, 0, 165, T1, rotate=True) == pytest.approx(7.0)
    assert interp_tec(ds, 0, 165, T1) > 7.1
    targets = np.array([*times, np.datetime64("NaT", "ns")])[:, None]
    exact = interp_tec(ds, 0, lon, targets, rotate=True)
    np.testing.assert_equal(exact[:2], values[:, 0, :])
    assert np.isnan(exact[-1]).all()


def test_rotation_uses_each_maps_own_time_shift_and_requires_both_cells():
    # 15 minutes after the first map, 45 minutes before the second.
    # Required longitudes are +3.75 and -11.25 degrees respectively.
    ds = _grid(
        [[[np.nan, np.nan, 16]], [[20, np.nan, np.nan]]],
        lat=(0,),
        lon=(-11.25, 0, 3.75),
    )
    target = T0 + np.timedelta64(15, "m")
    assert np.isnan(interp_tec(ds, 0, 0, target))
    assert interp_tec(ds, 0, 0, target, rotate=True) == 17
    values = interp_tec(ds, 0, [0, 0.01, -0.01], target, rotate=True)
    np.testing.assert_equal(values, [17, np.nan, np.nan])
    assert np.isnan(interp_tec(ds, 0, 0, target, rotate=True, max_gap_s=300))
    ds.tec.values[1, 0, 0] = np.nan
    assert np.isnan(interp_tec(ds, 0, 0, target, rotate=True))
    with pytest.raises(ValueError, match="rotate"):
        interp_tec(ds, 0, 0, target, rotate="false")
