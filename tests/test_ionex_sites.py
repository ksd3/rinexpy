"""Separate time and site axes should give the same VTEC as paired tracks."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy import _native, ionex

from .test_ionex_interp import T0, T1, _grid


@pytest.mark.parametrize("axes", ["first", "last", "middle", "multiple"])
@pytest.mark.parametrize("numpy_only", [False, True])
def test_fixed_sites_match_explicit_pairs_and_preserve_axis_order(monkeypatch, axes, numpy_only):
    if numpy_only:
        monkeypatch.setattr(_native, "have_interpolate_ionex", lambda: False)
    # Multiple tiles in both dimensions, each with a short final tile.
    monkeypatch.setattr(ionex, "_SITE_CELLS", 257)
    rng = np.random.default_rng(99)
    times = T0 + np.array([0, 1, 3, 4, 5], dtype="timedelta64[h]")
    values = rng.uniform(1, 100, size=(5, 4, 4))
    values[1, 2, 3] = values[3, 0, 1] = np.nan
    ds = _grid(values, lat=[70, 15, -10, -45], lon=[0, 90, 180, 270], time=times)
    ds = ds.transpose("lon", "time", "lat").isel(time=slice(None, None, -1))
    ds.attrs["interval"] = 3600
    y = np.array([70, 20, 15, 0, -10, -44, -45, 90, np.nan])
    x = np.array([0, 90, 100, 180, 225, 270, -90, -45, 360, 810, np.inf])
    t = T0 + rng.integers(-1, 18_001, 299).astype("timedelta64[s]")
    t[:5] = times
    t[5] = np.datetime64("NaT", "ns")
    t[6:8] = T1 + np.array([-1, 1], dtype="timedelta64[ns]")
    t = t[::-1]
    if axes == "first":
        sites = (y[:, None], x, t[:, None, None])
    elif axes == "last":
        sites = (y[:, None, None], x[:, None], t)
    elif axes == "middle":
        sites = (y[:, None, None], x, t[None, :, None])
    else:
        sites = (y[:, None, None], x, t.reshape(13, 1, 23, 1))
    for array in sites:
        array.flags.writeable = False
    expected = ionex.interp_tec(ds, *np.broadcast_arrays(*sites))
    assert np.isfinite(expected).any() and np.isnan(expected).any()
    called = []
    interpolate = ionex._interp_sites

    def trace(*args):
        called.append(True)
        return interpolate(*args)

    monkeypatch.setattr(ionex, "_interp_sites", trace)
    actual = ionex.interp_tec(ds, *sites)
    assert called == [True]
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-13)


def test_daily_series_matches_known_linear_time_model():
    hours = np.arange(25)
    values = (hours[:, None, None] * 3 + [[1, 2], [3, 4]]).astype(np.float32)
    ds = _grid(values, time=T0 + hours.astype("timedelta64[h]")).astype("f4")
    seconds = np.arange(86_401)
    series = ionex.interp_tec(ds, 2.5, -102.5, T0 + seconds.astype("timedelta64[s]"))
    np.testing.assert_allclose(series, 2.5 + seconds / 1200, rtol=2e-15)


def test_shared_sites_keep_explicit_endpoints_exact_nodes_and_gaps():
    ds = _grid(
        [[[5, np.nan, 15]], [[7, 9, np.nan]]],
        lat=(0,),
        lon=(-180, 0, 180),
    )
    dates = np.array([T0, T1, T0 + np.timedelta64(30, "m")])
    t = np.repeat(dates, 3000).reshape(3, 3000, 1)
    result = ionex.interp_tec(ds, 0, [-180, 0, 180], t, max_gap_s=900)
    expected = np.array([[5, np.nan, 15], [7, 9, np.nan], [np.nan, np.nan, np.nan]])
    np.testing.assert_equal(result, np.broadcast_to(expected[:, None, :], (3, 3000, 3)))


def test_rotated_or_shared_axes_still_use_direct_interpolation(monkeypatch):
    def fail(*args):
        pytest.fail("time-dependent locations cannot reuse fixed map samples")

    monkeypatch.setattr(ionex, "_interp_sites", fail)
    ds = _grid(np.arange(8).reshape(2, 2, 2))
    y = np.linspace(0, 5, 300)
    x = np.linspace(-105, -100, 70)
    t = T0 + np.arange(300).astype("timedelta64[s]")[:, None]
    tracks = ionex.interp_tec(ds, y[:, None], x, t)
    rotated = ionex.interp_tec(ds, 1, x, t, rotate=True)
    assert tracks.shape == rotated.shape == (300, 70)
    assert np.isfinite(tracks).all()
    assert np.isnan(rotated[-1]).all()
