"""Native block interpolation and NumPy fallback must agree at partial cells."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.ionex import interp_tec

from .test_ionex_interp import T0, T1, _grid

needs_native = pytest.mark.skipif(
    not _native.have_interpolate_ionex(), reason="wheel lacks IONEX interpolation"
)
needs_sites = pytest.mark.skipif(
    _native.interpolate_ionex_sites is None, reason="wheel lacks site-series interpolation"
)


@needs_native
@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize(
    "longitude",
    [np.arange(-180, 180, 5), np.arange(0, 361, 5), [-112, -105, -98, -95, -94], [72]],
)
def test_random_exact_wrapped_and_out_of_range_queries(monkeypatch, rotate, longitude):
    rng = np.random.default_rng(775)
    times = T0 + np.array([5, 4, 2, 1, 0], dtype="timedelta64[h]")
    lat = np.array([80.0, 57.0, 56.0, -1.0, -85.0])
    lon = np.flip(np.asarray(longitude, dtype=float))
    values = rng.uniform(0, 120, (times.size, lat.size, lon.size))
    values[rng.random(values.shape) < 0.07] = np.nan
    ds = _grid(values, time=times, lat=lat, lon=lon)
    ds.attrs["interval"] = 3600
    n = 18_137
    t = T0 + rng.integers(-(10**10), 18_010 * 10**9, n).astype("timedelta64[ns]")
    y = rng.uniform(-95, 95, n)
    x = rng.uniform(lon.min(), lon.max(), n)
    x[::7] += 720
    x[1::7] -= 360
    x[2::7] = rng.uniform(-500, 500, x[2::7].size)
    t[::11] = rng.choice(times, t[::11].size)
    y[::11] = rng.choice(lat, y[::11].size)
    x[::11] = rng.choice(lon, x[::11].size)
    t[1] = np.datetime64("NaT", "ns")
    y[2:5] = [-np.inf, np.nan, np.inf]
    x[5:8] = [-np.inf, np.nan, np.inf]
    y[8:12] = [np.nextafter(lat[0], 0), np.nextafter(lat[-1], 0), lat[0], lat[-1]]
    t[12:15] = T1 + np.arange(-1, 2).astype("timedelta64[ns]")
    for array in (values, t, y, x):
        array.flags.writeable = False

    # Reverse just the query times so the iterator cannot make all
    # vectors run in memory order. The last block is deliberately short.
    with monkeypatch.context() as patch:
        patch.setattr(_native, "have_interpolate_ionex", lambda: False)
        expected = interp_tec(ds, y, x, t[::-1], rotate=rotate)
    actual = interp_tec(ds, y, x, t[::-1], rotate=rotate)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-13)


@needs_native
def test_broadcast_and_noncontiguous_grid_with_single_epoch(monkeypatch):
    values = np.arange(3200.0).reshape(1, 40, 80)[:, ::2, ::-2]
    lat, lon = np.arange(20), np.arange(0, 360, 9)
    ds = _grid(values, lat=lat, lon=lon, time=(T0,)).transpose("lon", "lat", "time")
    y = lat[None, :, None]
    x = lon[None, None, :]
    t = T0 + np.arange(-20, 21).astype("timedelta64[ns]")[:, None, None]
    calls = []
    kernel = _native.interpolate_ionex

    def count(*args):
        calls.append(len(args[4]))
        return kernel(*args)

    monkeypatch.setattr(_native, "interpolate_ionex", count)
    actual = interp_tec(ds, y, x, t)
    np.testing.assert_equal(actual[20:21], values)
    assert np.isnan(actual[:20]).all() and np.isnan(actual[21:]).all()
    assert len(calls) > 1 and sum(calls) == actual.size


def test_unaligned_inputs_and_non_double_grids_use_numpy(monkeypatch):
    def fail(*args):
        pytest.fail("incompatible view passed to native interpolation")

    monkeypatch.setattr(_native, "have_interpolate_ionex", lambda: True)
    monkeypatch.setattr(_native, "interpolate_ionex", fail)
    ds = _grid(np.arange(8).reshape(2, 2, 2))
    x = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    x[:] = [-105.0, -102.5, -100.0]
    expected = [0, 0.5, 1]
    np.testing.assert_array_equal(interp_tec(ds, 0, x, T0), expected)
    np.testing.assert_array_equal(interp_tec(ds.astype("f4"), 0, x.copy(), T0), expected)


def test_missing_extension_keeps_numpy_path(monkeypatch):
    monkeypatch.setattr(_native, "_interpolate_ionex", None)
    assert not _native.have_interpolate_ionex()
    ds = _grid(np.arange(8).reshape(2, 2, 2))
    np.testing.assert_array_equal(interp_tec(ds, 0, [-105, -100], [T0, T1]), [0, 5])


@needs_sites
def test_repeated_sites_native_and_older_wheels_agree(monkeypatch):
    times = T0 + np.array([0, 1, 3], dtype="timedelta64[h]")
    grid = np.arange(12.0).reshape(3, 2, 2)
    grid[1, 1, 1] = np.nan
    ds = _grid(grid, time=times).isel(time=slice(None, None, -1))
    ds.attrs["interval"] = 3600
    t = T0 + np.arange(12_000).astype("timedelta64[s]")[None, :]
    t[0, 1] = np.datetime64("NaT", "ns")
    y = np.array([0.0, 5.0, 1.0, np.nan])[:, None]
    x = np.array([-105.0, -100.0, -103.0, -102.0])[:, None]
    called = []
    kernel = _native.interpolate_ionex_sites

    def trace(epochs, table, stamps, limit):
        called.append((table.shape, stamps.shape))
        return kernel(epochs, table, stamps, limit)

    monkeypatch.setattr(_native, "interpolate_ionex_sites", trace)
    actual = interp_tec(ds, y, x, t)
    assert called == [((3, 4), (12_000,))]
    assert actual[1, 0] == 3 and actual[1, 10_800] == 11
    assert np.isnan(actual[:, 1]).all()
    assert np.isnan(actual[:, 3601:10_800]).all()
    monkeypatch.setattr(_native, "interpolate_ionex_sites", None)
    expected = interp_tec(ds, y, x, t)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-13)


@needs_sites
def test_site_kernel_strides_and_invalid_inputs():
    kernel = _native.interpolate_ionex_sites
    times = np.array([-2, 0, 2], dtype=np.int64)
    table = np.array([[1, 2], [3, np.nan], [5, 6]], dtype=float)
    stamps = np.arange(-2, 4, dtype=np.int64)[::-1]
    for a in (table, times, stamps):
        a.flags.writeable = False
    result = kernel(times, table, stamps, 2.0)
    np.testing.assert_equal(result[:, 0], [np.nan, 5, 4, 3, 2, 1])
    np.testing.assert_equal(result[:, 1], [np.nan, 6, np.nan, np.nan, np.nan, 2])
    assert kernel(times, table, stamps[:0], 1.0).shape == (0, 2)
    assert np.isnan(kernel(times, table, stamps, 1.0)[[0, 2, 4]]).all()
    unaligned = np.ndarray((3, 2), dtype=float, buffer=bytearray(49), offset=1)
    for args in (
        (times[::-1], table, stamps, 2),
        (times, table[:-1], stamps, 2),
        (times[:0], table[:0], stamps, 2),
        (times, table[:, :0], stamps, 2),
        (times, unaligned, stamps, 2),
        (times, table, stamps, 0),
        (times, table, stamps, np.nan),
    ):
        with pytest.raises(ValueError):
            kernel(*args)
    with pytest.raises(TypeError):
        kernel(times, table.astype(np.float32), stamps, 2.0)


@needs_native
def test_low_level_kernel_checks_shapes_axes_limits_and_dtypes():
    times = np.array([T0, T1]).view(np.int64)
    lat = np.array([-2, 0, 2], dtype=float)
    lon = np.array([0, 120, 240], dtype=float)
    grid = np.arange(18.0).reshape(2, 3, 3)
    query = np.zeros(2)
    args = [times, lat, lon, grid, times, query, query, np.inf, True, False]
    np.testing.assert_equal(_native.interpolate_ionex(*args), [3, 12])
    for index, bad in [
        (0, times[::-1]),
        (0, np.array([np.iinfo(np.int64).min, 0])),
        (1, np.ones(3)),
        (1, np.array([np.nan, 0.0, 2.0])),
        (2, lon[:2]),
        (2, np.array([0.0, 180.0, 360.0])),
        (3, grid[1:]),
        (4, times[:1]),
        (5, query[:0]),
        (6, query[:1]),
        (7, -1),
        (7, np.nan),
    ]:
        malformed = args.copy()
        malformed[index] = bad
        with pytest.raises(ValueError):
            _native.interpolate_ionex(*malformed)
    for array in (np.zeros(2, dtype=np.int32), np.zeros((2, 1))):
        with pytest.raises(TypeError):
            _native.interpolate_ionex(*args[:5], array, *args[6:])
