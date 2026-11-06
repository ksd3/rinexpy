"""Klobuchar L1 delays checked against an independent implementation."""

import math
from datetime import datetime

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.geodesy import klobuchar
from rinexpy.positioning import apply_klobuchar_correction

# IGS mixed navigation, day 200 of 2018. Expected delays in metres from
# RTKLIB explorer c89aadd88, ionmodel(), week 2010. The last column uses
# a deliberately short period to exercise the 72000 s clamp.
_ALPHA = (4.6566e-9, 1.4901e-8, -5.9605e-8, -1.1921e-7)
_BETA = (7.9872e4, 8.1920e4, -6.5536e4, -4.5875e5)
_SHORT = ((1e-8, -3e-8, 2e-8, 6e-8), (51000, -19000, -25000, 80000))
_REFERENCE = [
    (45, 0, 0, 1, 50400, 4.958429013574211, 9.592579669066149),
    (-44, 123, 89, 55, 0, 1.7701295606895873, 1.7701295606895873),
    (82, -145, 0, 90, 86399.5, 1.49960984170928, 3.1692813475262644),
    (-89, 165, 0, 89, 5000, 1.5000403255844987, 7.305400523788685),
    (3, 173, 233, 5, 3600, 6.909704600705644, 13.03541405464092),
    (-5, 179, 222, 4, 12000.252, 6.603096633741545, 17.289078685687453),
    (20, -84, 112, 26, 78800, 5.119286717977163, 5.153877620601647),
    (11, 0, 199, 33, 61912.5, 4.296742348659525, 4.811790869198818),
]


@pytest.mark.parametrize(("lat", "lon", "az", "el", "sow", "expected", "short"), _REFERENCE)
def test_scalar_against_rtklib(lat, lon, az, el, sow, expected, short):
    delay = klobuchar(_ALPHA, _BETA, (lat, lon, 0), az, el, sow)
    assert isinstance(delay, float)
    assert delay == pytest.approx(expected, abs=2e-13)
    assert klobuchar(*_SHORT, (lat, lon, 0), az, el, sow) == pytest.approx(short, abs=2e-13)
    # No discontinuity crossing the dateline or wrapping GPS time.
    assert klobuchar(_ALPHA, _BETA, (lat, lon - 360, 50), az, el, sow + 604800) == pytest.approx(
        expected, abs=2e-13
    )


def test_floor_and_horizon():
    for alpha in [(0.0,) * 4, (-1.0, 0, 0, 0)]:
        delay = klobuchar(alpha, (0.0,) * 4, (20, 0, np.nan), 123, 0, 50400)
        assert delay == pytest.approx(5e-9 * 299792458.0 * (1 + 16 * 0.53**3), abs=1e-14)


@pytest.mark.parametrize(
    ("index", "value"),
    [(0, 91), (0, np.nan), (1, np.inf), (2, np.nan), (3, -19.8), (3, 90.1), (4, np.nan)],
)
def test_missing_or_unphysical_geometry(index, value):
    args = [41.0, 0.0, 15.0, 45.0, 38000]
    args[index] = value
    with np.errstate(all="raise"):
        assert math.isnan(klobuchar(_ALPHA, _BETA, (*args[:2], 100), *args[2:]))


@pytest.mark.parametrize("bad", [(), (1, 2, 3), (1, 2, 3, 4, 5), (np.nan, 0, 0, 0)])
def test_invalid_coefficients_do_not_masquerade_as_night(bad):
    for alpha, beta in ((bad, _BETA), (_ALPHA, bad)):
        with pytest.raises(ValueError, match="Klobuchar coefficients"):
            klobuchar(alpha, beta, (1, 0, 20), 2, 85, 0)


def test_track_and_tuple_against_rtklib():
    lat, lon, az, el, sow, expected, short = np.array(_REFERENCE).T
    receivers = np.column_stack((lat, lon, np.full(len(lat), 10.0)))
    for coords in (receivers, tuple(receivers.T)):
        np.testing.assert_allclose(
            klobuchar(_ALPHA, _BETA, coords, az, el, sow), expected, rtol=0, atol=2e-13
        )
        np.testing.assert_allclose(
            klobuchar(*_SHORT, coords, az, el, sow), short, rtol=0, atol=2e-13
        )


def test_broadcast_invalid_links_stay_missing():
    az = np.array([0.0, 235, 13, np.nan, 90, 130])
    el = np.array([10.0, 88, -19.8, 60, np.inf, -10])
    times = np.array([np.nan, 50400.0, 86400.0])
    lat = np.array([10.0, np.nan, -41.0, 181.0])
    with np.errstate(all="raise"):
        actual = klobuchar(_ALPHA, _BETA, (lat[:, None, None], 5, 10), az, el, times[:, None])
    assert actual.shape == (4, 3, 6)
    for i, j, k in np.ndindex(actual.shape):
        expected = klobuchar(_ALPHA, _BETA, (lat[i], 5, 10), az[k], el[k], times[j])
        np.testing.assert_allclose(actual[i, j, k], expected, rtol=0, atol=1e-13)


def test_block_boundaries_across_strides_and_moving_receivers():
    rng = np.random.default_rng(421)
    epochs, satellites = 2051, 17
    receivers = np.column_stack(
        (rng.uniform(-90, 90, epochs), rng.uniform(-180, 180, epochs), np.zeros(epochs))
    )
    times = np.arange(epochs) * 30
    az = rng.uniform(-90, 360, (satellites, epochs)).T
    el = rng.uniform(0, 90, (epochs, satellites))[:, ::-1]
    delays = klobuchar(_ALPHA, _BETA, receivers[:, None, :], az, el, times[:, None])
    assert delays.shape == (epochs, satellites)
    assert np.isfinite(delays).all()
    for index in [0, 1, 16383, 16384, 16385, 32767, 32768, 32769, delays.size - 1]:
        i, j = divmod(index, satellites)
        expected = klobuchar(_ALPHA, _BETA, receivers[i], az[i, j], el[i, j], times[i])
        assert delays[i, j] == pytest.approx(expected, abs=1e-13)


def test_empty_and_inconsistent_shapes():
    assert klobuchar(_ALPHA, _BETA, (0, 0, 0), np.empty((7, 0)), [], 0).shape == (7, 0)
    with pytest.raises(ValueError, match="receiver"):
        klobuchar(_ALPHA, _BETA, np.zeros((3, 7)), 3, 4, 0)
    with pytest.raises(ValueError, match="shape"):
        klobuchar(_ALPHA, _BETA, (0, 0, 0), np.ones(7), np.ones(8), 0)


@pytest.mark.parametrize("count", [0, 1, 12, 64, 65])
def test_one_station_satellites(count):
    az = np.arange(5, 360, 4, dtype=float)[:count]
    el = np.arange(90, 0, -1, dtype=float)[:count][::-1]
    el[3:6] = np.nan
    expected = [
        klobuchar(_ALPHA, _BETA, (50, 13, 0), a, e, 36000) for a, e in zip(az, el, strict=True)
    ]
    actual = klobuchar(_ALPHA, _BETA, (50, 13, 0), az, el, 36000)
    assert actual.shape == (count,)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)


@pytest.mark.parametrize("dtype", [int, np.float32, np.float64])
def test_range_correction_retains_fractional_metres_and_skips_below_horizon(dtype):
    rx = (6378137.0, 0.0, 0.0)
    # Up is X, east is Y and north is Z. The UTC instant corresponds
    # to GPS 14:00:00 with an 18 s GPS-UTC offset.
    sv = np.array([[27e6, 0, 0], [0, 26e6, 0], [rx[0], 0, 25e6], [np.nan] * 3])
    pr = np.array([24_000_000, 25_000_000, 26_000_000, 27_000_000], dtype=dtype)
    original = pr.copy()
    epoch = datetime(2018, 7, 19, 13, 59, 42)
    out = apply_klobuchar_correction(pr, sv, rx, _ALPHA, _BETA, epoch)
    assert out.dtype == np.float64
    assert np.array_equal(pr, original)
    assert out[1] == pr[1]
    assert np.isnan(out[-1])
    for i, elevation in [(0, 90), (2, 0)]:
        delay = klobuchar(_ALPHA, _BETA, (0, 0, 0), 0, elevation, 50400.0)
        assert out[i] == pytest.approx(float(pr[i]) - delay, abs=1e-8)


def test_invalid_range_shapes_and_empty_epoch():
    args = ((6378137.0, 0.0, 0.0), _ALPHA, _BETA, datetime(2018, 7, 19))
    for ranges in [np.ones((2, 1)), np.ones(3)]:
        with pytest.raises(ValueError, match="one satellite position"):
            apply_klobuchar_correction(ranges, np.ones((2, 3)), *args)
    assert apply_klobuchar_correction(np.array([]), np.empty((0, 3)), *args).size == 0


def test_epoch_backend_parity_and_noncontiguous_input(monkeypatch):
    rng = np.random.default_rng(209)
    cases = []
    for lat, lon, az, el, sow, _, _ in _REFERENCE:
        azimuth = np.r_[az, np.nan, np.inf, rng.uniform(-180, 360, 17)]
        elevation = np.r_[el, 5.0, 9.0, rng.uniform(-25, 92, 17)]
        for coeffs in [(_ALPHA, _BETA), _SHORT]:
            args = (*coeffs, (lat, lon, 0), azimuth[::-1], elevation[::-1], sow)
            cases.append((args, klobuchar(*args)))
    monkeypatch.setattr(_native, "klobuchar_epoch", None)
    for args, accelerated in cases:
        expected = klobuchar(*args)
        np.testing.assert_allclose(accelerated, expected, rtol=0, atol=3e-13)


def test_unaligned_angle_arrays():
    buf = bytearray(97)
    values = np.frombuffer(buf, offset=1, dtype=float)
    values[:] = np.arange(12) * 5
    out = klobuchar(_ALPHA, _BETA, (9, 80, 0), values, values, 12345)
    expected = klobuchar(_ALPHA, _BETA, (9, 80, 0), values.copy(), values.copy(), 12345)
    np.testing.assert_allclose(out, expected, rtol=0, atol=3e-13)


@pytest.mark.skipif(_native.klobuchar_epoch is None, reason="optional native kernel")
def test_native_klobuchar_rejects_inconsistent_inputs():
    fn = _native.klobuchar_epoch
    with pytest.raises(ValueError, match="length"):
        fn(_ALPHA, _BETA, 0, 0, np.zeros(5), np.ones(4), 0)
    with pytest.raises(ValueError, match="finite"):
        fn((1.0, 2.0, 3.0, np.nan), _BETA, 0, 0, np.zeros(5), np.ones(5), 0)
    assert np.isnan(fn(_ALPHA, _BETA, np.nan, 0, np.zeros(6), np.ones(6), 0)).all()
