"""Light-time and receive-frame corrections of precise satellite orbits."""

from datetime import datetime

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.positioning import apply_light_time_and_earth_rotation as flight

from .conftest import fixture

_C = 299_792_458.0
_EPOCH = np.datetime64("2025-06-11T17:00:00", "ns")
_RX = np.array([2_919_786.448, -5_383_745.178, 1_774_604.734])


def _orbits():
    seconds = np.arange(-2, 3) * 60
    xyz = np.zeros((seconds.size, 2, 3))
    xyz[:, 0, 0] = 26_000_000
    xyz[:, 1, 2] = 25_000_000 + 3132 * seconds
    return xr.Dataset(
        {"position": (("time", "sv", "ECEF"), xyz, {"units": "m"})},
        coords={
            "sv": ["G05", "G07"],
            "time": _EPOCH + seconds * np.timedelta64(1, "s"),
            "ECEF": ["x", "y", "z"],
        },
    )


@pytest.mark.parametrize("units", [None, "km", "m"])
def test_flight_uses_declared_units_and_axis_order(units):
    ds = _orbits().isel(ECEF=[2, 0, 1]).transpose("ECEF", "sv", "time")
    if units is None:
        ds.position.values[:] /= 1_000
        del ds.position.attrs["units"]
    elif units == "km":
        ds.position.values[:] /= 1_000
        ds.position.attrs["units"] = "km"
    radius = 26_000_000
    angle = 7.2921151467e-5 * radius / _C
    expected = radius * np.array([np.cos(angle), -np.sin(angle), 0.0])
    corrected = flight(ds, datetime(2025, 6, 11, 17), np.zeros(3), "G05")
    np.testing.assert_allclose(corrected, expected, rtol=0, atol=1e-7)


def test_flight_uses_moving_satellite_at_transmission():
    # Along the spin axis the delay has a closed form and no rotation.
    r0, speed, z = 25_000_000, 3132, 6_360_000
    query = _EPOCH + np.timedelta64(17_000_789_123, "ns")
    receive_z = r0 + 17.000789123 * speed
    transmit_z = receive_z - speed * (receive_z - z) / (_C + speed)
    actual = flight(_orbits(), query, (0, 0, z), "G07")
    # Nearest nanosecond in interpolation is worth up to 1.57 micrometres.
    np.testing.assert_allclose(actual, [0, 0, transmit_z], atol=1.6e-6, rtol=0)


def test_tagged_metre_orbit_matches_real_sp3():
    sp3 = rp.load_sp3(fixture("igs19362.sp3c"))
    t = sp3.time.values[31]
    expected = flight(sp3, t, _RX, "G01")
    metres = sp3.copy(deep=True)
    metres.position.values[:] *= 1000
    metres.position.attrs["units"] = "m"
    np.testing.assert_allclose(flight(metres, t, _RX, "G01"), expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_missing_neighbour_invalidates_emission_only(bad):
    ds = _orbits()
    ds.position.values[1, 0, :] = bad
    before = ds.copy(deep=True)
    assert np.isnan(flight(ds, _EPOCH, _RX, "G05")).all()
    assert np.isfinite(flight(ds, _EPOCH, _RX, "G07")).all()
    xr.testing.assert_identical(ds, before)


def test_flight_respects_coverage_at_transmission():
    ds = _orbits()
    t0 = ds.time.values[0]
    assert np.isfinite(flight(ds, t0, _RX, "G05")).all()
    assert np.isnan(flight(ds, t0, _RX, "G05", extrapolate=False)).all()
    assert np.isnan(flight(ds, _EPOCH, _RX, "G05", max_gap=59)).all()
    assert np.isfinite(flight(ds, _EPOCH, _RX, "G05", max_gap=60)).all()
    assert np.isnan(flight(ds, np.datetime64("NaT", "ns"), _RX, "G05")).all()


def test_flight_rejects_invalid_input():
    ds = _orbits()
    with pytest.raises(ValueError, match="max_iter"):
        flight(ds, _EPOCH, _RX, "G05", max_iter=-1)
    with pytest.raises(ValueError, match="rx_ecef"):
        flight(ds, _EPOCH, _RX[:2], "G05")
    with pytest.raises(KeyError):
        flight(ds, _EPOCH, _RX, "G00")
    ds.position.attrs["units"] = "ft"
    with pytest.raises(ValueError, match="units"):
        flight(ds, _EPOCH, _RX, "G05")


@pytest.mark.parametrize("numpy_only", [False, True])
def test_track_preserves_missing_values_order_and_repeated_queries(monkeypatch, numpy_only):
    from rinexpy import _native

    if numpy_only:
        monkeypatch.setattr(_native, "have_interpolate_sp3", lambda: False)
    ds = _orbits()
    labels = np.array(["G07", "G05", "G07"])
    t = _EPOCH + np.array([1, 0, 61, -7, 2, 1]) * np.timedelta64(1, "s")
    t[3] = np.datetime64("NaT", "ns")
    receivers = np.tile(_RX, (t.size, 1)) + np.arange(t.size)[:, None] * [8.0, -20.0, 5.0]
    receivers[2] = np.nan
    receivers[4] = np.inf
    expected = np.array([
        [flight(ds, q, rx, name) for name in labels]
        for q, rx in zip(t, receivers, strict=True)
    ])
    actual = flight(ds, t, receivers, labels)
    assert actual.shape == (t.size, labels.size, 3)
    np.testing.assert_array_equal(actual, expected)
    assert np.isnan(actual[2:5]).all()
    assert np.isfinite(actual[[0, 1, 5]]).all()
    assert flight(ds, t, _RX, "G07").shape == (t.size, 3)
    assert flight(ds, t[0], _RX, labels).shape == (labels.size, 3)
    assert flight(ds, t[:1], _RX, ["G07"]).shape == (1, 1, 3)
    assert flight(ds, t[:0], _RX, ds.sv).shape == (0, 2, 3)
    assert flight(ds, t, _RX, labels[:0]).shape == (t.size, 0, 3)


def test_moving_receiver_flight_propagates_across_blocks():
    # Polar motion of the receiver and the satellite has a closed-form delay.
    seconds = np.linspace(-55, 55, 33_001)
    times = _EPOCH + np.rint(seconds * 1e9).astype("timedelta64[ns]")
    rx = np.zeros((seconds.size, 3))
    rx[:, 2] = 6_360_000 + 150 * seconds
    receive_z = 25_000_000 + 3132 * seconds
    transmit_z = receive_z - 3132 * (receive_z - rx[:, 2]) / (_C + 3132)
    actual = flight(_orbits(), times, rx, "G07")
    np.testing.assert_allclose(actual[:, 2], transmit_z, atol=3.2e-6, rtol=0)
    np.testing.assert_array_equal(actual[:, :2], 0.0)


def test_flight_avoids_extreme_delay_wrap():
    ds = _orbits()
    rx = np.array([_RX, [1e100, 0.0, 0.0], [1e300, 0.0, 0.0]])
    actual = flight(ds, [_EPOCH] * 3, rx, "G05")
    assert np.isfinite(actual[0]).all()
    assert np.isnan(actual[1:]).all()


def test_flight_array_argument_validation():
    ds = _orbits()
    with pytest.raises(ValueError, match="rx_ecef"):
        flight(ds, [_EPOCH, _EPOCH], np.zeros((1, 3)), "G05")
    with pytest.raises(ValueError, match="one-dimensional"):
        flight(ds, [[_EPOCH]], _RX, "G05")
    with pytest.raises(ValueError, match="one-dimensional"):
        flight(ds, _EPOCH, _RX, [["G05"]])
    with pytest.raises(KeyError, match="G19"):
        flight(ds, _EPOCH, _RX, ["G05", "G19"])
    with pytest.raises(ValueError, match="unique"):
        flight(ds.isel(sv=[0, 0]), _EPOCH, _RX, "G05")
