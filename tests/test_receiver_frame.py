"""Check shared local angles against analytic east, north and up axes."""

import math

import numpy as np
import pytest

from rinexpy.geodesy import azimuth_elevation, lla_to_ecef
from rinexpy.ppp import _rx_antenna_axes, ppp_solve

from .test_ppp_driver import _synth_session


@pytest.mark.parametrize("lat, lon", [(0, 0), (-29, 137), (90, 180), (-90, -180), (67, -173)])
def test_local_frame_for_satellites_and_receiver_dipoles(lat, lon):
    station = np.array(lla_to_ecef(lat, lon, 131.2))
    phi, lam = math.radians(lat), math.radians(lon)
    up = np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])
    east = np.array([-math.sin(lam), math.cos(lam), 0])
    north = np.cross(up, east)
    azimuth = np.array([[1.0, 45, 359], [180, 270, 90]])
    elevation = np.array([[-30.0, 0, 80], [23, 56, 89]])
    az, el = np.deg2rad(azimuth[..., None]), np.deg2rad(elevation[..., None])
    horizon = np.sin(az) * east + np.cos(az) * north
    satellites = station + 23e6 * (np.sin(el) * up + np.cos(el) * horizon)
    a, e = azimuth_elevation(station, satellites[:, ::-1])
    np.testing.assert_allclose(a, azimuth[:, ::-1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(e, elevation[:, ::-1], rtol=0, atol=1e-10)
    x, y = _rx_antenna_axes(station)
    np.testing.assert_allclose(x, north, rtol=0, atol=1e-14)
    np.testing.assert_allclose(y, -east, rtol=0, atol=1e-14)


def test_missing_or_misaligned_positions():
    station = np.array([6378137.0, 0, 0])
    targets = np.array([[6378137.0, 2e7, 0], [np.nan, 0, 0]])
    az, el = azimuth_elevation(station, targets)
    np.testing.assert_allclose(az, [90, np.nan])
    np.testing.assert_allclose(el, [0, np.nan])
    with pytest.raises(ValueError, match="ECEF"):
        azimuth_elevation(station[:2], targets)
    with pytest.raises(ValueError, match="ECEF"):
        azimuth_elevation(station, targets[:, :1])


def test_ppp_reuses_one_geodetic_station_per_epoch(monkeypatch):
    import rinexpy.geodesy as geo
    import rinexpy.ppp as driver

    obs, orbit, clock, _ = _synth_session(n_epochs=30)
    original = geo.ecef_to_lla
    calls = []

    def record(*xyz):
        calls.append(xyz)
        return original(*xyz)

    monkeypatch.setattr(geo, "ecef_to_lla", record)
    monkeypatch.setattr(driver, "ecef_to_lla", record)
    result = ppp_solve(obs, orbit, clock, apply_wind_up=True)
    # Initial height validation, one frame per update and final report.
    assert len(calls) == result["n_epochs"] + 2
