"""Spherical shell geometry and slant total electron content."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from rinexpy.ionex import (
    interp_tec,
    ionospheric_delay,
    mslm_mapping,
    pierce_point,
    pierce_point_ecef,
    slant_tec,
)

from .test_ionex_grid import _fields, _header, _map, _read, _record, _row


def test_code_modified_mapping_at_geodetic_elevations():
    # Equation 13.8 evaluated independently using a high-precision sine series.
    elevation = np.array([[5, 10, 20, 30], [45, 60, 80, 90]])
    expected = [
        [2.547117192822005, 2.373784797679485, 1.970872756624634, 1.636004311447199],
        [1.306717413381837, 1.122317348490086, 1.012619613378766, 1.0],
    ]
    np.testing.assert_allclose(mslm_mapping(elevation), expected, atol=3e-15, rtol=0)
    for angle, factor in zip(elevation.flat, np.ravel(expected), strict=True):
        assert mslm_mapping(angle) == pytest.approx(factor, abs=3e-15)
    assert mslm_mapping(np.asarray(90)) == 1.0
    assert mslm_mapping(20) < slant_tec(1, 20, height_km=450)
    invalid = [-90, 0, 91, np.inf, -np.inf, np.nan]
    with np.errstate(invalid="raise"):
        assert np.isnan(mslm_mapping(invalid)).all()
        assert all(np.isnan(mslm_mapping(angle)) for angle in invalid)


def test_zenith_keeps_exact_coordinates_for_interpolation_at_grid_nodes():
    lat = np.array([30.0, 52.1, 0, -12.5, -87.5])
    lon = np.array([17.7, -17.3, 0.1, -0.7, 177.5])
    at_lat, at_lon = pierce_point(lat, lon, 130, 90)
    np.testing.assert_equal(at_lat, lat)
    np.testing.assert_equal(at_lon, lon)


def test_cardinal_rays_crossing_the_antimeridian_and_poles():
    # Radius ratio 1/sqrt(2) and elevation 45 degrees give a shell
    # incidence angle of 30 degrees and a central angle of 15 degrees.
    radius = 6370
    shell = radius * (np.sqrt(2) - 1)
    geometry = {"earth_radius_km": radius, "height_km": shell}
    lat, lon = pierce_point(0, 175, [0, 90, 180, 270], 45, **geometry)
    np.testing.assert_allclose(lat, [15, 0, -15, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(lon, [175, -170, 175, 160], rtol=0, atol=1e-12)
    np.testing.assert_allclose(pierce_point(85, 20, 0, 45, **geometry), (80, -160), atol=1e-12)
    np.testing.assert_allclose(pierce_point(-85, 20, 180, 45, **geometry), (-80, -160), atol=1e-12)
    assert slant_tec(12, 45, **geometry) == pytest.approx(24 / np.sqrt(3))


def test_shell_height_and_station_radius_affect_ipp_and_slant_consistently():
    angle = 20
    for station, shell in [(-2.5, 350), (0, 450), (10, 600)]:
        kwargs = {"height_km": shell, "station_height_km": station}
        # Independent intersection in a meridian plane. Receiver at
        # (6371 + h, 0) aims north with elevation E.
        a = (6371 + station) * np.sin(np.deg2rad(angle))
        c = (6371 + station) ** 2 - (6371 + shell) ** 2
        distance = -a + np.sqrt(a * a - c)
        radial = 6371 + station + distance * np.sin(np.deg2rad(angle))
        north = distance * np.cos(np.deg2rad(angle))
        central = np.arctan2(north, radial)
        expected = 19 / np.sin(central + np.deg2rad(angle))
        lat, lon = pierce_point(0, 10, 0, angle, **kwargs)
        assert isinstance(lat, float) and isinstance(lon, float)
        assert lat == pytest.approx(np.rad2deg(central), abs=1e-12)
        assert lon == pytest.approx(10)
        assert slant_tec(19, angle, **kwargs) == pytest.approx(expected, abs=1e-12)


def test_vectorized_geometry_invalid_paths_and_legacy_horizon_mapping():
    el = np.array([90, 30, 0, -8, 100, np.nan])
    lat, lon = pierce_point(np.array([[25], [-5]]), 160, 45, el)
    assert lat.shape == lon.shape == (2, 6)
    np.testing.assert_allclose(lat[:, 0], [25, -5])
    np.testing.assert_allclose(lon[:, 0], 160)
    assert np.isnan(lat[:, 2:]).all() and np.isnan(lon[:, 2:]).all()
    assert np.isnan(pierce_point(95, 0, 40, 30)).all()
    assert np.isnan(pierce_point(45, np.inf, 40, 30)).all()
    assert np.isnan(pierce_point(45, 20, np.nan, 30)).all()
    vtec = np.array([12, 21])[:, None]
    slant = slant_tec(vtec, el)
    np.testing.assert_allclose(slant[:, 0], vtec[:, 0])
    assert np.isinf(slant[:, 2:4]).all()
    assert np.isnan(slant[:, 4:]).all()
    for i in range(2):
        for j in range(len(el)):
            np.testing.assert_allclose(slant[i, j], slant_tec(vtec[i, 0], el[j]))


@pytest.mark.parametrize(
    "geometry",
    [
        {"height_km": 0},
        {"height_km": True},
        {"earth_radius_km": np.inf},
        {"station_height_km": np.nan},
        {"station_height_km": -6371},
        {"station_height_km": 450, "height_km": 450},
    ],
)
def test_reject_invalid_ionospheric_shell(geometry):
    with pytest.raises(ValueError):
        pierce_point(0, 0, 0, 45, **geometry)
    with pytest.raises(ValueError):
        slant_tec(10, 45, **geometry)


def test_direct_ecef_intersection_matches_independent_azimuth_elevation_rays():
    rng = np.random.default_rng(487)
    n = 1024
    phi = rng.uniform(-np.pi / 2, np.pi / 2, (8, 1))
    lam = rng.uniform(-np.pi, np.pi, (8, 1))
    el = rng.uniform(0.001, np.pi / 2, (8, n))
    az = rng.uniform(-np.pi, np.pi, (8, n))
    east = np.stack((-np.sin(lam), np.cos(lam), np.zeros_like(lam)), axis=-1)
    up = np.stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)), axis=-1)
    north = np.cross(up, east)
    direction = (
        np.sin(el)[..., None] * up
        + (np.cos(el) * np.cos(az))[..., None] * north
        + (np.cos(el) * np.sin(az))[..., None] * east
    )
    receiver = (6371e3 - 2300) * up
    satellite = receiver + 23e6 * direction
    expected = pierce_point(
        *map(np.rad2deg, (phi, lam, az, el)), station_height_km=-2.3, height_km=450
    )
    result = pierce_point_ecef(receiver, satellite, height_km=450)
    np.testing.assert_allclose(result, expected, rtol=0, atol=2e-10)
    assert result[0].shape == result[1].shape == (8, n)


def test_ecef_invalid_segments_do_not_create_ghost_pierce_points():
    receiver = [6371e3, 0, 0]
    satellites = [
        [26000e3, 0, 0],  # overhead
        [6721e3, 0, 0],  # right on the 350 km shell
        [6500e3, 0, 0],  # too low to intersect the shell
        [-26000e3, 0, 0],  # far side of Earth
        [6371e3, 26000e3, 0],  # tangent to the receiver's horizon
        [np.nan, np.nan, np.nan],
        receiver,
    ]
    lat, lon = pierce_point_ecef(receiver, satellites)
    np.testing.assert_equal(lat[:2], 0)
    np.testing.assert_equal(lon[:2], 0)
    assert np.isnan(lat[2:]).all() and np.isnan(lon[2:]).all()
    assert pierce_point_ecef(receiver, satellites[0]) == (0.0, 0.0)
    assert np.isnan(pierce_point_ecef([7100e3, 0, 0], satellites[0])).all()
    with pytest.raises(ValueError, match="dimension"):
        pierce_point_ecef([1, 2], satellites)


def test_orekit_zenith_gps_l1_delay_reference():
    # Independent published target in Orekit's GlobalIonosphereMapModelTest.testDelayAtIPP.
    # https://github.com/CS-SI/Orekit/blob/develop/src/test/java/org/orekit/models/earth/ionosphere/GlobalIonosphereMapModelTest.java
    # Only these two measured values from gpsg0150.19i contribute to the interpolation.
    lon = (-130, -130, 0)
    header = _header(
        lat=(30, 30, 0), lon=lon, extra=_record("HGT1 / HGT2 / DHGT", _fields(350, 350, 0))
    )
    maps = _map(4, _row(30, [106], lon=lon, height=350))
    maps += _map(5, _row(30, [92], lon=lon, height=350))
    ds = _read(header + maps.replace("  2018     5    13", "  2019     1    15"))
    lat, longitude = pierce_point(30, -130, 0, 90, height_km=ds.attrs["height_km"])
    vertical = interp_tec(ds, lat, longitude, datetime(2019, 1, 15, 3, 43, 12))
    assert vertical == pytest.approx(9.592, abs=1e-12)
    delay = ionospheric_delay(slant_tec(vertical, 90))
    assert isinstance(delay, float)
    assert delay == pytest.approx(1.557, abs=0.0005)


def test_first_order_delay_broadcasts_across_carrier_frequencies():
    counts = np.array([[1], [10], [np.nan]])
    frequencies = np.array([1_000_000_000, 2_000_000_000], dtype=np.int32)
    result = ionospheric_delay(counts, frequencies)
    np.testing.assert_allclose(result, [[0.403, 0.10075], [4.03, 1.0075], [np.nan, np.nan]])
    for bad in [0, -1, True, np.nan, np.inf, [1e9, 0]]:
        with pytest.raises(ValueError, match="frequency_hz"):
            ionospheric_delay(20, bad)
