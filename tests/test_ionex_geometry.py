"""Spherical shell geometry and slant total electron content."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.ionex import pierce_point, pierce_point_ecef, slant_tec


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
