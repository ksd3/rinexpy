"""Earth-fixed and ellipsoidal coordinates at and above the WGS-84 surface."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.geodesy import ecef_to_lla, lla_to_ecef

_A = 6378137.0
_B = 6356752.314245179


@pytest.mark.parametrize("latitude", [-89.9999999999, -46.5, 0.0, 35.0, 89.9999999999])
@pytest.mark.parametrize("height", [-11_000, 0, 400_000, 20_200_000, 35_786_000, 384_400_000])
def test_geodetic_roundtrip_from_trench_to_lunar_distance(latitude, height):
    xyz = lla_to_ecef(latitude, 179.0, height)
    assert all(isinstance(x, float) for x in xyz)
    lat, lon, alt = ecef_to_lla(*xyz)
    assert lat == pytest.approx(latitude, abs=1e-10)
    assert lon == pytest.approx(179.0, abs=1e-10)
    assert alt == pytest.approx(height, abs=1e-6)


def test_polar_axis_and_nearly_polar_xyz():
    for sign in (1, -1):
        for x in (0.0, 1e-15, 1.0):
            point = (x, 0, sign * (_B + 100.0))
            lat, lon, alt = ecef_to_lla(*point)
            assert lat == pytest.approx(sign * 90.0, abs=1e-5)
            assert lon == 0.0
            assert alt == pytest.approx(100.0, abs=1e-6)
            np.testing.assert_allclose(lla_to_ecef(lat, lon, alt), point, rtol=0, atol=1e-8)


def test_equator_dateline_and_geocentre_convention():
    assert ecef_to_lla(_A, 0, 0) == (0.0, 0.0, 0.0)
    assert ecef_to_lla(-_A, 0.0, 0) == (0.0, 180.0, 0.0)
    assert ecef_to_lla(-_A, -0.0, 0) == (0.0, -180.0, 0.0)
    assert ecef_to_lla(0, 0, 0) == (-90.0, 0.0, -_B)
    for point in ((1.0, 1.0, 1.0), (1_000.0, -500.0, -300.0)):
        lat, lon, h = ecef_to_lla(*point)
        assert -90.0 <= lat <= 90.0
        np.testing.assert_allclose(lla_to_ecef(lat, lon, h), point, rtol=0, atol=1e-8)


@pytest.mark.parametrize("coordinate", [np.nan, np.inf, -np.inf])
def test_incomplete_coordinate_triples_are_missing(coordinate):
    for axis in range(3):
        values = [0.0] * 3
        values[axis] = coordinate
        assert np.isnan(ecef_to_lla(*values)).all()
        assert np.isnan(lla_to_ecef(*values)).all()


def test_coordinate_grid_broadcasts_and_preserves_array_shapes():
    lat = np.array([-89.99, 0.0, 35.6, 88.0])[:, None]
    lon = np.array([-180.0, -1.0, 10.0, 180.0])[None, :]
    xyz = lla_to_ecef(lat, lon, 1500.0)
    assert all(component.shape == (4, 4) for component in xyz)
    for i, j in np.ndindex(4, 4):
        point = tuple(x[i, j] for x in xyz)
        expected = lla_to_ecef(lat[i, 0], lon[0, j], 1500.0)
        np.testing.assert_allclose(point, expected, rtol=0, atol=1e-8)
    recovered = ecef_to_lla(*xyz)
    for component, target in zip(recovered, (lat, lon, 1500.0)):
        np.testing.assert_allclose(component, np.broadcast_to(target, (4, 4)), atol=1e-8, rtol=0)


def test_mixed_track_handles_invalid_interior_and_polar_xyz_independently():
    points = np.array(
        [
            [0.0, 0.0, _B + 100.0],
            [1e-15, 0.0, -_B - 100.0],
            [np.nan, 1.0, 4.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-_A, -0.0, 0.0],
            [0.0, 0.0, np.inf],
            [2e7, -1e7, 3e7],
        ]
    )
    original = points.copy()
    with np.errstate(all="raise"):
        angles = ecef_to_lla(*points.T)
        rebuilt = np.column_stack(lla_to_ecef(*angles))
    np.testing.assert_array_equal(points, original)
    expected = [ecef_to_lla(*row) for row in points]
    np.testing.assert_allclose(np.column_stack(angles), expected, atol=1e-8, rtol=0)
    finite = np.isfinite(points).all(axis=1)
    np.testing.assert_allclose(rebuilt[finite], points[finite], atol=1e-7, rtol=0)
    assert np.isnan(rebuilt[~finite]).all()


def test_long_strided_track_crosses_block_boundaries():
    latitudes = np.linspace(-79.0, 89.0, 257)[::-1, None]
    longitudes = np.linspace(-175.0, 175.0, 137)[None, :]
    xyz = np.stack(lla_to_ecef(latitudes, longitudes, 123.0), axis=-1)
    lat, lon, height = ecef_to_lla(xyz[..., 0], xyz[..., 1], xyz[..., 2])
    np.testing.assert_allclose(lat, np.broadcast_to(latitudes, lat.shape), atol=1e-11)
    np.testing.assert_allclose(lon, np.broadcast_to(longitudes, lon.shape), atol=1e-11)
    np.testing.assert_allclose(height, 123.0, atol=1e-7, rtol=0)


@pytest.mark.parametrize("transform", [ecef_to_lla, lla_to_ecef])
def test_empty_and_scalar_array_shapes(transform):
    assert all(output.shape == (2, 0) for output in transform(np.empty((2, 0)), 4.0, 5.0))
    assert all(output.shape == () for output in transform(3.0, np.array(4.0), 5.0))
    assert all(output.shape == (2,) for output in transform(3.0, 4.0, np.arange(2)))
    with pytest.raises(ValueError):
        transform(np.arange(2), np.arange(3), 1.0)
