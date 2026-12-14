"""Station, rover and satellite-grid coordinates in local ENU frames."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.geodesy import azimuth_elevation, ecef_to_enu, enu_to_ecef, lla_to_ecef


def _receivers(size):
    # Include the poles, equator and date line with a mix of heights.
    latitude = np.linspace(-90.0, 90.0, size)
    longitude = np.linspace(180.0, -180.0, size)
    radius = np.linspace(-400.0, 4000.0, size)
    xyz = np.stack(lla_to_ecef(latitude, longitude, radius), axis=-1)
    phi, lam = np.radians(latitude), np.radians(longitude)
    up = np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))
    east = np.column_stack((-np.sin(lam), np.cos(lam), np.zeros_like(phi)))
    north = np.cross(up, east)
    return xyz, np.stack((east, north, up), axis=1)


@pytest.mark.parametrize("size", [1, 9, 16_417])
def test_enu_track_agrees_with_geodetic_axes(size):
    xyz, axes = _receivers(size)
    offset = np.array([-0.0083, 0.146, 1.743])
    expected = xyz + np.einsum("i,tij->tj", offset, axes)
    np.testing.assert_allclose(enu_to_ecef(offset, xyz), expected, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        ecef_to_enu(expected, xyz), np.broadcast_to(offset, xyz.shape), atol=1e-9, rtol=0
    )


def test_enu_rover_grid_preserves_noncontiguous_satellites_and_nan():
    rx, axes = _receivers(1143)
    rng = np.random.default_rng(43)
    positions = rng.normal(scale=1.8e7, size=(1143, 35, 3))[:, ::-2, :]
    positions[2, 3] = np.nan
    positions.flags.writeable = False
    rx.flags.writeable = False
    expected = np.einsum("tki,tji->tkj", positions - rx[:, None, :], axes)
    rotated = ecef_to_enu(positions, rx[:, None, :])
    np.testing.assert_allclose(rotated, expected, atol=4e-8, rtol=0)
    back = enu_to_ecef(rotated, rx[:, None, :])
    np.testing.assert_allclose(back, positions, atol=4e-8, rtol=0)


def test_enu_fixed_reference_and_broadcast_receiver_grid():
    ref, _ = _receivers(7)
    position, _ = _receivers(13)
    enu = ecef_to_enu(position[None, :], ref[:, None])
    np.testing.assert_allclose(enu, [ecef_to_enu(position, r) for r in ref], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        enu_to_ecef(enu, ref[:, None]), np.broadcast_to(position, enu.shape), atol=1e-8, rtol=0
    )
    cube = np.broadcast_to(position[:, None, :], (13, 7, 3))
    np.testing.assert_allclose(ecef_to_enu(cube, ref), enu.transpose(1, 0, 2), atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        enu_to_ecef(ecef_to_enu(cube, ref[0]), ref[0]), cube, atol=1e-8, rtol=0
    )


def test_enu_empty_shapes_nonfinite_and_mismatched_tracks():
    ref, _ = _receivers(5)
    ready = ref.copy()
    ref[1, 0] = np.inf
    ready[3, 1] = np.nan
    for transform in (enu_to_ecef, ecef_to_enu):
        actual = transform(ready, ref)
        np.testing.assert_array_equal(
            np.isnan(actual).all(axis=1), [False, True, False, True, False]
        )
        assert transform(ready[:0], ref[:0]).shape == (0, 3)
        assert transform(np.empty((0, 5, 3)), ref).shape == (0, 5, 3)
        with pytest.raises(ValueError):
            transform(ready, ref[:3])
        with pytest.raises(ValueError, match="shape"):
            transform(ready, ref[:, :1])


def test_moving_receiver_angles_from_independent_local_axes():
    rx, axes = _receivers(31)
    az = np.array([0.0, 45.0, 272.0, 315.0, 90.0])
    el = np.array([-42.0, 10.0, 30.0, 85.0, 0.0])
    a, e = np.radians(az), np.radians(el)
    direction = np.column_stack((np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)))
    satellite = rx[:, None, :] + 24e6 * np.einsum("ki,tij->tkj", direction, axes)
    actual_az, actual_el = azimuth_elevation(rx[:, None, :], satellite)
    np.testing.assert_allclose((actual_az - az + 180) % 360 - 180, 0, atol=1e-10)
    np.testing.assert_allclose(actual_el, np.broadcast_to(el, actual_el.shape), atol=1e-10)
    paired = azimuth_elevation(rx, satellite[:, 2])
    np.testing.assert_allclose(paired[0], az[2], atol=1e-10)
    np.testing.assert_allclose(paired[1], el[2], atol=1e-10)
    assert azimuth_elevation(rx[:, None, :], satellite[:, :0])[0].shape == (31, 0)


@pytest.mark.parametrize("numpy_only", [False, True])
def test_roundoff_at_due_north_stays_inside_azimuth_bins(monkeypatch, numpy_only):
    if numpy_only:
        monkeypatch.setattr(_native, "receiver_geometry", None)
    rx = np.array([6_378_137.0, 0.0, 0.0])
    sv = rx + np.array([[1.0, -1e-10, 2e7], [1.0, -1e-6, 2e7], [1.0, 0, 2e7]])
    assert azimuth_elevation(rx, sv[0])[0] == 0.0
    for receiver in (rx, np.tile(rx, (3, 1))):
        az, _ = azimuth_elevation(receiver, sv)
        assert np.all((az >= 0.0) & (az < 360.0))
        np.testing.assert_array_equal(np.floor(az), [0, 359, 0])


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("numpy_only", [False, True])
def test_invalid_coordinates_cannot_create_finite_sky_angles(monkeypatch, invalid, numpy_only):
    if numpy_only:
        monkeypatch.setattr(_native, "receiver_geometry", None)
        monkeypatch.setattr(_native, "rotate_enu", None)
    rx = np.array(lla_to_ecef(42.5, -3.4, 100))
    points = np.tile([20e6, -4e6, 11e6], (257, 1))
    points[np.arange(3), np.arange(3)] = invalid
    original = points.copy()
    bad_receiver = np.array([rx[0], rx[1], invalid])
    with np.errstate(invalid="raise"):
        for transform in (ecef_to_enu, enu_to_ecef):
            assert np.isnan(transform(points[0], rx)).all()
            assert np.isnan(transform(points[3], bad_receiver)).all()
            result = transform(points, rx)
            assert np.isnan(result[:3]).all() and np.isfinite(result[3:]).all()
        assert np.isnan(azimuth_elevation(rx, points[1])).all()
        assert np.isnan(azimuth_elevation(bad_receiver, points[3])).all()
        for angle in azimuth_elevation(rx, points):
            assert np.isnan(angle[:3]).all() and np.isfinite(angle[3:]).all()
    np.testing.assert_array_equal(points, original)


@pytest.mark.parametrize("shape", [(13, 8), (3, 3, 37), (8, 10, 1)])
def test_local_geometry_splits_trajectory_and_receiver_axes(monkeypatch, shape):
    import rinexpy.geodesy as geo

    rx, _ = _receivers(int(np.prod(shape[:-1])))
    rx = rx.reshape(*shape[:-1], 1, 3)
    sky = np.random.default_rng(436).normal(scale=1.8e7, size=(*shape, 3))
    baseline = azimuth_elevation(rx, sky)
    enu = ecef_to_enu(sky, rx)
    limit = 12
    original = geo._enu_angles
    counts = []

    def record(east, north, up):
        counts.append(east.size)
        return original(east, north, up)

    monkeypatch.setattr(geo, "_LOCAL_BLOCK_LINKS", limit)
    monkeypatch.setattr(geo, "_enu_angles", record)
    actual = azimuth_elevation(rx, sky)
    assert max(counts) <= limit
    assert sum(counts) == int(np.prod(shape))
    np.testing.assert_allclose(actual, baseline, atol=2e-11, rtol=0)
    np.testing.assert_allclose(ecef_to_enu(sky, rx), enu, atol=4e-8, rtol=0)
    np.testing.assert_allclose(enu_to_ecef(enu, rx), sky, atol=4e-8, rtol=0)
