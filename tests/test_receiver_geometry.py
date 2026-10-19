"""Receiver angles and antenna projections in the local ENU frame."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.geodesy import (
    _enu_rotation,
    _receiver_geometry,
    azimuth_elevation,
    lla_to_ecef,
)


@pytest.mark.parametrize("shape", [(0,), (1,), (32,), (11, 6), (2, 0, 3), (120, 15)])
@pytest.mark.parametrize("latitude", [-90, -39.1, 0, 43.2, 90])
def test_receiver_projection_matches_trigonometric_formula(monkeypatch, shape, latitude):
    rng = np.random.default_rng(732)
    longitude = 179.52
    rx = np.array(lla_to_ecef(latitude, longitude, 130.0))
    rotation = _enu_rotation(np.radians(latitude), np.radians(longitude))
    offset = np.array([0.15, -0.03, 1.272])
    sv = rng.normal(0, 15e6, size=(*shape, 6))[..., 1::2]
    sv[3::17] = np.nan
    before = sv.copy()
    for array in (rx, rotation, offset, sv):
        array.flags.writeable = False

    actual = _receiver_geometry(rx, sv, rotation, offset)
    public = azimuth_elevation(rx, sv)
    monkeypatch.setattr(_native, "receiver_geometry", None)
    az, el, projection = _receiver_geometry(rx, sv, rotation, offset)
    expected = azimuth_elevation(rx, sv)
    a, e = np.radians(az), np.radians(el)
    east, north, up = offset
    reference = (east * np.sin(a) + north * np.cos(a)) * np.cos(e) + up * np.sin(e)
    for result in (actual[2], projection):
        np.testing.assert_allclose(result, reference, atol=2e-15, rtol=0)
    for va, vb in zip(actual[:2], (az, el), strict=True):
        np.testing.assert_allclose(va, vb, atol=2e-11, rtol=0)
    for va, vb in zip(public, expected, strict=True):
        assert va.shape == shape
        np.testing.assert_allclose(va, vb, atol=2e-11, rtol=0)
    np.testing.assert_array_equal(sv, before)


def test_cardinal_directions_and_zenith():
    rx = np.array([6378137.0, 0.0, 0.0])
    rotation = _enu_rotation(0, 0)
    offset = np.array([0.15, -0.03, 1.272])
    sv = rx + np.array([[0, 0, 1], [0, 1, 0], [0, 0, -1], [0, -1, 0], [1, 0, 0]]) * 2e7
    az, el, projection = _receiver_geometry(rx, sv, rotation, offset)
    np.testing.assert_allclose(az[:4], [0, 90, 180, 270], atol=1e-12)
    np.testing.assert_allclose(el, [0, 0, 0, 0, 90], atol=1e-12)
    np.testing.assert_allclose(projection, [-0.03, 0.15, 0.03, -0.15, 1.272], atol=1e-15)


@pytest.mark.skipif(_native.receiver_geometry is None, reason="native geometry unavailable")
@pytest.mark.parametrize("index", range(4))
def test_native_receiver_geometry_checks_shapes(index):
    args = [np.zeros(3), np.zeros((8, 3)), np.eye(3), np.zeros(3)]
    args[index] = args[index][..., :-1]
    with pytest.raises(ValueError, match="XYZ"):
        _native.receiver_geometry(*args)
