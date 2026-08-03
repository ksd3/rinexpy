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
