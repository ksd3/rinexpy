"""Geometric dilution of precision with physical and rank-deficient skies."""

import numpy as np
import pytest

from rinexpy.geodesy import dop, lla_to_ecef

_NAMES = ("GDOP", "PDOP", "HDOP", "VDOP", "TDOP")
_RX = np.array(lla_to_ecef(0, 0, 0))
_AZ = [15, 46, 103, 172, 193, 248, 302, 333]
_EL = [4, 28, 70, 13, 21, 54, 62, 40]


def _sky(azimuth=_AZ, elevation=_EL):
    # At 0° N, 0° E, Up, East and North point along ECEF X, Y and Z.
    az = np.radians(azimuth)
    el = np.radians(elevation)
    return _RX + 20_000_000 * np.column_stack(
        (np.sin(el), np.cos(el) * np.sin(az), np.cos(el) * np.cos(az))
    )


def _values(sv, rx=_RX, **options):
    values = dop(sv, rx, **options)
    assert tuple(values) == _NAMES
    assert all(isinstance(v, float) for v in values.values())
    return list(values.values())


def test_common_clock_against_rtklib():
    # RTKLIB explorer c89aadd88, dops(), using _AZ and _EL in radians.
    expected = [1.8911656658771074, 1.7220579425163178, 1.1468415075807983, 1.2846159402223434]
    expected.append(np.sqrt(expected[0] ** 2 - expected[1] ** 2))
    np.testing.assert_allclose(_values(_sky()), expected, rtol=2e-14)


def test_exact_regular_tetrahedron_and_missing_satellites():
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    sv = _RX + signs * 1e7
    # Orthogonal columns give G.T @ G = diag(4/3, 4/3, 4/3, 4).
    expected = np.sqrt([2.5, 2.25, 1.5, 0.75, 0.25])
    np.testing.assert_allclose(_values(sv), expected, rtol=2e-15)
    missing = [[np.nan, 0, 1], [np.inf, 2, 3], [0, 0, 0], _RX]
    with np.errstate(all="raise"):
        np.testing.assert_allclose(_values(np.vstack((sv, missing))), expected, rtol=2e-15)
        assert np.isnan(_values(np.vstack((sv[:3], missing)))).all()
        assert np.isnan(_values(sv, [0, np.nan, 1])).all()


@pytest.mark.parametrize("angle", [5.0, 10.0, 30.0, 40.0, 75.0])
def test_constant_elevation_cannot_separate_clock_from_height(angle):
    sv = _sky(np.arange(0, 360, 45), np.full(8, angle))
    with np.errstate(all="raise"):
        assert np.isnan(_values(sv)).all()


def test_weak_but_observable_geometry_keeps_large_dop():
    angles = np.full(8, 30.0)
    angles[0] += 0.000001
    values = _values(_sky(np.arange(0, 360, 45), angles))
    assert np.isfinite(values).all()
    assert values[0] > 1e7
    assert 0 < values[2] < 2


@pytest.mark.parametrize(("sv", "rx"), [(np.zeros(6), _RX), (np.zeros((6, 2)), _RX), (_sky(), [0])])
def test_invalid_coordinate_shapes(sv, rx):
    with pytest.raises(ValueError, match="ECEF"):
        dop(sv, rx)
