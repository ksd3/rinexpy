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


@pytest.mark.parametrize(
    ("minimum", "expected"),
    [
        (7, [2.5434069554625784, 2.2337600851999153, 1.2600400420739735, 1.8444465865409476]),
        (25, [6.078274528666571, 4.872620614473343, 2.2295526046717153, 4.332612010738112]),
    ],
)
def test_cutoff_against_rtklib(minimum, expected):
    # RTKLIB explorer c89aadd88, dops(), for two visibility masks.
    actual = _values(_sky(), elevation_mask_deg=minimum)
    np.testing.assert_allclose(actual[:4], expected, atol=2e-13, rtol=0)
    assert np.isnan(_values(_sky(), elevation_mask_deg=45)).all()


def test_station_network_broadcast_and_tracking_gaps(monkeypatch):
    from rinexpy import geodesy

    other = lla_to_ecef(16.2, -5.3, 250)
    stations = np.array([_RX, other])[:, None, :]
    sv = np.repeat(_sky()[:, None, :], 7, axis=1).transpose(1, 0, 2)
    sv[1, :2] = np.nan
    sv[2, :3] = 0
    sv[3] = _sky(np.arange(0, 360, 45), np.full(8, 20))
    sv[4, 3:] = np.nan
    sv.flags.writeable = stations.flags.writeable = False
    monkeypatch.setattr(geodesy, "_DOP_BLOCK_LINKS", 24)
    with np.errstate(all="raise"):
        tracks = dop(sv, stations, elevation_mask_deg=5)
    assert np.isnan(tracks["GDOP"][0, 3])
    assert np.isnan(tracks["GDOP"][:, 4]).all()
    for site, (rx,) in enumerate(stations):
        expected = [_values(epoch, rx, elevation_mask_deg=5) for epoch in sv]
        for j, name in enumerate(_NAMES):
            assert tracks[name].shape == (2, 7)
            np.testing.assert_allclose(tracks[name][site], np.array(expected)[:, j], rtol=2e-13)


def test_receiver_tracks_invalid_samples_and_empty_orbits():
    track = _RX + np.arange(21).reshape(7, 3)
    track[4, 0] = np.inf
    with np.errstate(all="raise"):
        values = dop(_sky(), track)
    expected = [_values(_sky(), receiver) for receiver in track]
    np.testing.assert_allclose(np.array(list(values.values())).T, expected, rtol=2e-13)
    assert all(np.isnan(a[4]) for a in values.values())
    empty = dop(np.empty((0, 8, 3)), _RX)
    assert all(a.shape == (0,) for a in empty.values())
    assert np.isnan(dop(np.empty((7, 0, 3)), track)["HDOP"]).all()
    with pytest.raises(ValueError):
        dop(np.empty((3, 8, 3)), track)


@pytest.mark.parametrize("mask", [np.nan, -np.inf, 91, -91, True, np.array([5, 7])])
def test_invalid_visibility_mask(mask):
    with pytest.raises(ValueError, match="elevation_mask_deg"):
        dop(_sky(), _RX, elevation_mask_deg=mask)


def test_elevation_mask_includes_boundary():
    sv = _sky([10, 51, 95, 138, 191, 290, 310, 342], [23, 35, 50, 12, 7, 60, 71, 7])
    np.testing.assert_allclose(_values(sv, elevation_mask_deg=7), _values(sv), rtol=1e-14)
    np.testing.assert_allclose(
        _values(sv, elevation_mask_deg=7.000001),
        _values(sv[[0, 1, 2, 3, 5, 6]]),
        rtol=1e-14,
    )
