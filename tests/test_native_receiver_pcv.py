"""Differential checks for the ground receiver ANTEX kernel."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.antex import _pcv_array

pytestmark = pytest.mark.skipif(
    _native.receiver_pcv is None, reason="native receiver PCV kernel unavailable"
)


def _table(rows, columns, noazi=True):
    rng = np.random.default_rng(837)
    zen = np.linspace(0.0, 1.0, columns) ** 2 * 70
    az = np.linspace(0.0, 1.0, rows) ** 2 * 360
    frequency = {"zenith_deg": zen}
    if rows:
        frequency["azimuth_deg"] = az
        frequency["pcv"] = rng.normal(size=(rows, columns))
    if noazi:
        frequency["noazi"] = rng.normal(size=columns)
    return {"frequencies": {"G01": frequency}}


@pytest.mark.parametrize("rows", [0, 1, 5, 73])
@pytest.mark.parametrize("columns", [1, 19])
@pytest.mark.parametrize("noazi", [False, True])
def test_queries_include_wrap_gaps_and_outside_calibration_range(monkeypatch, rows, columns, noazi):
    entry = _table(rows, columns, noazi)
    az = np.array([-720.0, -10, 0, 5, 45, 180, 359, 360, 765, np.nan, np.inf, -np.inf])
    el = np.array([np.nan, np.inf, -np.inf, -0.1, 0.0, 10, 20, 45, 75, 90, 90.1])
    azimuth, elevation = np.meshgrid(az, el)
    azimuth, elevation = azimuth.T, elevation.T
    azimuth.flags.writeable = elevation.flags.writeable = False
    for a in entry["frequencies"]["G01"].values():
        a.flags.writeable = False
    actual = _pcv_array(entry, "G01", azimuth, elevation)
    monkeypatch.setattr(_native, "receiver_pcv", None)
    expected = _pcv_array(entry, "G01", azimuth, elevation)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


def test_exact_noazi_node_with_missing_adjacent_samples():
    entry = {
        "frequencies": {
            "G01": {
                "zenith_deg": np.array([0.0, 5.0, 15.0, 30.0]),
                "noazi": np.array([np.nan, 3.0, np.nan, 7.0]),
            }
        }
    }
    result = _pcv_array(entry, "G01", np.zeros(4), np.array([85, 82, 60, 10]))
    np.testing.assert_allclose(result, [0.003, np.nan, 0.007, 0.007])


def test_azimuth_grid_defaults_to_noazi_for_missing_direction():
    entry = _table(3, 2)
    freq = entry["frequencies"]["G01"]
    freq["noazi"][:] = [0, 8]
    freq["pcv"][:] = [[0, 2], [2, 4], [0, 2]]
    actual = _pcv_array(entry, "G01", np.array([np.nan, 45, -270, 360]), np.full(4, 55.0))
    np.testing.assert_allclose(actual, [0.004, 0.002, 0.003, 0.001])


def test_malformed_grid_shape_uses_existing_noazi_fallback():
    entry = _table(5, 3)
    freq = entry["frequencies"]["G01"]
    freq["pcv"] = freq["pcv"][:-1]
    freq["noazi"][:] = [2, 7, 12]
    result = _pcv_array(entry, "G01", np.array([15.0, 30]), np.array([90, 0]))
    np.testing.assert_allclose(result, [0.002, 0.012])


@pytest.mark.parametrize("index", range(6))
def test_kernel_rejects_incompatible_shapes(index):
    values = [
        np.zeros(4),
        np.zeros(4),
        np.arange(3.0),
        np.arange(5.0),
        np.ones((5, 3)),
        np.zeros(3),
    ]
    values[index] = values[index][:-1]
    with pytest.raises(ValueError, match="dimensions"):
        _native.receiver_pcv(*values)


@pytest.mark.parametrize("axis", [2, 3])
@pytest.mark.parametrize("invalid", [np.nan, 0.0, -1.0])
def test_kernel_checks_calibration_axes(axis, invalid):
    values = [
        np.zeros(4),
        np.zeros(4),
        np.arange(3.0),
        np.arange(5.0),
        np.ones((5, 3)),
        np.zeros(3),
    ]
    values[axis][1] = invalid
    with pytest.raises(ValueError, match="increasing"):
        _native.receiver_pcv(*values)
