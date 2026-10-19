"""Independent scalar, array and optional native receiver PCV checks."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.antex import _pcv_array, apply_antex_pcv


@pytest.mark.parametrize(
    ("az_axis", "zen_axis", "grid", "azimuth", "elevation", "expected_mm"),
    [
        ([0], [0, 90], [[1, 7]], [137, 400], [60, 0], [3, 7]),
        ([90, 180], [0], [[2], [8]], [0, 135, 270, 360], [50] * 4, [2, 5, 8, 2]),
        ([30], [0], [[4]], [30, 60, 90, -20], [0, 90, 45, -5], [4, 4, 4, 0]),
        (
            [0, 180, 360],
            [0, 30, 60],
            [[np.nan] * 3, [np.nan, 3, 8], [np.nan, 5, np.nan]],
            [180, 270, 180, 90, 180],
            [60, 60, 45, 60, 0],
            [3, 4, 5.5, np.nan, 8],
        ),
    ],
)
def test_incomplete_calibration_tables(
    monkeypatch, az_axis, zen_axis, grid, azimuth, elevation, expected_mm
):
    pattern = {
        "azimuth_deg": np.asarray(az_axis, dtype=float),
        "zenith_deg": np.asarray(zen_axis, dtype=float),
        "pcv": np.asarray(grid, dtype=float),
    }
    antenna = {"frequencies": {"G01": pattern}}
    az, el = np.asarray(azimuth, dtype=float), np.asarray(elevation, dtype=float)
    scalar = [apply_antex_pcv(antenna, "G01", e, az_deg=a) for a, e in zip(az, el, strict=True)]
    backend = _pcv_array(antenna, "G01", az, el)
    monkeypatch.setattr(_native, "receiver_pcv", None)
    numpy = _pcv_array(antenna, "G01", az, el)
    for result in (scalar, backend, numpy):
        np.testing.assert_allclose(result, np.array(expected_mm) * 1e-3, atol=1e-15, rtol=0)
