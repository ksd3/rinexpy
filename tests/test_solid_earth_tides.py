"""Solid-tide comparisons with independently supplied Earth-fixed body vectors."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import rinexpy as rp
from rinexpy.tides import moon_position_ecef, sun_position_ecef


@pytest.mark.parametrize(
    ("date", "station", "sun", "moon", "expected"),
    [
        (
            "2009-04-13",
            [4075578.385, 931852.890, 4801570.154],
            [137859926952.015, 54228127881.435, 23509422341.696],
            [-179996231.920342, -312468450.131567, -169288918.592160],
            [0.07700420357108126, 0.06304056321824968, 0.05516568152597247],
        ),
        (
            "2012-07-13",
            [1112189.660, -4842955.026, 3985352.284],
            [-54537460436.2357, 130244288385.279, 56463429031.5996],
            [300396716.912, 243238281.451, 120548075.939],
            [-0.02036831479592076, 0.05658254776225972, -0.07597679676871742],
        ),
        (
            "2015-07-15",
            [1112200.5696, -4842957.8511, 3985345.9122],
            [100210282451.6279, 103055630398.3160, 56855096480.4475],
            [369817604.4348, 1897917.5258, 120804980.8284],
            [0.005095708691723638, 0.08286630259835287, -0.06366349254041896],
        ),
    ],
)
def test_iers_dehanttideinel_examples(date, station, sun, moon, expected):
    # IERS Conventions Centre, DEHANTTIDEINEL.F, examples A, B and C.
    actual = rp.solid_earth_tides(station, np.datetime64(date), sun_ecef_m=sun, moon_ecef_m=moon)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_broadcast_single_body_position_and_shape():
    epochs = np.arange("2018-01-01T00", "2018-01-03T00", dtype="datetime64[h]").reshape(3, 16)
    station = np.array([0, 0, -6356752.3])
    sun = sun_position_ecef(epochs)
    moon = moon_position_ecef(epochs[0])
    calculated = rp.solid_earth_tides(station, epochs, sun_ecef_m=sun, moon_ecef_m=moon)
    assert calculated.shape == (3, 16, 3)
    np.testing.assert_allclose(calculated[0], rp.solid_earth_tides(station, epochs[0]), atol=1e-12)
    np.testing.assert_allclose(
        calculated[1, 4],
        rp.solid_earth_tides(station, epochs[1, 4], moon_ecef_m=moon[4]),
        atol=1e-12,
    )
    assert rp.solid_earth_tides(station, epochs[:0]).shape == (0, 16, 3)


def test_equivalent_timezone_and_utc_coordinates():
    utc = datetime(2018, 7, 19, 12)
    local = datetime(2018, 7, 19, 8, tzinfo=timezone(timedelta(hours=-4)))
    station = [0, 6378137, 0]
    a, b = rp.solid_earth_tides(station, [utc, local])
    np.testing.assert_array_equal(a, b)
    assert np.linalg.norm(a) < 0.6


@pytest.mark.parametrize("invalid", [1, [1], [1, 2], [1, np.nan, 3], [0, 0, 0]])
def test_invalid_body(invalid):
    with pytest.raises(ValueError, match="body coordinates"):
        rp.solid_earth_tides([1, 2, 3], datetime(2020, 1, 1), moon_ecef_m=invalid)
