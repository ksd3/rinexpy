"""Wind-up sign, body frame, wrapping and projection on GPS L1/L2."""

from datetime import datetime

import numpy as np
import pytest

from rinexpy.geodesy import phase_wind_up_correction
from rinexpy.ppp import (
    _WIND_UP_M_PER_CYCLE,
    _nominal_sat_body_axes,
    _rx_antenna_axes,
    _sun_ecef_unit,
)


@pytest.mark.parametrize(
    ("satellite", "station", "sun", "previous", "effect"),
    [
        (
            [21418348.672, -15486110.749, 398458.861],
            [2919785.77399173, -5383744.97004269, 1774604.83433821],
            [-142006174497.55215, -4756805103.4037161, 54083391230.365265],
            0.0,
            0.17023180894456566,
        ),
        (
            [19964677.234, 3979967.729, 17162841.057],
            [4331296.87945757, 567556.120186008, 4633134.09731565],
            [-141548709889.32211, -14088482638.546383, 53626929836.482071],
            -1.400416703471193,
            -1.0093127744833776,
        ),
    ],
)
def test_additive_wind_up_is_negative_rtklib_error(satellite, station, sun, previous, effect):
    # Numeric references from RTKLIB 71db0ffa windupcorr + sunmoonpos,
    # GPS week 2010 at 345600 and 431100 seconds, ERP fixed to zero.
    satellite, station = np.array(satellite), np.array(station)
    sx, sy = _nominal_sat_body_axes(satellite, np.asarray(sun) / np.linalg.norm(sun))
    rx, ry = _rx_antenna_axes(station)
    value = phase_wind_up_correction(sx, sy, rx, ry, satellite - station, previous_cycles=-previous)
    assert value == pytest.approx(-effect, abs=1e-11)
    assert pytest.approx(299792458.0 / (1575.42e6 + 1227.60e6), abs=1e-15) == _WIND_UP_M_PER_CYCLE


def test_facing_dipoles_and_independent_unwrap_in_one_batch():
    # Transmitter z axis down, receiver z axis up. The same quarter turn
    # must leave independent whole-cycle offsets on three tracks.
    x = np.array([1.0, 0.0, 0.0])
    y = np.array([0.0, 1.0, 0.0])
    k = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    result = phase_wind_up_correction(x, -y, y, -x, k, previous_cycles=[-1.0, 0.0, 3.0])
    np.testing.assert_allclose(result, [-0.75, 0.25, 3.25])
    with pytest.raises(ValueError, match="three ECEF"):
        phase_wind_up_correction(x, -y, y, -x, k[:, 1:])


def test_undefined_yaw_holds_continuity_without_corrupting_other_satellites():
    sun = _sun_ecef_unit(datetime(2018, 7, 19))
    positions = np.array([sun * 2.6e7, [1.0e7, -1.0e7, 2.2e7]])
    station = np.array([6378137.0, 0.0, 0.0])
    with np.errstate(invalid="raise", divide="raise"):
        sx, sy = _nominal_sat_body_axes(positions, sun)
        rx, ry = _rx_antenna_axes(station)
        result = phase_wind_up_correction(
            sx, sy, rx, ry, positions - station, previous_cycles=[1.2, 0.0]
        )
    assert result[0] == 1.2
    assert np.isfinite(result[1])
