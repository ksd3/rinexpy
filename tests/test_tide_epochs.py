"""Time and coordinate edge cases for terrestrial tidal motion."""

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from rinexpy.tides import _julian_date, _t_centuries_tt, step2_displacement


def test_julian_dates_preserve_fractional_seconds_and_utc_offset():
    t = datetime(2000, 1, 1, 12, 0, 0, 125000)
    assert (_julian_date(t) - 2451545) * 86400 == pytest.approx(0.125, abs=3e-5)
    # 32 seconds from UTC to TAI and a fixed 32.184 seconds to TT here.
    assert _t_centuries_tt(t) * 36525 * 86400 == pytest.approx(64.309, abs=3e-5)
    local = t.replace(tzinfo=UTC).astimezone(timezone(timedelta(hours=-5)))
    assert _t_centuries_tt(local) == _t_centuries_tt(np.datetime64(t))


def test_terrestrial_time_spans_two_seconds_across_last_leap():
    a = np.datetime64("2016-12-31T23:59:59", "s")
    b = np.datetime64("2017-01-01T00:00:00", "s")
    seconds = (_t_centuries_tt(b) - _t_centuries_tt(a)) * 36525 * 86400
    assert seconds == pytest.approx(2, abs=1e-5)


@pytest.mark.parametrize("pole", [-6356752.0, 6356752.0])
def test_tidal_terms_are_continuous_near_poles(pole):
    epoch = np.datetime64("2024-01-01T00:00:00")
    delta = step2_displacement(np.array([0, 0, pole]), epoch)
    assert np.isfinite(delta).all()
    for x, y in [(0.001, 0), (0, -0.001), (-0.001, 0)]:
        other = step2_displacement(np.array([x, y, pole]), epoch)
        np.testing.assert_allclose(delta, other, atol=2e-11)


@pytest.mark.parametrize("position", [[0, 0, 0], [0, 0], [0, np.nan, 1]])
def test_station_tides_require_physical_xyz(position):
    with pytest.raises(ValueError, match="station_ecef"):
        step2_displacement(np.array(position), np.datetime64("2018-12-12"))
