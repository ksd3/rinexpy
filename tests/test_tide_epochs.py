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


def test_vectorized_frequency_terms_over_block_boundaries():
    from rinexpy.tides import step2_diurnal_displacement, step2_long_period_displacement

    times = np.datetime64("2016-12-31T23:00:00.123") + np.arange(8400) * np.timedelta64(1, "s")
    station = np.array([4075578.385, 931852.890, 4801570.154])
    result = step2_displacement(station, times.reshape(100, 84))
    assert result.shape == (100, 84, 3)
    separate = step2_diurnal_displacement(station, times) + step2_long_period_displacement(
        station, times
    )
    np.testing.assert_allclose(result.reshape(-1, 3), separate, atol=1e-15)
    for i in (0, 3599, 3600, 4095, 4096, 8191, 8192, -1):
        expected = step2_displacement(station, times[i].item())
        np.testing.assert_allclose(separate[i], expected, atol=1e-15)
    assert step2_displacement(station, times[:0]).shape == (0, 3)
    with pytest.raises(ValueError, match="UTC times"):
        step2_displacement(station, np.datetime64("NaT", "ns"))


@pytest.mark.parametrize("body", ["sun_position_ecef", "moon_position_ecef"])
def test_astronomical_arrays_and_timezones(body):
    from rinexpy import tides

    calculate = getattr(tides, body)
    utc = datetime(2018, 7, 19, 6, 0, 0, tzinfo=UTC)
    eastern = timezone(timedelta(hours=-4))
    times = np.array(
        [
            [utc + timedelta(minutes=i), utc.astimezone(eastern) + timedelta(minutes=i)]
            for i in range(0, 60, 3)
        ]
    )
    result = calculate(times)
    assert result.shape == (*times.shape, 3)
    np.testing.assert_allclose(result[:, 0], result[:, 1], atol=0, rtol=0)
    expected = np.array([calculate(t) for t in times[:, 0]])
    np.testing.assert_allclose(result[:, 0], expected, atol=1e-4, rtol=1e-14)
    assert calculate(np.array([], dtype="datetime64[s]")).shape == (0, 3)
    with pytest.raises(ValueError, match="UTC times"):
        calculate(np.array([np.datetime64("NaT", "ns")]))
