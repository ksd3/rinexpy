"""Tests for the GPS time utilities."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from rinexpy.gpstime import (
    GPS_EPOCH,
    LEAP_SECONDS,
    datetime_to_gps,
    datetime_to_gps_seconds,
    gps_seconds_to_datetime,
    gps_to_datetime,
    gps_week_rollover,
    leap_seconds_at,
)


def test_gps_epoch_is_week_zero():
    assert datetime_to_gps(GPS_EPOCH) == (0, 0.0)


def test_known_known_week_number():
    # GPS_EPOCH (1980-01-06) is week 0. 1983 weeks * 7 days = 13881 days,
    # so GPS week 1983 begins 2018-01-07 00:00:18 GPS == 2018-01-07 UTC
    # (after subtracting the 18-leap-second offset).
    week, sow = datetime_to_gps(datetime(2018, 1, 7))
    assert week == 1983
    # Subtract the 18-second leap offset and we're 18s into the week.
    assert sow == pytest.approx(18.0, abs=1e-6)


def test_round_trip():
    t = datetime(2020, 6, 15, 12, 34, 56)
    week, sow = datetime_to_gps(t)
    back = gps_to_datetime(week, sow)
    assert abs((back - t).total_seconds()) < 1e-6


def test_continuous_seconds_round_trip():
    t = datetime(2024, 3, 14, 1, 59, 26, 535_897)
    s = datetime_to_gps_seconds(t)
    back = gps_seconds_to_datetime(s)
    assert abs((back - t).total_seconds()) < 1e-6


def test_leap_seconds_growing():
    assert leap_seconds_at(datetime(1980, 1, 1)) == 19
    assert leap_seconds_at(datetime(1985, 1, 1)) == 22
    assert leap_seconds_at(datetime(2017, 6, 1)) == 37
    assert leap_seconds_at(datetime(2026, 1, 1)) == 37  # no leap since 2017


def test_rollover_resolves_close_to_reference():
    week_full = 2356
    ten_bit = week_full % 1024
    resolved = gps_week_rollover(ten_bit, datetime(2025, 4, 1))
    assert resolved == week_full


@pytest.mark.parametrize("boundary,n", LEAP_SECONDS)
def test_inverse_uses_gps_epoch_of_each_utc_offset_change(boundary, n):
    # UTC 23:59:59 is followed in GPST by two seconds before midnight.
    prior = boundary - timedelta(seconds=1)
    transition = (boundary - GPS_EPOCH).total_seconds() + n - 19
    assert datetime_to_gps_seconds(prior) == transition - 2
    assert gps_seconds_to_datetime(transition - 2) == prior
    assert gps_seconds_to_datetime(transition) == boundary
    for dt in (prior - timedelta(seconds=3), prior, prior.replace(microsecond=999999), boundary):
        assert gps_to_datetime(*datetime_to_gps(dt)) == dt
    for offset in (1.0, 0.25):
        week, sow = divmod(transition - offset, 604800)
        with pytest.raises(ValueError, match="leap second"):
            gps_to_datetime(int(week), sow)
        with pytest.raises(ValueError, match="leap second"):
            gps_seconds_to_datetime(transition - offset)


def test_fractional_time_and_aware_datetime_at_2016_leap_transition():
    before = datetime(2016, 12, 31, 23, 59, 59, 123456)
    local = datetime(2017, 1, 1, 5, 29, 59, 123456, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert leap_seconds_at(local) == 36
    assert datetime_to_gps(local) == (1930, 16.123456)
    assert datetime_to_gps_seconds(local) == datetime_to_gps_seconds(before)
    assert gps_to_datetime(1930, 16.123456) == before
    assert gps_to_datetime(1930, 18.0) == datetime(2017, 1, 1)


def test_new_leap_table_entry_refreshes_cached_gps_boundaries(monkeypatch):
    import rinexpy.gpstime as gps

    boundary = datetime(2030, 1, 1)
    old = gps.datetime_to_gps_seconds(boundary)
    assert gps.gps_seconds_to_datetime(old) == boundary
    monkeypatch.setattr(gps, "LEAP_SECONDS", [*LEAP_SECONDS, (boundary, 38)])
    assert gps.datetime_to_gps_seconds(boundary) == old + 1
    assert gps.gps_seconds_to_datetime(old + 1) == boundary
    with pytest.raises(ValueError, match="leap second"):
        gps.gps_seconds_to_datetime(old)
