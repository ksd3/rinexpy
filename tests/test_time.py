"""Tests for the time-parsing helpers."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from rinexpy._time import (
    normalize_interval,
    normalize_tlim,
    parse_header_epoch,
    parse_nav2_epoch,
    parse_nav3_epoch,
    parse_obs2_epoch,
    parse_obs3_epoch,
)


def test_parse_obs2_epoch_simple():
    line = " 18  6 22  6 17 30.0000000  0  3"
    assert parse_obs2_epoch(line) == datetime(2018, 6, 22, 6, 17, 30)


def test_parse_obs2_epoch_two_digit_year_pivot():
    # 79 -> 2079, 80 -> 1980
    line = " 79  1  1  0  0  0.0000000  0  1"
    assert parse_obs2_epoch(line).year == 2079
    line = " 80  1  1  0  0  0.0000000  0  1"
    assert parse_obs2_epoch(line).year == 1980


def test_parse_obs2_epoch_bad_flag():
    line = " 10  3  5  0  0  0.0000000  9  1"
    with pytest.raises(ValueError):
        parse_obs2_epoch(line)


def test_parse_obs3_epoch():
    line = "> 2018 05 13 01 30 00.0000000  0 25"
    assert parse_obs3_epoch(line) == datetime(2018, 5, 13, 1, 30, 0)


def test_parse_obs3_epoch_ns_matches_python_datetime():
    """The int-ns parser must agree with the datetime parser to nanosecond
    precision on the same line."""
    import numpy as np

    from rinexpy._time import parse_obs3_epoch_ns

    line = "> 2018 05 13 01 30 00.0500000  0 25"
    ns = parse_obs3_epoch_ns(line)
    dt = parse_obs3_epoch(line)
    assert np.datetime64(ns, "ns") == np.datetime64(dt, "ns")


def test_parse_obs3_epoch_ns_rejects_bad_line():
    from rinexpy._time import parse_obs3_epoch_ns

    with pytest.raises(ValueError):
        parse_obs3_epoch_ns("X 2018 05 13 01 30 00.0000000  0 25")


def test_obs3_repeated_hours_preserve_validation_and_rollovers():
    from rinexpy._time import datetime_to_ns, parse_obs3_epoch_ns

    midnight = datetime_to_ns(datetime(2017, 1, 1))
    assert parse_obs3_epoch_ns("> 2016 12 31 23 59 59.9999999") == midnight - 100
    assert parse_obs3_epoch_ns("> 2016 12 31 23 59 60.0000000") == midnight
    assert parse_obs3_epoch_ns("> 2017 01 01 00 00 00.0000001") == midnight + 100
    assert parse_obs3_epoch_ns("> 2016 12 31 23 30 00.0000000") == midnight - 1800 * 10**9
    for stamp in ("23 -1 30", "23 60 00", "24 00 00", "23 59 61"):
        with pytest.raises(ValueError):
            parse_obs3_epoch_ns(f"> 2016 12 31 {stamp}.0000000")
    with pytest.raises(ValueError):
        parse_obs3_epoch_ns("! 2016 12 31 23 30 00.0000000")


@pytest.mark.parametrize(
    ("second", "ns"),
    [
        ("30.2000000", 200_000_000),
        ("30.0000001", 100),
        ("30.9999999", 999_999_900),
        ("30.5      ", 500_000_000),
    ],
)
def test_observation_fraction_precision(second, ns):
    from rinexpy._time import datetime_to_ns, parse_obs3_epoch_ns

    t = datetime(2018, 5, 13, 1, 30, 30)
    obs2 = f" 18  5 13  1 30 {second}  0  3"
    obs3 = f"> 2018 05 13 01 30 {second}  0  3"
    assert parse_obs3_epoch_ns(obs3) == datetime_to_ns(t) + ns
    expected = t.replace(microsecond=ns // 1000)
    assert parse_obs3_epoch(obs3) == parse_obs2_epoch(obs2) == expected


def test_datetime_to_ns_round_trip():
    """``datetime_to_ns`` and ``parse_obs3_epoch_ns`` use the same algorithm."""
    import numpy as np

    from rinexpy._time import datetime_to_ns

    dt = datetime(2018, 5, 13, 1, 30, 0)
    assert np.datetime64(datetime_to_ns(dt), "ns") == np.datetime64(dt, "ns")


def test_parse_obs3_epoch_microseconds():
    line = "> 2018 05 13 01 30 00.5000000  0 25"
    assert parse_obs3_epoch(line) == datetime(2018, 5, 13, 1, 30, 0, 500_000)


def test_parse_obs3_epoch_wrong_marker():
    with pytest.raises(ValueError):
        parse_obs3_epoch("X 2018 05 13 01 30 00.0000000  0 25")


def test_parse_nav2_epoch():
    # Format: 'SV YY MM DD HH MM SS.S' - SV in cols 0-1, then space-separated.
    line = " 6 99  9  2 19  0  0.0 -.839701388031D-03"
    assert parse_nav2_epoch(line) == datetime(1999, 9, 2, 19, 0, 0)


def test_parse_nav3_epoch():
    line = "G07 2018 06 22 08 00 00 -.123D-04"
    assert parse_nav3_epoch(line) == datetime(2018, 6, 22, 8, 0, 0)


def test_parse_header_epoch_robust():
    # Note: spaces in the seconds field that some receivers emit.
    field = "  2018     6    22     6    17   30.0000000     GPS"
    t = parse_header_epoch(field)
    assert t == datetime(2018, 6, 22, 6, 17, 30)


@pytest.mark.parametrize(
    ("seconds", "second", "microsecond"),
    [
        ("1.2000000", 1, 200_000),
        ("30.2", 30, 200_000),
        ("59.9999999", 59, 999_999),
        ("12", 12, 0),
        ("", 0, 0),
    ],
)
def test_header_epoch_retains_all_microseconds(seconds, second, microsecond):
    field = f"  2018     6    22     6    17{seconds:>13s}     GPS"
    assert parse_header_epoch(field) == datetime(2018, 6, 22, 6, 17, second, microsecond)


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_first_and_last_observation_headers(version):
    from io import StringIO

    import rinexpy as rp

    stream = StringIO(
        f"     {version}           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        "  2019     7    19     0     0    1.2000000     GPS         TIME OF FIRST OBS\n"
        "  2019     7    19     0     0   30.2000000     GPS         TIME OF LAST OBS\n"
        f"{'':60s}END OF HEADER\n"
    )
    header = rp.rinexheader(stream)
    assert header["t0"] == datetime(2019, 7, 19, 0, 0, 1, 200_000)
    assert header["t1"] == datetime(2019, 7, 19, 0, 0, 30, 200_000)


def test_normalize_tlim_none():
    assert normalize_tlim(None) is None


def test_normalize_tlim_strings():
    a, b = normalize_tlim(("2018-01-01", "2018-01-02"))
    assert a == datetime(2018, 1, 1)
    assert b == datetime(2018, 1, 2)


def test_normalize_tlim_datetimes():
    a, b = (datetime(2018, 1, 1), datetime(2018, 1, 2))
    assert normalize_tlim((a, b)) == (a, b)


def test_normalize_tlim_swapped():
    with pytest.raises(ValueError):
        normalize_tlim((datetime(2020, 1, 1), datetime(2019, 1, 1)))


def test_normalize_tlim_wrong_length():
    with pytest.raises(ValueError):
        normalize_tlim((datetime(2020, 1, 1),))  # type: ignore[arg-type]


def test_normalize_interval_seconds():
    assert normalize_interval(30) == timedelta(seconds=30)
    assert normalize_interval(15.5) == timedelta(seconds=15.5)


def test_normalize_interval_timedelta():
    td = timedelta(minutes=2)
    assert normalize_interval(td) is td


def test_normalize_interval_none():
    assert normalize_interval(None) is None


def test_normalize_interval_negative():
    with pytest.raises(ValueError):
        normalize_interval(-1)


def test_normalize_interval_wrong_type():
    with pytest.raises(TypeError):
        normalize_interval("30")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "stamp",
    [
        "2024 02 30 00 00 00.0000000",
        "2023 02 29 00 00 00.0000000",
        "2023 01 01 24 00 00.0000000",
        "2023 01 01 00 60 00.0000000",
        "2023 01 01 00 00 61.0000000",
        "2023 01 01 00 00 00.-100000",
        "9999 01 01 00 00 00.0000000",
    ],
)
def test_obs3_epoch_ns_rejects_invalid_dates(stamp):
    from rinexpy._time import parse_obs3_epoch_ns

    with pytest.raises(ValueError):
        parse_obs3_epoch_ns(f"> {stamp}  0  1")


def test_obs3_epoch_ns_accepts_leap_day():
    from rinexpy._time import datetime_to_ns, parse_obs3_epoch_ns

    ns = parse_obs3_epoch_ns("> 2024 02 29 00 00 00.0000000  0  1")
    assert ns == datetime_to_ns(datetime(2024, 2, 29))
