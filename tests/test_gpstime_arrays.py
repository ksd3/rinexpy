"""Calendar conversion for matching GPS observations with UTC maps."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import rinexpy.gpstime as gps


def test_preserves_the_last_nanosecond_and_first_after_each_leap():
    boundaries = np.array([d for d, _ in gps.LEAP_SECONDS], dtype="datetime64[ns]")
    utc = boundaries[:, None] + np.array([-1, 0, 1], dtype="timedelta64[ns]")
    before = np.arange(len(boundaries))[:, None]
    shifts = (before + [0, 1, 1]).astype("timedelta64[s]")
    np.testing.assert_array_equal(gps.utc_to_gpst(utc), utc + shifts)
    np.testing.assert_array_equal(gps.gpst_to_utc(utc + shifts), utc)
    # Both endpoints shown here lie in the unrepresentable second 23:59:60.
    gap = (utc + shifts)[:, 1:2] - np.array([10**9, 1], dtype="timedelta64[ns]")
    with pytest.raises(ValueError, match="leap second"):
        gps.gpst_to_utc(gap)
    assert np.isnat(gps.gpst_to_utc(gap, leap_second="nat")).all()


def test_missing_times_and_leap_seconds_marked_individually():
    labels = np.array(
        [
            "2017-01-01T00:00:16.999999999",
            "2017-01-01T00:00:17",
            "NaT",
            "2017-01-01T00:00:18",
            "2019-01-15T03:43:30.123456789",
        ],
        dtype="datetime64[ns]",
    )
    original = labels.copy()
    expected = np.array(
        [
            "2016-12-31T23:59:59.999999999",
            "NaT",
            "NaT",
            "2017-01-01",
            "2019-01-15T03:43:12.123456789",
        ],
        dtype="datetime64[ns]",
    )
    np.testing.assert_array_equal(gps.gpst_to_utc(labels, leap_second="nat"), expected)
    np.testing.assert_array_equal(labels, original)
    assert np.isnat(gps.gpst_to_utc(labels[1], leap_second="nat"))
    with pytest.raises(ValueError, match="leap_second"):
        gps.gpst_to_utc(labels, leap_second="guess")


@pytest.mark.parametrize("unit", ["D", "s", "us", "ns"])
def test_modern_multidimensional_strided_arrays_and_empty_inputs(unit):
    utc = np.datetime64("2024-01-01", unit) + np.arange(48).reshape(6, 8)
    utc = utc[::-1, ::3]
    gpst = gps.utc_to_gpst(utc)
    assert gpst.dtype == np.dtype("datetime64[ns]")
    np.testing.assert_array_equal(gpst, utc + np.timedelta64(18, "s"))
    np.testing.assert_array_equal(gps.gpst_to_utc(gpst), utc)
    np.testing.assert_array_equal(gps.gpst_to_utc(utc[:0]), utc[:0])
    assert gps.utc_to_gpst([]).size == 0
    assert np.isnat(gps.utc_to_gpst(np.datetime64("NaT", unit)))


def test_python_datetimes_and_mixed_calendar_types():
    local = datetime(2017, 1, 1, 5, 29, 59, 123456, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    label = gps.utc_to_gpst(local)
    assert isinstance(label, np.datetime64)
    assert label == np.datetime64("2017-01-01T00:00:16.123456")
    with pytest.raises(ValueError, match="naive"):
        gps.gpst_to_utc(local)
    inputs = [local, datetime(1979, 12, 31), np.datetime64("2017-01-01T00:00:00.000000001")]
    expected = np.array(
        [label, "1979-12-31", "2017-01-01T00:00:18.000000001"], dtype="datetime64[ns]"
    )
    np.testing.assert_array_equal(gps.utc_to_gpst(inputs), expected)
    assert gps.gpst_to_utc(datetime(2019, 1, 15, 3, 43, 30)) == np.datetime64("2019-01-15T03:43:12")


def test_timestamp_subclasses_keep_nanoseconds():
    label = pd.Timestamp("2017-01-01T00:00:00.123456789Z")
    expected = np.array(["2017-01-01T00:00:18.123456789", "NaT"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(gps.utc_to_gpst([label, pd.NaT]), expected)


@pytest.mark.parametrize(
    "value",
    [
        np.datetime64("3000"),
        np.datetime64("2500-01-01", "s"),
        np.array(["2000-01-01", "1600-01-01"], dtype="datetime64[us]"),
        [np.datetime64("2500-01-01", "s"), np.datetime64("2018-01-01", "ns")],
        datetime(3000, 1, 1),
        np.datetime64(123, "ps"),
        [np.datetime64("3000"), np.datetime64("2018", "ns")],
    ],
)
def test_reject_unrepresentable_inputs(value):
    for convert in (gps.utc_to_gpst, gps.gpst_to_utc):
        with pytest.raises(ValueError, match="exactly"):
            convert(value)


def test_invalid_inputs_and_result_outside_nanosecond_range():
    for value in (123, [None], [datetime(2000, 1, 1), 5], "2024"):
        with pytest.raises(ValueError, match="datetime"):
            gps.utc_to_gpst(value)
    with pytest.raises(ValueError, match="outside"):
        gps.utc_to_gpst(np.datetime64("2262-04-11T23:47:16.854775807"))


def test_new_leap_table_entry_updates_both_axes(monkeypatch):
    boundary = datetime(2030, 1, 1)
    old = gps.utc_to_gpst(boundary)
    monkeypatch.setattr(gps, "LEAP_SECONDS", [*gps.LEAP_SECONDS, (boundary, 38)])
    assert gps.utc_to_gpst(boundary) == old + np.timedelta64(1, "s")
    assert gps.gpst_to_utc(old + np.timedelta64(1, "s")) == np.datetime64(boundary)
    with pytest.raises(ValueError, match="leap second"):
        gps.gpst_to_utc(old)


def test_nominal_orbit_epochs_agree_at_irn_and_bdt_origins():
    # RINEX 4.02 4.1.4-6. NavIC shares the first GPS week rollover
    # instant. BDT started at the beginning of 2006 UTC.
    irn = np.datetime64("1999-08-22T00:00:00", "ns")
    start = np.datetime64("1999-08-21T23:59:47", "ns")
    for scale in ("GPS", "G", "GPST", "GAL", "QZS", "IRN", "", None):
        assert gps._nominal_gpst(irn, scale) == gps.utc_to_gpst(start)
    bdt = np.array([["2006-01-01", "NaT", "2024-04-09T00:00:00.123456789"]], dtype="datetime64[ns]")
    result = gps._nominal_gpst(bdt, "BDT")
    np.testing.assert_array_equal(result, bdt + np.timedelta64(14, "s"))
    assert result[0, 0] == gps.utc_to_gpst(bdt[0, 0])


def test_nominal_glonass_grid_crosses_leap_seconds_and_rejects_wrapping():
    times = np.array(["2016-12-31T23:59:59.001", "2017-01-01T00:00:00.002"], dtype="datetime64[ns]")
    for system in ("GLO", "utc "):
        np.testing.assert_array_equal(
            gps._nominal_gpst(times, system), times + np.array([17, 18], dtype="timedelta64[s]")
        )
    with pytest.raises(ValueError, match="unsupported"):
        gps._nominal_gpst(times, "MIXED")
    with pytest.raises(ValueError, match="outside"):
        gps._nominal_gpst(np.datetime64("2262-04-11T23:47:16.854775807"), "BDT")
    with pytest.raises(ValueError, match="represented"):
        gps._nominal_gpst(np.datetime64("2500-01-01"), "GPS")
