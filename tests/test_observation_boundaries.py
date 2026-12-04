"""Observation boundaries in headers, comments and special events."""

from io import StringIO

import numpy as np
import pytest

import rinexpy as rp
from rinexpy import _obs3_blocks, obs3
from rinexpy._time import parse_obs2_epoch, parse_obs2_epoch_ns

from .conftest import fixture
from .test_crinex_stream import OneWaySource
from .test_obs2 import _obs2_stream
from .test_obs3 import _obs3_stream
from .test_observation_scales import _record


@pytest.mark.parametrize("precise", [False, True])
@pytest.mark.parametrize("name", ["demo_nav3.17n", "demo.10o", "igs19362.sp3c"])
def test_direct_obstime3_checks_product_and_layout(name, precise):
    with pytest.raises(ValueError, match="expected a RINEX"):
        rp.obstime3(fixture(name), precise=precise)


def test_legacy_header_comment_can_name_the_terminator():
    text = _obs2_stream(" 19  7 19  0  0  0.0000000  0  1G01\n         1.000\n").getvalue()
    first, body = text.split("\n", 1)
    stream = StringIO(first + "\n" + _record("See END OF HEADER", "COMMENT") + body)
    assert rp.rinexheader(stream)["fields"] == ["C1"]
    assert rp.load(stream).C1.item() == 1


def _commented():
    time = "> 2019 07 19 00 00 00.0000000  0  1"
    comment = _record(time, "COMMENT")
    text = _obs3_stream(
        "> 2019 07 19 00 00 01.0000000  4  1\n"
        + comment
        + "> 2019 07 19 00 00 02.0000000  0  1\nG01         2.000\n"
    ).getvalue()
    first, body = text.split("\n", 1)
    return first + "\n" + _record("See END OF HEADER", "COMMENT") + comment + body


@pytest.mark.parametrize("precise", [False, True])
def test_quoted_epochs_do_not_enter_the_time_axis(tmp_path, monkeypatch, precise):
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 3)
    monkeypatch.setattr(_obs3_blocks, "_MARKER_CHARS", 3)
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 1)
    path = tmp_path / "comments.rnx"
    text = _commented()
    path.write_text(text)
    for source in (path, StringIO(text), OneWaySource(text)):
        axis = rp.gettime(source, precise=precise)
        np.testing.assert_array_equal(np.asarray(axis), [np.datetime64("2019-07-19T00:00:02")])
    for source in (path, StringIO(text), OneWaySource(text)):
        data = rp.load(source)
        assert data.C1C.item() == 2
        assert data.time.values[0] == np.datetime64("2019-07-19T00:00:02")


def test_quoted_epoch_in_event_does_not_hide_a_layout_change(tmp_path, monkeypatch):
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 3)
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 1)
    text = _commented().replace("  4  1\n", "  4  2\n")
    text = text.replace(
        "> 2019 07 19 00 00 02",
        _record("G    1 L1C", "SYS / # / OBS TYPES") + "> 2019 07 19 00 00 02",
    )
    path = tmp_path / "changes.rnx"
    path.write_text(text)
    for source in (path, StringIO(text)):
        with pytest.raises(ValueError, match="SYS / # / OBS TYPES"):
            rp.load(source)


def _incomplete_legacy_epoch(following):
    # The receiver listed three satellites but only sent two values.
    return _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  3G01G02G03\n        10.000\n        30.000\n" + following
    ).getvalue()


@pytest.mark.parametrize(
    "following",
    [
        "",
        " 19  7 19  0  0  1.0000000  0  1G01\n        40.000\n",
        "                            4  1\n" + _record("event", "COMMENT"),
        " 19  7 19  0  0  1.0000000  6  1G01\n        40.000\n",
    ],
)
def test_legacy_missing_measurement_does_not_shift_satellites(following, tmp_path):
    text = _incomplete_legacy_epoch(following)
    path = tmp_path / "interrupted.19o"
    path.write_text(text)
    for source in (path, StringIO(text), OneWaySource(text)):
        with pytest.raises(ValueError, match="truncated OBS2"):
            rp.load(source)
    with pytest.raises(ValueError, match="truncated OBS2"):
        rp.gettime(path)
    with pytest.raises(ValueError, match="truncated OBS2"):
        next(rp.iter_obs_chunks(path, chunk_size=1))
    with pytest.raises(ValueError, match="truncated OBS2"):
        rp.load_lazy([path], strict=True)


@pytest.mark.parametrize(
    "options",
    [
        {"use": "R"},
        {"meas": "C1"},
        {"meas": "L5"},
        {"tlim": ("2019-07-19T00:00:01", "2019-07-19T00:00:10")},
    ],
)
def test_legacy_missing_continuation_detected_in_skipped_rows(options):
    stream = _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  2G01R02\n         1.000\n         2.000\n"
        " 19  7 19  0  0  1.0000000  1  1G01\n        40.000\n        41.000\n",
        codes="C1 L1 C2 L2 C5 L5",
    )
    with pytest.raises(ValueError, match="truncated OBS2"):
        rp.load(stream, **options)


def test_legacy_requires_the_declared_satellite_list_continuations():
    satellites = "".join(f"G{i:02}" for i in range(1, 13))
    stream = _obs2_stream(
        f" 19  7 19  0  0  0.0000000  0 13{satellites}\n"
        " 19  7 19  0  0  1.0000000  0  1G01\n" + "         1.000\n" * 13
    )
    with pytest.raises(ValueError, match="truncated OBS2 satellite list"):
        rp.load(stream)


def test_explicit_blank_legacy_rows_and_unterminated_final_record_are_valid():
    stream = _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  2G01G02\n\n         2.000\n"
        " 19  7 19  0  0  1.0000000  0  1G01\n         3.000"
    )
    data = rp.load(stream)
    np.testing.assert_equal(data.C1.values, [[np.nan, 2], [3, np.nan]])


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        (" 79 12 31 23 59 59.9999999", "2079-12-31T23:59:59.999999900"),
        (" 80  1  1  0  0  0.0000001", "1980-01-01T00:00:00.000000100"),
        (" 00  2 29  5  0  1.0000002", "2000-02-29T05:00:01.000000200"),
        (" 00  2 29  5 33 12.3      ", "2000-02-29T05:33:12.300000000"),
        (" 00  2 29  6  0 12.0000000", "2000-02-29T06:00:12.000000000"),
    ],
)
def test_integer_legacy_hours_and_fractional_seconds(date, expected):
    line = date + "  1  1G01\n"
    stamp = np.datetime64(expected, "ns")
    assert parse_obs2_epoch_ns(line) == stamp.view("i8")
    assert parse_obs2_epoch(line) == stamp.astype("datetime64[us]").item()


@pytest.mark.parametrize(
    "line",
    [
        " 19  2 29  0  0  0.0000000  0  1G01",
        " 19  7 19 24  0  0.0000000  0  1G01",
        " 19  7 19  0 60  0.0000000  0  1G01",
        " 19  7 19  0  0 61.0000000  0  1G01",
        " 19  7 19  0  0  0.0000000  9  1G01",
    ],
)
def test_invalid_legacy_epoch_is_never_adjusted_to_a_different_day(line):
    with pytest.raises(ValueError):
        parse_obs2_epoch_ns(line)


def test_legacy_repeated_and_reordered_satellite_lists_with_different_clocks():
    first = ["  1", *(f"G{i:02}" for i in range(2, 13))]
    more = [f"R{i:02}" for i in range(1, 14)]
    layouts = [first, first + more, first + more[::-1], first[::-1], first + more]
    records = []
    for i, satellites in enumerate(layouts):
        epoch = f" 19  7 19  0  0 {i:2d}.0000000  0{len(satellites):3}"
        head = epoch + "".join(satellites[:12])
        records.append(head.ljust(68) + f"{i * 1e-9:12.9f}\n")
        for start in range(12, len(satellites), 12):
            records.append(" " * 32 + "".join(satellites[start : start + 12]) + "\n")
        records.extend(f"{j:14.3f}\n" for j in range(1, len(satellites) + 1))
    data = rp.load(_obs2_stream("".join(records)))
    np.testing.assert_equal(data.C1.sel(sv="G01").values, [1, 1, 1, 12, 1])
    np.testing.assert_equal(data.C1.sel(sv="R01").values, [np.nan, 13, 25, np.nan, 13])
    np.testing.assert_equal(data.receiver_clock_offset.values, [0, 1e-9, 2e-9, 3e-9, 4e-9])
