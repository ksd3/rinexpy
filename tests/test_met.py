"""RINEX MET date widths, units and continuation records."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pytest

from rinexpy import load_met

_ALL = ("PR", "TD", "HR", "ZW", "ZD", "ZT", "WD", "WS", "RI", "HI")


def _header(version=3.05, codes=_ALL[:3], extra=""):
    records = [
        f"{version:9.2f}{'':11}{'METEOROLOGICAL DATA':40}RINEX VERSION / TYPE",
        f"{'SITE':60}MARKER NAME",
        f"{'00001M001':60}MARKER NUMBER",
    ]
    for i in range(0, len(codes), 9):
        count = " " * 6 if i else f"{len(codes):6}"
        fields = "".join(f"{code:>6}" for code in codes[i : i + 9])
        records.append(f"{count + fields:60}# / TYPES OF OBSERV")
    return "\n".join(records) + "\n" + extra + f"{'':60}END OF HEADER\n"


def _fields(*values):
    return "".join(" " * 7 if value is None else f"{value:7.1f}" for value in values)


def test_two_and_four_digit_epochs(tmp_path):
    legacy = _header(2.11) + " 18  7 19  0  1 30" + _fields(984.3, -2.6, 55.2) + "\n"
    modern = " 2018 07 19 00 01 30" + _fields(984.3, -2.6, 55.2)
    source = tmp_path / "SITE00AAA_R_20182000000_01D_05M_MM.rnx.gz"
    source.write_bytes(gzip.compress((_header() + modern + "\r\n").encode()))
    stream = io.StringIO(legacy)
    for version, ds in [(2.11, load_met(stream)), (3.05, load_met(source))]:
        assert ds.sizes == {"time": 1}
        assert ds.time.values[0] == np.datetime64("2018-07-19T00:01:30")
        assert ds.PR.item() == 984.3
        assert ds.TD.item() == -2.6
        assert ds.HR.item() == 55.2
        assert ds.attrs["marker_name"] == "SITE"
        assert ds.attrs["marker_number"] == "00001M001"
        assert ds.attrs["rinex_version"] == version
        assert ds.attrs["time_system"] == "GPS"
        assert ds.attrs["obs_codes"] == ["PR", "TD", "HR"]
    assert not stream.closed


def test_met2_year_pivot_and_empty_fields():
    text = _header(2.0) + " 80  1  1  0  0  0" + _fields(1000.1, None, 56)
    text += "\n 79 12 31 23 59 59" + _fields(1001.3)
    data = load_met(io.StringIO(text))
    np.testing.assert_array_equal(
        data.time, np.array(["1980-01-01", "2079-12-31T23:59:59"], dtype="datetime64[ns]")
    )
    np.testing.assert_allclose(data.TD, [np.nan, np.nan])
    np.testing.assert_allclose(data.HR, [56, np.nan])


def test_full_width_adjacent_sentinels():
    # As in the ALIC archive, the missing wind flag touches the last
    # character of the valid humidity reading.
    text = _header(2.11, ["PR", "TD", "HR", "WS", "WD", "RI", "HI"])
    text += " 18  7 19  0  0  0  950.3   17.0   16.9-9999.9 -999.9    0.0       \n"
    ds = load_met(io.StringIO(text))
    assert ds.HR.item() == 16.9
    assert ds.RI.item() == 0.0
    assert np.isnan([ds.WS.item(), ds.WD.item(), ds.HI.item()]).all()
    raw = load_met(io.StringIO(text), mask_missing=False)
    assert raw.WS.item() == -9999.9 and raw.WD.item() == -999.9


@pytest.mark.parametrize("version", [2.11, 3.05, 4.02])
def test_header_and_data_continuations(version):
    year = " 24" if version < 3 else " 2024"
    text = _header(version, _ALL)
    text += year + "  2 29 12  0  0" + _fields(1002, -3, 84, None, 2100, 2180) + "\n"
    text += "    " + _fields(5, 1) + "\n"
    text += year + "  2 29 12  0 30" + _fields(1001, -4, 82, 63, 2100, 2163, 270, 2) + "\n"
    text += "    " + _fields(None, 0) + "\n"
    data = load_met(io.StringIO(text))
    assert tuple(data.data_vars) == _ALL
    np.testing.assert_allclose(data.WD, [np.nan, 270])
    np.testing.assert_allclose(data.WS, [np.nan, 2])
    np.testing.assert_allclose(data.RI, [5, np.nan])
    np.testing.assert_allclose(data.HI, [1, 0])
    # Some software emits the ten fields on one long line.
    flat = _header(version, _ALL) + year + "  2 29 12  0  0" + _fields(*range(10))
    assert load_met(io.StringIO(flat)).HI.item() == 9


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("", "END OF HEADER"),
        (_header().replace("METEOROLOGICAL", "OBSERVATION   "), "meteorological"),
        (_header(codes=["PR", "PR"]), "observation type"),
        (_header().replace("     3    PR", "     4    PR"), "observation type"),
        (_header() + " 2021 02 29 00 00 00\n", "epoch"),
        (_header() + " 2021 01 01 00 00 60\n", "epoch"),
        (_header(2.11) + " 2018 07 19 00 00 00\n", "epoch"),
        (_header() + " 2300 01 01 00 00 00\n", "epoch"),
        (_header(codes=_ALL) + " 2020 01 01 00 00 00\n", "continuation"),
        (_header(codes=_ALL) + " 2020 01 01 00 00 00\n 2020 01 01 00 00 30\n", "continuation"),
    ],
)
def test_malformed_records_do_not_silently_disappear(text, why):
    with pytest.raises(ValueError, match=why):
        load_met(io.StringIO(text))
