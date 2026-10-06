"""RINEX MET date widths, units and continuation records."""

from __future__ import annotations

import gzip
import io
from datetime import timedelta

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


def _extra(content, label):
    return f"{content:60}{label}\n"


def test_weather_units_and_sensor_positions_follow_codes():
    extra = _extra(f"{'Humidity Co':20}{'Model H':20}{'':6}{2.0:7.1f}    HR", "SENSOR MOD/TYPE/ACC")
    extra += _extra(
        f"{'Barometer Co':20}{'Model P':20}{'':6}{0.1:7.1f}    PR", "SENSOR MOD/TYPE/ACC"
    )
    xyz = (-4052051.767, 4212836.215, -2545106.027)
    extra += _extra("".join(f"{v:14.4f}" for v in (*xyz, 2.4)) + " PR", "SENSOR POS XYZ/H")
    extra += _extra(f"{0.0:14.4f}" * 3 + f"{655.5:14.4f} HR", "SENSOR POS XYZ/H")
    extra += _extra(f"{'':42}{0.0:14.4f} TD", "SENSOR POS XYZ/H")
    text = _header(4.02, _ALL, extra)
    text += " 2024 02 29 12 00 00" + _fields(981, 27, 62, 270, 2212, 2482, 190, 4) + "\n"
    text += "    " + _fields(3, 0)
    data = load_met(io.StringIO(text))
    assert data.PR.attrs["sensor_model"] == "Barometer Co"
    assert data.PR.attrs["sensor_type"] == "Model P"
    assert data.PR.attrs["sensor_accuracy"] == 0.1
    assert data.PR.attrs["sensor_position_ecef_m"] == pytest.approx(xyz)
    assert data.PR.attrs["sensor_height_m"] == 2.4
    assert data.TD.attrs["sensor_height_m"] == 0
    assert "sensor_position_ecef_m" not in data.TD.attrs
    assert data.HR.attrs["sensor_accuracy"] == 2.0
    assert data.HR.attrs["sensor_height_m"] == 655.5
    assert "sensor_position_ecef_m" not in data.HR.attrs
    assert [data[k].attrs["units"] for k in _ALL] == [
        "hPa",
        "degC",
        "%",
        "mm",
        "mm",
        "mm",
        "degree",
        "m/s",
        "0.1 mm",
        "1",
    ]
    assert data.RI.item() == 3  # three tenths of a millimetre


def test_metadata_provenance_and_sensor_without_accuracy():
    extra = _extra(f"{'PROGRAM':20}{'AGENCY':20}20240301 115959 UTC", "PGM / RUN BY / DATE")
    extra += _extra("https://doi.org/10.example/station", "DOI")
    extra += _extra("First line", "LICENSE OF USE")
    extra += _extra("Second line", "LICENSE OF USE")
    extra += _extra("https://example.com/log", "STATION INFORMATION")
    extra += _extra(f"{'Sensor':20}{'No accuracy':20}{'':17}TD", "SENSOR MOD/TYPE/ACC")
    data = load_met(io.StringIO(_header(4.02, extra=extra)))
    assert data.attrs["program"] == "PROGRAM"
    assert data.attrs["agency"] == "AGENCY"
    assert data.attrs["creation_date"] == "20240301 115959 UTC"
    assert data.attrs["doi"] == "https://doi.org/10.example/station"
    assert data.attrs["license_of_use"] == "First line\nSecond line"
    assert data.attrs["station_information"] == "https://example.com/log"
    assert "sensor_accuracy" not in data.TD.attrs
    assert data.TD.attrs["sensor_type"] == "No accuracy"


def _sequence():
    rows = []
    for second in (0, 5, 10, 20, 30, 50):
        rows.append(
            f" 2024 02 29 12 00 {second:02d}"
            + _fields(980, -2, 15 + second, 90, 2100, 2190, 240, 4)
        )
        rows.append("    " + _fields(second, 0))
    return _header(4.02, _ALL) + "\n".join(rows)


def test_select_window_columns_and_interval_without_losing_continuations():
    window = ("2024-02-29T12:00:00.000000000001", "2024-02-29T13:00:30+01:00")
    ds = load_met(io.StringIO(_sequence()), tlim=window, meas=["RI", "H"], interval=10)
    assert ds.attrs["obs_codes"] == ["HR", "RI", "HI"]
    assert list(ds.data_vars) == ["HR", "RI", "HI"]
    np.testing.assert_array_equal(ds.RI.values, [5, 20, 30])
    np.testing.assert_array_equal(ds.HR.values, [20, 35, 45])
    assert ds.sizes["time"] == 3
    single = load_met(io.StringIO(_sequence()), tlim=(window[1], window[1]), meas="PR")
    assert single.PR.item() == 980


def test_unmatched_measurements_and_empty_time_axis():
    ds = load_met(io.StringIO(_sequence()), meas="XX")
    assert not ds.data_vars and ds.attrs["obs_codes"] == [] and ds.sizes["time"] == 6
    ds = load_met(io.StringIO(_sequence()), tlim=("2024-03-01", "2024-03-02"), meas="PR")
    assert list(ds.data_vars) == ["PR"] and ds.PR.size == 0


def test_met_timedelta_and_invalid_options():
    text = _sequence()
    data = load_met(io.StringIO(text), interval=timedelta(seconds=15))
    np.testing.assert_array_equal(data.RI.values, [0, 20, 50])
    for step in (-1, timedelta(seconds=-1)):
        with pytest.raises(ValueError, match="non-negative"):
            load_met(io.StringIO(text), interval=step)
    with pytest.raises(ValueError, match="stop time"):
        load_met(io.StringIO(text), tlim=("2024-02-02", "2024-01-01"))
