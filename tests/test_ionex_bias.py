"""IONEX DCB scope, sign, units, validity and missing labels."""

from datetime import UTC, datetime
from io import StringIO

import numpy as np
import pytest

from rinexpy.dcb import BiasIndex
from rinexpy.ionex_bias import read_ionex_dcb


def _line(value: str, label: str) -> str:
    return f"{value:<60}{label:<20}\n"


_EPOCHS = _line("  2018     7    19     0     0     0", "EPOCH OF FIRST MAP") + _line(
    "  2018     7    19    24     0     0", "EPOCH OF LAST MAP"
)
_BEGIN = _line("DIFFERENTIAL CODE BIASES", "START OF AUX DATA")
_END = _line("DIFFERENTIAL CODE BIASES", "END OF AUX DATA") + _line("", "END OF HEADER")
_SAT = "PRN / BIAS / RMS"
_RX = "STATION / BIAS / RMS"


def _product(*rows: str) -> StringIO:
    return StringIO(_EPOCHS + _BEGIN + "".join(rows) + _END)


def _reference(scope: str, pair: str) -> str:
    return _line(f"Reference observables for {scope}: {pair}", "COMMENT")


def test_code_2018200_read_only_header_and_exact_observables():
    # https://www.aiub.unibe.ch/download/CODE/2018/CODG2000.18I.Z
    header = _product(
        _reference("GPS    ", "C1W-C2W"),
        _line("   G01    -7.882     0.009", _SAT),
        _reference("ALGO 40104M002 (G)", "C1W-C2W"),
        _line("   G  ALGO 40104M002           1.796     0.039", _RX),
        _reference("ZIMM 14001M004 (G)", "C1C-C2W"),
        _line("   G  ZIMM 14001M004         -11.774     0.035", _RX),
    )
    stream = StringIO(header.getvalue() + "MAPS NEXT\n")
    rows = read_ionex_dcb(stream, default_pairs={"G": ("C1C", "C2W")})
    assert stream.readline() == "MAPS NEXT\n"
    assert len(rows) == 3
    assert rows[0]["stddev"] == 0.009
    assert rows[1]["domes"] == "40104M002"
    assert rows[1]["start"] == datetime(2018, 7, 19, tzinfo=UTC)
    assert rows[1]["end"] == datetime(2018, 7, 20, tzinfo=UTC)
    index = BiasIndex(rows)
    assert index.time_system == "UTC"
    assert index.get(prn="G01", obs1="C1W", obs2="C2W") == pytest.approx(-7.882 * 0.299792458)
    assert index.get(prn="G01", obs1="C1C", obs2="C2W") is None
    assert index.get(system="G", station="ZIMM", obs1="C1W", obs2="C2W") is None
    assert index.get(system="G", station="ZIMM", obs1="C1C", obs2="C2W") == pytest.approx(
        -11.774 * 0.299792458
    )
    stamps = np.array(
        ["2018-07-18T23:59:59", "2018-07-19", "2018-07-20", "2018-07-21"], dtype="M8[s]"
    )
    actual = index.values(stamps, system="G", station="ALGO", obs1="C1W", obs2="C2W")
    np.testing.assert_allclose(actual, np.array([np.nan, 1.796, 1.796, np.nan]) * 0.299792458)


def test_code_2024100_multi_constellation_station_with_missing_domes():
    # https://www.aiub.unibe.ch/download/CODE/2024/COD0OPSFIN_20241000000_01D_01H_GIM.INX.gz
    stream = _product(
        _reference("GPS", "C1W-C2W"),
        _reference("GALILEO", "C1X-C5X"),
        _line("   E02     1.034     0.041", _SAT),
        _line("   G01    -7.117     0.050", _SAT),
        _reference("MNLS           (G)", "C1C-C2W"),
        _line("   G  MNLS                     7.309     0.104", _RX),
        _reference("MNLS           (E)", "C1C-C5X"),
        _line("   E  MNLS                    21.888     0.107", _RX),
    )
    rows = read_ionex_dcb(stream)
    assert [(r["prn"], r["station"], r["obs1"], r["obs2"], r["value"]) for r in rows] == [
        ("E02", "", "C1X", "C5X", 1.034),
        ("G01", "", "C1W", "C2W", -7.117),
        ("G", "MNLS", "C1C", "C2W", 7.309),
        ("E", "MNLS", "C1C", "C5X", 21.888),
    ]
    assert "domes" not in rows[-1]


def test_legacy_ionex_blank_gps_unsigned_rms_and_explicit_fallback():
    inputs = [
        _line("    03-12345.678123456.789", _SAT),
        _line("   R01     0.000", _SAT),
        _line("   R  ALGO 40104M002           1.796     0.039", _RX),
    ]
    with pytest.raises(ValueError, match="default_pairs"):
        read_ionex_dcb(_product(*inputs))
    defaults = {"G": ("C1W", "C2W"), "R": ("C1P", "C2P")}
    with pytest.raises(ValueError, match="ALGO"):
        read_ionex_dcb(_product(*inputs), default_pairs=defaults)
    rows = read_ionex_dcb(
        _product(*inputs), default_pairs={**defaults, ("R", "ALGO"): ("C1C", "C2P")}
    )
    assert rows[0]["prn"] == "G03"
    assert rows[0]["value"] == -12345.678
    assert rows[0]["stddev"] == 123456.789
    assert rows[1]["value"] == 0
    assert np.isnan(rows[1]["stddev"])
    assert rows[2]["obs1"] == "C1C"


@pytest.mark.parametrize(
    "content",
    [
        _line("   G01       NaN     0.010", _SAT),
        _line("   G01     1.000    -1.000", _SAT),
        _line("   G00     1.000     0.010", _SAT),
        _reference("GPS", "L1C-C2W"),
        _reference("GPS", "C1W-C1W"),
        _reference("GPS", "C1C-C2W"),
        _reference("ALGO 40104M002 (G)", "C1W-C2W")
        + _line("   G  ALGO 40104M003           1.796     0.039", _RX),
        _BEGIN,
    ],
)
def test_malformed_bias_records(content):
    with pytest.raises(ValueError):
        read_ionex_dcb(_product(_reference("GPS", "C1W-C2W"), content))


def test_unrelated_aux_data_and_truncation():
    unrelated = (
        _line("OTHER", "START OF AUX DATA")
        + _line("ignored", _SAT)
        + _line("OTHER", "END OF AUX DATA")
        + _line("", "END OF HEADER")
    )
    assert read_ionex_dcb(StringIO(unrelated)) == []
    with pytest.raises(ValueError, match="END OF HEADER"):
        read_ionex_dcb(StringIO(_EPOCHS + _BEGIN))
    with pytest.raises(ValueError, match="END OF AUX DATA"):
        read_ionex_dcb(StringIO(_BEGIN + _line("", "END OF HEADER")))
    with pytest.raises(ValueError, match="outside auxiliary"):
        read_ionex_dcb(StringIO(_line("   G01     1.000", _SAT) + _line("", "END OF HEADER")))
    with pytest.raises(ValueError, match="first and last"):
        read_ionex_dcb(
            StringIO(_BEGIN + _reference("GPS", "C1W-C2W") + _line("   G01     1.000", _SAT) + _END)
        )
