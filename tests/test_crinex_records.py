"""Check differential receiver clocks, empty satellite rows and event records."""

from __future__ import annotations

from io import StringIO
from math import comb

import numpy as np
import pytest

import rinexpy as rp
from rinexpy import _native
from rinexpy.crinex import crx2rnx

from .conftest import fixture


@pytest.fixture(autouse=True, params=["auto", "python"])
def decoder(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(_native, "CrinexSVDecoder", None)
        monkeypatch.setattr(_native, "TextDiffState", None)
        monkeypatch.setattr(_native, "CrinexChannel", None)


def compact3(body: str) -> str:
    return (
        "3.0                 COMPACT RINEX FORMAT                    CRINEX VERS   / TYPE\n"
        f"{'test':60s}CRINEX PROG / DATE\n"
        "     3.05           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'G    1 C1C':60s}SYS / # / OBS TYPES\n"
        "  2019     7    19     0     0    0.0000000     GPS         TIME OF FIRST OBS\n"
        f"{'':60s}END OF HEADER\n" + body
    )


def test_receiver_clock_and_measurement_differences_are_independent():
    encoded = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n3&-2\n3&1000 &7\n"
        "                    1\n3\n100\n"
        "                    2\n2\n20\n"
        "                    3\n-1\n1\n"
        "                    4\n\n0\n"
        "                    5\n3&0\n0\n"
    )
    actual = rp.load(StringIO(encoded), useindicators=True)
    np.testing.assert_equal(actual.attrs["time_offset"], [-2e-12, 1e-12, 6e-12, 12e-12, np.nan, 0])
    np.testing.assert_equal(actual.C1C.values[:, 0], [1, 1.1, 1.22, 1.361, 1.523, 1.706])
    assert actual.C1Cssi.values[:, 0].tolist() == [7] * 6


def test_empty_observation_is_not_a_missing_line():
    encoded = compact3(
        "> 2019 07 19 00 00 00.0000000  0  2      G01G02\n\n\n3&1000 &7\n"
        "                    1\n\n3&1000 &5\n1000\n"
    )
    actual = rp.load(StringIO(encoded), useindicators=True)
    np.testing.assert_equal(actual.C1C.values, [[np.nan, 1], [1, 2]])
    np.testing.assert_equal(actual.C1Cssi.values, [[np.nan, 7], [5, 7]])


def _gap_indicators():
    return compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 12\n"
        "                    1\n\n\n"
        "                    2\n\n  3\n"
        "                    3\n\n &4\n"
        "                    4\n\n &&\n"
        "                    5\n\n3&1200\n"
    )


def test_crinex3_indicators_survive_and_change_during_numeric_gaps():
    encoded = _gap_indicators()
    expanded = crx2rnx(encoded)
    assert expanded.splitlines()[-11::2] == [
        "G01         1.00012",
        "G01              12",
        "G01              13",
        "G01               4",
        "G01",
        "G01         1.200",
    ]
    data = rp.load(StringIO(encoded), useindicators=True)
    np.testing.assert_equal(data.C1C.values[:, 0], [1, np.nan, np.nan, np.nan, np.nan, 1.2])
    np.testing.assert_equal(data.C1Clli.values[:, 0], [1, 1, 1, np.nan, np.nan, np.nan])
    np.testing.assert_equal(data.C1Cssi.values[:, 0], [2, 2, 3, 4, np.nan, np.nan])
    decimated = rp.load(StringIO(encoded), useindicators=True, interval=3)
    np.testing.assert_equal(decimated.C1Cssi.values[:, 0], [2, 4])


def test_crinex3_gap_indicators_match_reference_tool():
    hatanaka = pytest.importorskip("hatanaka")
    encoded = _gap_indicators()
    assert hatanaka.crx2rnx(encoded) == crx2rnx(encoded)


def test_older_wheels_cannot_hide_gap_indicators(monkeypatch):
    class OldDecoder:
        validated_fields = True
        decode_values = None

        def __init__(self, *args):
            pytest.fail("old native decoder cannot preserve gap indicators")

    monkeypatch.setattr(_native, "CrinexSVDecoder", OldDecoder)
    encoded = compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n\n 07\n")
    assert crx2rnx(encoded).splitlines()[-1] == "G01              07"
    actual = rp.load(StringIO(encoded), useindicators=True)
    assert np.isnan(actual.C1C.item())
    assert actual.C1Clli.item() == 0 and actual.C1Cssi.item() == 7


def test_repeated_epoch_and_optional_records_preserve_state():
    encoded = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 &7\n"
        "&reserved optional record\n"
        "\n\n1000\n"
        "> 2019 07 19 00 00 01.0000000  4  1\n"
        f"{'equipment reset':60s}COMMENT\n"
        "> 2019 07 19 00 00 02.0000000  0  1      G01\n\n3&4000 &&\n"
    )
    actual = rp.load(StringIO(encoded), useindicators=True)
    np.testing.assert_equal(actual.C1C.values[:, 0], [1, 2, 4])
    np.testing.assert_equal(actual.C1Cssi.values[:, 0], [7, 7, np.nan])
    assert "equipment reset" in crx2rnx(encoded)


@pytest.mark.parametrize(
    ("name", "offset"), [("demo.10o", -0.12345), ("obs3.01gage.10o", -0.123456789012)]
)
def test_real_multisystem_clock_roundtrip(name, offset):
    hatanaka = pytest.importorskip("hatanaka")
    lines = fixture(name).read_text().splitlines()
    # RNXCMP requires the optional clock in exactly F12.9 or F15.12.
    # Normalize the padding of the receiver-provided fields for compression.
    for i, line in enumerate(lines):
        if line.startswith(" 10 "):
            lines[i] = line[:68] + f"{float(line[68:]):12.9f}"
        elif line.startswith("> "):
            lines[i] = line[:32] + f"{int(line[32:35]):3d}      {float(line[40:]):15.12f}"
    encoded = hatanaka.rnx2crx("\n".join(lines) + "\n")
    expected = hatanaka.crx2rnx(encoded)
    assert crx2rnx(encoded) == expected
    actual = rp.load(StringIO(encoded), useindicators=True)
    assert actual.attrs["time_offset"] == [offset] * 2
    assert actual.equals(rp.load(StringIO(expected), useindicators=True))


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("> 2019 07 19 00 00 00.0000000  0  1      G01\n", "receiver clock"),
        ("> 2019 07 19 00 00 00.0000000  0  1      G01\n\n", "observation"),
        ("> 2019 07 19 00 00 00.0000000  0  1      G01\n42\n", "uninitialized"),
        ("> 2019 07 19 00 00 00.0000000  0  2      G01\n", "satellite list"),
        ("> 2019 07 19 00 00 00.0000000  0  1      E01\n", "signal layout"),
        ("> 2019 07 19 00 00 00.0000000  4  1\n", "event"),
    ],
)
def test_crinex_bad_epoch_is_not_silently_reassigned(body, message):
    with pytest.raises(ValueError, match=message):
        crx2rnx(compact3(body))


@pytest.mark.parametrize("name", ["P43300USA_R_20190012056_17M_15S_MO.crx", "york0440.15d"])
def test_signal_differences_and_flags_match_real_data(name):
    hatanaka = pytest.importorskip("hatanaka")
    raw = fixture(name).read_text()
    assert crx2rnx(raw) == hatanaka.crx2rnx(raw)


def test_missing_numeric_channel_expires_legacy_flags():
    encoded = (
        "1.0                 COMPACT RINEX FORMAT                    CRINEX VERS   / TYPE\n"
        f"{'test':60s}CRINEX PROG / DATE\n"
        "     2.11           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'     2    C1    L1':60s}# / TYPES OF OBSERV\n"
        f"{'':60s}END OF HEADER\n"
        "&19  7 19  0  0  0.0000000  0  1G01\n\n3&12345 3&-12  715\n"
        "                 1\n\n5\n"
        "                 2\n\n0 3&1234\n"
    )
    actual = rp.load(StringIO(encoded), useindicators=True)
    np.testing.assert_equal(actual.C1.values[:, 0], [12.345, 12.35, 12.355])
    np.testing.assert_equal(actual.L1.values[:, 0], [-0.012, np.nan, 1.234])
    np.testing.assert_equal(actual.L1lli.values[:, 0], [1, np.nan, np.nan])
    np.testing.assert_equal(actual.C1ssi.values[:, 0], [7, 7, 7])


def test_subunit_decimals_and_full_width_values():
    encoded = compact3(
        "> 2019 07 19 00 00 00.0000000  0  5      G01G02G03G04G05\n"
        "3&-1\n3&0\n3&-2\n3&9\n3&-999999999999\n3&9999999999999\n"
    )
    epoch, *rows = crx2rnx(encoded).splitlines()[-6:]
    assert epoch[41:] == " -.000000000001"
    expected = [".000", "-.002", ".009", "-999999999.999", "9999999999.999"]
    assert [row[3:] for row in rows] == [value.rjust(14) for value in expected]


def test_clock_that_overflows_rinex_width_is_not_truncated():
    encoded = compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n3&100000000000000\n3&0\n")
    with pytest.raises(ValueError, match=r"F15\.12 width"):
        crx2rnx(encoded)


def test_mixed_orders_and_ramp_up_after_a_differencing_reset():
    # Each satellite uses a different difference order, including order
    # zero. Reinitialize all eight series on a differential epoch.
    body = []
    expected = []
    for i in range(20):
        header = (
            "> 2019 07 19 00 00 00.0000000  0  8      " + "".join(f"G{s:02d}" for s in range(1, 9))
            if i == 0
            else f"{i:21d}"
        )
        body.extend([header, ""])
        value = 2_345_678_901 + (-1) ** i * (i**3 + i)
        expected.append(value)
        for order in range(8):
            k = min(i % 10, order)
            delta = sum((-1) ** j * comb(k, j) * expected[i - j] for j in range(k + 1))
            body.append(f"{order}&{delta}" if i % 10 == 0 else str(delta))
    data = rp.load(StringIO(compact3("\n".join(body) + "\n")))
    values = np.repeat(np.array(expected)[:, None] / 1000, 8, axis=1)
    np.testing.assert_equal(data.C1C.values, values)
