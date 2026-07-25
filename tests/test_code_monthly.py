"""Legacy Bernese DCB products with GPS and GLONASS station rows."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime
from io import StringIO

import pytest

from rinexpy.dcb import C_M_PER_S, BiasIndex, read_code_dcb

_MONTHLY = """\
CODE'S MONTHLY GNSS P1-C1 DCB SOLUTION, YEAR 2024, MONTH 04      08-MAY-24 08:27
--------------------------------------------------------------------------------

DIFFERENTIAL (P1-C1) CODE BIASES FOR SATELLITES AND RECEIVERS:

PRN / STATION NAME        VALUE (NS)  RMS (NS)
***   ****************    *****.***   *****.***
G01                           1.000       0.001
R01                          -1.000       0.010
G     ABMF 97103M001         -1.605       0.004
R     ABMF 97103M001          0.506       0.005
G     ALGO                    0.004       0.001
"""


def test_constellation_specific_receivers_and_observables():
    stream = StringIO(_MONTHLY)
    rows = read_code_dcb(stream)
    assert len(rows) == 5 and not stream.closed
    assert rows[0]["start"] == datetime(2024, 4, 1, tzinfo=UTC)
    assert rows[1]["end"] == datetime(2024, 4, 30, 23, 59, 59, 999999, tzinfo=UTC)
    assert rows[2]["station"] == "ABMF" and rows[2]["domes"] == "97103M001"
    assert rows[2]["stddev"] == 0.004
    assert "domes" not in rows[4]
    idx = BiasIndex(rows)
    assert idx.get(prn="R01", obs1="C1P", obs2="C1C") == pytest.approx(-C_M_PER_S * 1e-9)
    assert idx.get(prn="R01", obs1="C1W", obs2="C1C") is None
    assert idx.get(station="ABMF", system="G", obs1="C1W", obs2="C1C") == pytest.approx(
        -1.605 * C_M_PER_S * 1e-9
    )
    assert idx.get(station="ABMF", system="R", obs1="C1P", obs2="C1C") == pytest.approx(
        0.506 * C_M_PER_S * 1e-9
    )


def test_monthly_lzw_and_filename_precedence(tmp_path):
    payload = _MONTHLY.encode()
    path = tmp_path / "P1C11506_RINEX.DCB.Z"
    path.write_bytes(pytest.importorskip("ncompress").compress(payload))
    rows = read_code_dcb(path)
    assert len(rows) == 5
    assert rows[0]["start"] == datetime(2015, 6, 1, tzinfo=UTC)
    assert read_code_dcb(path, year=2016)[0]["start"] == datetime(2016, 6, 1, tzinfo=UTC)


def test_two_digit_header_month_and_compression_signature(tmp_path):
    text = """\
CODE'S MONTHLY GNSS P1-P2 DCB SOLUTION, YEAR-MONTH 10-01         05-FEB-10 20:11
R01                          -5.383       0.375
R02                           bad          0.01
"""
    path = tmp_path / "renamed"
    path.write_bytes(gzip.compress(text.encode()))
    rows = read_code_dcb(path)
    assert len(rows) == 1
    assert rows[0]["start"] == datetime(2010, 1, 1, tzinfo=UTC)
    assert rows[0]["value"] == -5.383
    assert rows[0]["obs1"] == "C1P" and rows[0]["obs2"] == "C2P"
