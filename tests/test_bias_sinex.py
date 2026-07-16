"""Bias-SINEX 1.00 §4.8 column layout plus older token-separated variants."""

from __future__ import annotations

import bz2
import gzip
import math
import zipfile
from datetime import UTC, datetime
from io import StringIO

import pytest

from rinexpy.dcb import read_bsx


def _row(
    kind="OSB",
    svn="G061",
    prn="G02",
    station="",
    obs1="C1C",
    obs2="",
    start="2024:100:00000",
    end="2024:101:00000",
    unit="ns",
    bias="-9.9628",
    sigma="0.0062",
    slope="",
    slope_sigma="",
):
    return (
        f" {kind:4} {svn:4} {prn:3} {station:9} {obs1:4} {obs2:4} {start:14} {end:14} "
        f"{unit:4} {bias:>21} {sigma:>11} {slope:>21} {slope_sigma:>11}"
    ).rstrip()


def _product(*rows):
    return (
        "%=BIA 1.00 COD\n+BIAS/DESCRIPTION\n TIME_SYSTEM                             G  \n"
        "-BIAS/DESCRIPTION\n+BIAS/SOLUTION\n*BIAS SVN_ PRN STATION__ OBS1 OBS2\n"
        + "\n".join(rows)
        + "\n-BIAS/SOLUTION\n%ENDBIA\n"
    )


def test_preserves_satellite_station_combined_and_system_scopes():
    # G02 is the first OSB in CODE MGEX's COD0MGXFIN 2024/100 product.
    stream = StringIO(
        _product(
            _row(),
            _row("DSB", "G", "G", "ABMF", "C1W", "C2W"),
            _row("ISB", "R730", "R01", "ABMF00GLP", "C1P", "C2P"),
            _row("DSB", "G", "G", "", "C1C", "C1W"),
        )
        + _product(_row(obs1="L1C", unit="cyc", sigma="", slope="-1.5D-6", slope_sigma="1d-9"))
    )
    rows = read_bsx(stream)
    assert not stream.closed
    assert [(r["prn"], r["station"], r["obs1"], r["obs2"]) for r in rows] == [
        ("G02", "", "C1C", ""),
        ("G", "ABMF", "C1W", "C2W"),
        ("R01", "ABMF00GLP", "C1P", "C2P"),
        ("G", "", "C1C", "C1W"),
        ("G02", "", "L1C", ""),
    ]
    assert rows[0]["value"] == -9.9628
    assert rows[0]["stddev"] == 0.0062
    assert rows[0]["start"] == datetime(2024, 4, 9, tzinfo=UTC)
    assert rows[0]["end"] == datetime(2024, 4, 10, tzinfo=UTC)
    assert all(row["time_system"] == "G" for row in rows)
    assert rows[-1]["unit"] == "cyc"
    assert math.isnan(rows[-1]["stddev"])
    assert rows[-1]["slope"] == -1.5e-6
    assert rows[-1]["slope_stddev"] == 1e-9


@pytest.mark.parametrize("kind", ["gzip", "bzip2", "zip", "lzw"])
def test_reads_compressed_bias_products_without_relying_on_extension(tmp_path, kind):
    payload = _product(_row()).encode("ascii")
    path = tmp_path / "day.bia"
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("solution.bsx", payload)
    elif kind == "lzw":
        path.write_bytes(pytest.importorskip("ncompress").compress(payload))
    else:
        path.write_bytes((bz2 if kind == "bzip2" else gzip).compress(payload))
    assert read_bsx(path) == read_bsx(StringIO(payload.decode()))


def test_unaligned_legacy_layout_and_open_intervals():
    text = _product(
        "OSB G02 C1C 24:100:00000 24:100:86400 ns -9.9628",
        "OSB G061 G02 C1W 0000:000:00000 2024:100:00000 ns 1.25d0 0.3",
        "DSB G G ABMF C1C C1W 2024:100:00000 0000:000:00000 ns 2.0D+00",
        "OSB   ---- --- ALGO L1C ---- 24:100:00000 24:101:00000 m 0.234",
        "DSB R731 R01 C1P C2P 2024:366:86399 2025:001:00000 ns -3",
    )
    rows = read_bsx(StringIO(text))
    assert [r["value"] for r in rows] == [-9.9628, 1.25, 2.0, 0.234, -3]
    assert rows[0]["prn"] == "G02" and math.isnan(rows[0]["stddev"])
    assert rows[0]["end"] == datetime(2024, 4, 10, tzinfo=UTC)
    assert rows[1]["start"] is None and rows[2]["end"] is None
    assert rows[2]["station"] == "ABMF" and rows[3]["station"] == "ALGO"
    assert rows[4]["obs2"] == "C2P" and rows[4]["station"] == ""


def test_bad_rows_do_not_shift_or_relabel_bias_types(caplog):
    data = _product(
        _row(start="2023:366:00000"),
        _row(end="2024:100:86401"),
        _row(obs1=""),
        _row(bias="nan"),
        _row(kind="DSB"),
        _row(kind="OSB", obs2="C2W"),
        "OSB G05 ----",
        _row(end="2024:099:00000"),
        _row(sigma=""),
    )
    records = read_bsx(StringIO(data))
    assert len(records) == 1
    assert records[0]["value"] == -9.9628
    assert math.isnan(records[0]["stddev"])
    assert "Skipped 8 malformed" in caplog.text
