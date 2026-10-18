"""The Hatanaka revision and the embedded RINEX revision are independent."""

from __future__ import annotations

import gzip
from io import StringIO

import pytest

import rinexpy as rp
from rinexpy.headers import obsheader2, obsheader3

from .conftest import fixture
from .test_crinex_31 import _STAMP
from .test_crinex_records import compact3
from .test_crinex_stream import OneWaySource


@pytest.mark.parametrize(
    ("name", "reader", "outer", "version", "system"),
    [
        ("york0440.15d", obsheader2, 1.0, 2.11, "G"),
        ("P43300USA_R_20190012056_17M_15S_MO.crx", obsheader3, 3.0, 3.03, "M"),
    ],
)
def test_compact_wrapper_is_distinct_from_observation_header(name, reader, outer, version, system):
    path = fixture(name)
    info = rp.rinexinfo(path)
    assert info["filetype"] == "C" and info["version"] == outer
    for hdr in (reader(path), rp.rinexheader(path), rp.rinexheader(OneWaySource(path.read_text()))):
        assert hdr["crinex_version"] == outer
        assert hdr["version"] == version
        assert hdr["systems"] == system
        assert hdr["filetype"] == "O" and hdr["rinextype"] == "obs"
        assert hdr["CRINEX PROG / DATE"].startswith("RNX2CRX")
        assert hdr["RINEX VERSION / TYPE"].strip().startswith(str(version))
    assert rp.load(path).attrs["version"] == version


def test_read_compact31_header_without_decoding_observations(tmp_path):
    path = tmp_path / "station.crx.gz"
    header = _STAMP.split(">", 1)[0]
    path.write_bytes(gzip.compress((header + "> broken observation\n").encode("ascii")))
    assert rp.rinexinfo(path)["version"] == 3.1
    hdr = rp.rinexheader(path)
    assert hdr["crinex_version"] == 3.1
    assert hdr["version"] == 4.02
    assert hdr["systems"] == "G" and hdr["fields"] == {"G": ["C1C"]}
    assert "crinex_version" not in rp.rinexheader(StringIO("".join(header.splitlines(True)[2:])))


def test_compact_header_keeps_302_signal_interpretation():
    text = (
        compact3("")
        .replace("3.05", "3.02")
        .replace("DATA    G", "DATA    C")
        .replace("G    1 C1C", "C    1 C1I")
    )
    hdr = rp.rinexheader(StringIO(text))
    assert hdr["version"] == 3.02 and hdr["crinex_version"] == 3
    assert hdr["fields"]["C"] == ["C1I"] and hdr["systems"] == "C"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("RINEX VERSION / TYPE", "COMMENT", "lacks RINEX VERSION / TYPE"),
        ("3.05", "2.11", "expected a RINEX 3/4 observation"),
        ("OBSERVATION DATA", "NAVIGATION DATA ", "expected a RINEX 3/4 observation"),
    ],
)
def test_reject_incompatible_or_missing_underlying_header(old, new, message):
    with pytest.raises(ValueError, match=message):
        rp.rinexheader(StringIO(compact3("").replace(old, new)))
