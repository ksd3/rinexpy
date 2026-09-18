"""Precision and event boundaries when writing Compact RINEX 3.1."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.crinex import _encode_crinex31, crx2rnx

from .test_crinex_31 import _STAMP
from .test_crinex_records import compact3


@pytest.mark.parametrize("version", [3, 4])
def test_compact_writer_round_trips_digits_on_blank_observations(tmp_path, version):
    pytest.importorskip("hatanaka")
    source = StringIO(
        "     3.05           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'G    2 C1C L1C':60s}SYS / # / OBS TYPES\n"
        f"{'':60s}END OF HEADER\n"
        "> 2019 07 19 00 00 00.0000000  0  1\n"
        "G01              4       3333.55515\n"
        "> 2019 07 19 00 00 01.0000000  0  1\n"
        "G01              07              12\n"
        "> 2019 07 19 00 00 02.0000000  0  1\n"
        "G01       123.000 6              03\n"
    )
    original = rp.load(source, useindicators=True)
    assert np.isnan(original.L1C.values[1, 0]) and original.L1Clli.values[1, 0] == 1
    output = rp.to_rinex_obs(original, tmp_path / "site.crx.gz", version=version)
    xr.testing.assert_equal(rp.load(output, useindicators=True), original)


@pytest.mark.parametrize("suffix", [".crx", ".crx.gz", ".crx.bz2", ".crx.zip"])
def test_write_compact31_differential_digits_and_clocks(tmp_path, suffix):
    pytest.importorskip("hatanaka")
    data = rp.load(StringIO(_STAMP), useindicators=True)
    out = rp.to_rinex_obs(data, tmp_path / f"station{suffix}")
    assert rp.rinexinfo(out)["version"] == 3.1
    with rp.opener(out, header=True) as stream:
        raw = stream.read()
    # Every block in this single-satellite sample has one epoch header,
    # one clock line, then one measurement. RNXCMP 4.2.0's five-digit
    # differences include leading and internal spaces.
    body = raw.split("END OF HEADER", 1)[1].splitlines()[1:]
    suffixes = [line.partition(" ")[2] for line in body[1::3]]
    assert suffixes == ["00001", "   1", "", "129 3", "", "", "", "00000", "99999", " 87 8", "  6"]
    xr.testing.assert_equal(rp.load(out, useindicators=True), data)
    xr.testing.assert_identical(
        rp.gettime(out, precise=True), rp.gettime(StringIO(_STAMP), precise=True)
    )


def test_write_compact31_repeats_and_zeros_after_partial_epochs(tmp_path):
    pytest.importorskip("hatanaka")
    base = np.datetime64("2019-07-19T00:00:00", "ns")
    times = base + np.arange(6) * np.timedelta64(1, "s") + np.array([0, 45, 34, 0, 3, 0])
    data = xr.Dataset(
        {
            "C1C": (
                ("time", "sv"),
                [[1, np.nan], [2, 3], [np.nan, np.nan], [4, 5], [6, 7], [8, 9]],
            ),
        },
        coords={
            "sv": ["G01", "G02"],
            "time": times,
            "receiver_clock_offset": ("time", [np.nan, -2e-12, 3e-12, np.nan, 4e-12, 0.0]),
            "epoch_flag": ("time", [0, 1, 0, 0, 1, 0]),
        },
    )
    out = rp.to_rinex_obs(data, tmp_path / "site.crx", version=4)
    expected = rp.to_rinex_obs(data, tmp_path / "site.rnx", version=4)
    actual = rp.load(out)
    xr.testing.assert_equal(actual, rp.load(expected))
    np.testing.assert_equal(actual.time.values, times[[0, 1, 3, 4, 5]])
    np.testing.assert_equal(actual.epoch_flag.values, [0, 1, 0, 1, 0])
    with rp.opener(out) as stream:
        stamps = [line.rstrip()[57:62] for line in stream if line.startswith(">")]
    assert stamps == ["", "45000", "00000", "03000", "00000"]


def test_write_compact31_separate_epochs_within_a_nanosecond(tmp_path):
    pytest.importorskip("hatanaka")
    stamp = np.datetime64("2019-07-19T00:00:00.000000112", "ns")
    data = xr.Dataset(
        {"C1C": (("time", "sv"), [[1.0], [2.0], [3.0]])},
        coords={"sv": ["G01"], "time": [stamp] * 3, "time_residual_ps": ("time", [345, 346, 347])},
    )
    out = rp.to_rinex_obs(data, tmp_path / "short.crx", version=4)
    xr.testing.assert_equal(rp.load(out), data)
    single = rp.load(out, tlim=("2019-07-19T00:00:00.000000112346",) * 2)
    assert single.C1C.item() == 2
    assert single.time_residual_ps.item() == 346


def test_write_compact31_without_optional_digits(tmp_path):
    pytest.importorskip("hatanaka")
    data = rp.load(
        StringIO(compact3("> 2019 07 19 00 00 00.0000001  0  1      G01\n3&-2\n3&1000\n"))
    )
    out = rp.to_rinex_obs(data, tmp_path / "exact.crx", version=4)
    assert rp.rinexinfo(out)["version"] == 3.1
    actual = rp.load(out)
    assert "time_residual_ps" not in actual.coords
    xr.testing.assert_equal(data, actual)


def test_compact31_timestamp_state_across_optional_records_and_events():
    base = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000\n"
        "&optional record\n"
        "> 2019 07 19 00 00 01.0000000  4  1\n"
        f"{'receiver changed':60}COMMENT\n"
        "> 2019 07 19 00 00 02.0000000  1  1      G01\n3&-2\n3&2000\n"
    ).replace("3.05 ", "4.02 ")
    result = b"".join(_encode_crinex31(base.encode("ascii"), ["12345", "12346"])).decode("ascii")
    assert "&optional record\n" in result and "receiver changed" in crx2rnx(result)
    assert "\n3&-2     6\n" in result
    data = rp.load(StringIO(result))
    np.testing.assert_equal(data.time_residual_ps.values, [345, 346])
    np.testing.assert_equal(data.epoch_flag.values, [0, 1])


@pytest.mark.parametrize("stamps", [[], ["00001", "00002"]])
def test_compact31_refuses_misaligned_encoder_output(stamps):
    base = compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000\n")
    with pytest.raises(ValueError, match="RNXCMP"):
        list(_encode_crinex31(base.encode("ascii"), stamps))


def test_compact31_encoder_failure_preserves_previous_output(tmp_path, monkeypatch):
    hatanaka = pytest.importorskip("hatanaka")
    data = rp.load(StringIO(_STAMP))
    out = tmp_path / "station.crx"
    out.write_bytes(b"prior export")
    truncated = compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n\n")
    monkeypatch.setattr(hatanaka, "rnx2crx", lambda raw: truncated.encode("ascii"))
    with pytest.raises(ValueError, match="truncated"):
        rp.to_rinex_obs(data, out)
    assert out.read_bytes() == b"prior export"
