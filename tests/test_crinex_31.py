"""Compact RINEX 3.1 differential picoseconds from GSI RNXCMP 4.2.0."""

from __future__ import annotations

import gzip
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _crinex_process, _native
from rinexpy.crinex import crx2rnx

from .test_crinex_records import compact3
from .test_crinex_stream import OneWaySource


def _compact31(body: str) -> str:
    return compact3(body).replace("3.0 ", "3.1 ", 1).replace("3.05 ", "4.02 ", 1)


# Five low digits change independently of the F11.7 timestamp and the
# receiver clock. A blank field keeps the previous five digits.
_STAMP = _compact31(
    "> 2019 07 19 00 00 00.0000001  0  1      G01\n 00001\n3&1000000 &7\n"
    "                    1\n    1\n1000000\n"
    "                    2\n\n0\n"
    "                    3\n3&-2 129 3\n0\n"
    "                    4\n3\n0\n"
    "                    5\n2\n0\n"
    "                    6\n\n0\n"
    "                    7\n 00000\n0\n"
    "                    8\n3&0 99999\n0\n"
    "                    9\n  87 8\n0\n"
    "                   10\n3&-123456789012   6\n0\n"
)


@pytest.fixture(autouse=True, params=["auto", "python"])
def decoder(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(_native, "CrinexSVDecoder", None)
        monkeypatch.setattr(_native, "TextDiffState", None)


def test_compact_31_picoseconds_and_clock_match_reference():
    stamps = [1, 11, 11, 12913, 12913, 12913, 12913, 0, 99999, 98798, 98698]
    records = [line for line in crx2rnx(_STAMP).splitlines() if line.startswith(">")]
    assert [line[57:] for line in records] == [f"{ps:05d}" for ps in stamps]
    assert records[3][41:56] == " -.000000000002"

    ds = rp.load(StringIO(_STAMP), useindicators=True)
    assert ds.attrs["version"] == 4.02
    np.testing.assert_equal(ds.C1C.values[:, 0], np.arange(1, 12) * 1000)
    np.testing.assert_equal(ds.C1Cssi.values[:, 0], np.full(11, 7))
    np.testing.assert_equal(ds.time.values.astype(np.int64) % 1000, 100 + np.array(stamps) // 1000)
    np.testing.assert_equal(ds.time_residual_ps.values, np.array(stamps) % 1000)
    np.testing.assert_equal(ds.receiver_clock_offset.values[3:6], [-2e-12, 1e-12, 6e-12])
    assert np.isnan(ds.receiver_clock_offset.values[6])
    assert ds.receiver_clock_offset.values[-1] == -0.123456789012
    precise = rp.gettime(StringIO(_STAMP), precise=True)
    np.testing.assert_equal(precise.values, ds.time.values)
    np.testing.assert_equal(precise.time_residual_ps.values, ds.time_residual_ps.values)


def test_picosecond_text_state_survives_events_and_full_epoch_resets():
    encoded = _compact31(
        "> 2019 07 19 00 00 00.0000001  0  1      G01\n 12345\n3&1000\n"
        "> 2019 07 19 00 00 04.0000000  4  1\n"
        f"{'event':60s}COMMENT\n"
        "> 2019 07 19 00 00 08.0000001  0  1      G01\n\n3&2000\n"
        "> 2019 07 19 00 00 09.0000001  0  1      G01\n     6\n3&3000\n"
    )
    data = rp.load(StringIO(encoded))
    np.testing.assert_equal(data.time_residual_ps.values, [345, 345, 346])
    np.testing.assert_equal(data.C1C.values[:, 0], [1, 2, 3])


def test_identical_nanoseconds_can_be_filtered_to_one_picosecond():
    encoded = _compact31(
        "> 2019 07 19 00 00 00.0000001  0  1      G01\n 12345\n3&1000\n"
        "\n     6\n1000\n"
        "\n     7\n0\n"
    )
    kwargs = {"tlim": ("2019-07-19T00:00:00.000000112346",) * 2}
    ds = rp.load(StringIO(encoded), **kwargs)
    assert ds.C1C.item() == 2
    assert ds.time_residual_ps.item() == 346
    (chunk,) = rp.iter_obs_chunks(OneWaySource(encoded), chunk_size=1, **kwargs)
    assert chunk.C1C.item() == 2 and chunk.time_residual_ps.item() == 346


def test_gzip_compact_31_keeps_picoseconds_without_recent_rnxcmp(tmp_path, monkeypatch):
    def unsupported(source):
        pytest.fail("an older RNXCMP could silently discard picoseconds")

    monkeypatch.setattr(_crinex_process, "reference_records", unsupported)
    path = tmp_path / "station.crx.gz"
    path.write_bytes(gzip.compress(_STAMP.encode("ascii")))
    assert rp.rinexinfo(path)["version"] == 3.1
    actual = rp.load(path)
    assert actual.attrs.pop("filename") == path.name
    xr.testing.assert_equal(actual, rp.load(StringIO(crx2rnx(_STAMP))))
    chunks = list(rp.iter_obs_chunks(path, interval=3, chunk_size=2))
    np.testing.assert_equal(
        np.concatenate([part.time_residual_ps.values for part in chunks]), [1, 913, 913, 798]
    )


def test_optional_timestamp_extension_absent():
    text = _compact31("> 2019 07 19 00 00 00.0000001  0  1      G01\n3&2\n3&1000\n")
    data = rp.load(StringIO(text))
    assert "time_residual_ps" not in data.coords
    assert data.receiver_clock_offset.item() == 2e-12


@pytest.mark.parametrize("bad", ["    1", " 100000", " 12a45", "3&-2 999999"])
def test_invalid_picosecond_field_is_not_a_clock(bad):
    text = _compact31(f"> 2019 07 19 00 00 00.0000001  0  1      G01\n{bad}\n3&1000\n")
    with pytest.raises(ValueError, match="picosecond"):
        rp.load(StringIO(text))
