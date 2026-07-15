"""The compact row path must preserve all decisions made by the text reader."""

import sys
from io import StringIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native, _obs
from rinexpy.crinex import crx2rnx
from rinexpy.obs3 import rinexobs3

from .conftest import fixture
from .test_crinex_records import compact3

_P433 = "P43300USA_R_20190012056_17M_15S_MO.crx"
_CEBR = "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
_YORK = "york0440.15d"


@pytest.fixture(autouse=True, params=["native", "portable"])
def backend(request, monkeypatch):
    if request.param == "portable":
        monkeypatch.setattr(_native, "CrinexSVDecoder", None)
        monkeypatch.setattr(_native, "TextDiffState", None)
        monkeypatch.setitem(sys.modules, "hatanaka", None)
    elif not hasattr(_native.CrinexSVDecoder, "decode_values"):
        pytest.skip("requires native numeric CRINEX rows")


def _no_text(*args, **kwargs):
    pytest.fail("unexpected fixed-width measurement decoding")


@pytest.mark.parametrize(
    ("file", "selection"),
    [
        (_YORK, {"useindicators": True}),
        (_YORK, {"meas": "S5", "useindicators": True, "interval": 90}),
        (_YORK, {"meas": ["P2", "S5"], "useindicators": True, "interval": 300}),
        (_P433, {"meas": ["C2", "S1", "L5"], "use": {"C", "G", "E"}}),
        (_P433 + ".bz2", {"meas": ["C2", "S1", "L5"], "useindicators": True}),
        (
            _CEBR,
            {
                "use": "G",
                "useindicators": True,
                "meas": ["L1C", "L2", "C2L"],
                "tlim": ("2018-07-19T23:40:00.0000001", "2018-07-19T23:59:30"),
                "interval": 150,
            },
        ),
    ],
)
def test_direct_and_text_rows_agree_on_real_files(file, selection, monkeypatch):
    monkeypatch.delenv("RINEXPY_USE_JIT", raising=False)
    path = fixture(file)
    with rp.opener(path) as stream:
        expected = rp.load(stream, **selection)
    monkeypatch.setattr(_obs, "_numbers", _no_text)
    monkeypatch.setattr(_native, "decode_obs_batch", _no_text)
    monkeypatch.setattr(_native, "decode_obs_values", _no_text)
    actual = rp.load(path, **selection)
    assert actual.attrs.pop("filename") == path.name
    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("useindicators", [False, True])
def test_numeric_batches_cross_chunks_and_events(tmp_path, monkeypatch, useindicators):
    text = compact3(
        "> 2019 07 19 00 00 00.0000001  1  2      G 1G02\n3&-2\n3&100 &7\n3&1100 &1\n"
        "                    1\n3\n50 &6\n-10\n"
        "                    2\n2\n100\n-3\n"
        "> 2019 07 19 00 00 03.0000000  4  1\n"
        f"{'antenna moved':60s}COMMENT\n"
        "> 2019 07 19 00 00 04.0000002  0  0\n\n"
        "> 2019 07 19 00 00 06.0000002  0  1      G01\n\n3&2000 &2\n"
    )
    path = tmp_path / "station.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("station.crx", text)
    monkeypatch.setattr(_obs, "_BATCH_BYTES", 16)
    options = {"interval": 2, "chunk_size": 1, "useindicators": useindicators}
    actual = list(rp.iter_obs_chunks(path, **options))
    expected = list(rp.iter_obs_chunks(StringIO(crx2rnx(text)), **options))
    assert len(actual) == len(expected) == 4
    for a, b in zip(actual, expected):
        assert a.attrs.pop("filename") == path.name
        xr.testing.assert_identical(a, b)
    assert actual[0].epoch_flag.item() == 1
    assert actual[1].receiver_clock_offset.item() == 6e-12
    assert actual[1].C1C.sel(sv="G01").item() == 0.3
    assert actual[2].sv.size == 0
    if useindicators:
        assert actual[1].C1Cssi.sel(sv="G01").item() == 6


def test_numeric_crinex1_continuations_blank_system_and_receiver_clock():
    names = ["  1", "G 2", *(f"R{i:02d}" for i in range(1, 12))]
    text = (
        "1.0                 COMPACT RINEX FORMAT                    CRINEX VERS   / TYPE\n"
        f"{'test':60s}CRINEX PROG / DATE\n"
        "     2.11           OBSERVATION DATA    M                   RINEX VERSION / TYPE\n"
        f"{'     7    C1    L1    S1    C2    L2    S2    L5':60s}# / TYPES OF OBSERV\n"
        f"{'':60s}END OF HEADER\n"
        f"&19  7 19  0  0  0.0000001  1 13{''.join(names)}\n3&-2\n"
        + "".join(f"      3&{i * 1000} &&&&&&&&&&&&17\n" for i in range(1, 14))
    )
    options = {"use": {"G", "R"}, "meas": "L5", "useindicators": True}
    data = rp.load(StringIO(text), **options)
    xr.testing.assert_identical(data, rp.load(StringIO(crx2rnx(text)), **options))
    np.testing.assert_equal(data.L5.values[0], np.arange(1, 14))
    assert data.L5lli.sel(sv="R11").item() == 1
    assert data.receiver_clock_offset.item() == -2e-9
    assert data.epoch_flag.item() == 1


def test_numeric_selection_handles_absent_and_short_headers():
    text = compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 &5\n")
    no_match = rp.load(StringIO(text), meas="S8Q")
    assert no_match.sv.size == 1 and not no_match.data_vars
    text = text.replace("G    1 C1C    ", "G    1 C1C L1C")
    padded = rp.load(StringIO(text), useindicators=True)
    assert padded.C1C.item() == 1
    assert np.isnan(padded.L1C.item()) and np.isnan(padded.L1Cssi.item())


def test_sparse_compact_signals_keep_independent_flags_across_batches(monkeypatch):
    monkeypatch.setattr(_obs, "_BATCH_BYTES", 16)
    text = (
        "1.0                 COMPACT RINEX FORMAT                    CRINEX VERS   / TYPE\n"
        f"{'test':60s}CRINEX PROG / DATE\n"
        "     2.11           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'     3    C1    L1    P2':60s}# / TYPES OF OBSERV\n"
        f"{'':60s}END OF HEADER\n"
        "&19  7 19  0  0  0.0000000  0  1G01\n\n3&1000 3&2000 3&3000  7 6 5\n"
        "                 1\n\n0 0 1000     4\n"
        "                 2\n\n0 0 0 4   &\n"
    )
    options = {"meas": ["C1", "P2"], "useindicators": True}
    data = rp.load(StringIO(text), **options)
    xr.testing.assert_identical(data, rp.load(StringIO(crx2rnx(text)), **options))
    np.testing.assert_equal(data.C1lli.values[:, 0], [np.nan, np.nan, 4])
    np.testing.assert_equal(data.P2lli.values[:, 0], [np.nan, 4, np.nan])
    np.testing.assert_equal(data.C1ssi.values[:, 0], [7, 7, 7])
    np.testing.assert_equal(data.P2ssi.values[:, 0], [5, 5, 5])
    np.testing.assert_equal(data.P2.values[:, 0], [3, 4, 5])


@pytest.mark.parametrize(
    ("delta", "message"),
    [("not-a-delta", "integer"), ("3&10000000000000", "F14.3"), ("3&-1000000000000", "F14.3")],
)
def test_bad_numeric_differences_still_fail_in_skipped_epoch(delta, message):
    text = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000\n"
        f"                    1\n\n{delta}\n"
    )
    with pytest.raises(ValueError, match=message):
        rp.load(StringIO(text), interval=60)


def test_explicit_text_backend_and_open_stream_positions(monkeypatch):
    raw = fixture(_P433).read_text()
    restored = crx2rnx(raw)
    monkeypatch.setattr(_obs.ObservationRows, "_decode_numeric", _no_text)
    expected = rinexobs3(StringIO(restored), use_native=False)
    actual = rinexobs3(StringIO(raw), use_native=False)
    xr.testing.assert_identical(actual, expected)

    with rp.opener(StringIO(raw)) as stream:
        first = expected.time.values[0]
        part = rinexobs3(stream, tlim=(first, first))
        assert part.time.size == 1
        offset = stream.tell()
        assert 0 < offset < len(restored)
        assert stream.read() == restored[offset:]


@pytest.mark.parametrize("file", [_P433, _YORK])
@pytest.mark.parametrize("precise", [False, True])
def test_numeric_gettime_only_advances_difference_state(file, precise, monkeypatch):
    from rinexpy.crinex import _CompactRows

    path = fixture(file)
    with rp.opener(path) as stream:
        expected = rp.gettime(stream, precise=precise)
    skipped = []
    original = _CompactRows.skip

    def record_skip(rows):
        skipped.append(1)
        original(rows)

    monkeypatch.setattr(_CompactRows, "skip", record_skip)
    monkeypatch.setattr(_CompactRows, "read", _no_text)
    actual = rp.gettime(path, precise=precise)
    assert len(skipped) == len(expected)
    if precise:
        xr.testing.assert_identical(actual, expected)
    else:
        np.testing.assert_equal(actual, expected)


def test_numeric_gettime_preserves_clocks_and_validates_truncation():
    text = compact3(
        "> 2019 07 19 00 00 00.0000001  1  1      G01\n3&-2\n3&1000\n                    1\n3\n0\n"
    )
    time = rp.gettime(StringIO(text), precise=True)
    np.testing.assert_equal(time.receiver_clock_offset.values, [-2e-12, 1e-12])
    np.testing.assert_equal(time.epoch_flag.values, [1, 1])
    np.testing.assert_equal(time.values.astype(np.int64) % 1000, [100, 100])
    with pytest.raises(ValueError, match="truncated"):
        rp.gettime(StringIO(text[:-2]))
