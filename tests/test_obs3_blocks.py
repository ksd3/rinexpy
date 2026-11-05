"""Block scans and native packing must preserve line-reader selection and recovery."""

from __future__ import annotations

import bz2
import gzip
import zipfile
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native, _obs3_blocks, obs3
from rinexpy.tools import concat_files

from .conftest import fixture
from .test_observation_scales import _cell, _record

requires_packer = pytest.mark.skipif(
    _native.pack_obs3_rows is None, reason="wheel lacks OBS3 row packing"
)


def _header():
    return (
        _record("     4.02           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("G    4 C1C L1C D1C S1C", "SYS / # / OBS TYPES")
        + _record("R    3 S1C L1C C1C", "SYS / # / OBS TYPES")
        + _record("G   10   1 L1C")
        + _record("    1.000", "INTERVAL")
        + _record("", "END OF HEADER")
    )


def _epoch(second, count, flag=0):
    return (
        f"> 2019 07 19 00 00 {second:02}.0000000  {flag}{count:3}"
        f"      {second / 1000:15.12f} {12345 + second:05}\n"
    )


def _text():
    return (
        _header()
        + _epoch(0, 2)
        + "G 1"
        + _cell(21.234)
        + _cell(100.25, "17")
        + _cell(-4.25)
        + _cell(30.5)
        + "\n"
        + "R10"
        + _cell(None)
        + _cell(378.456, "23")
        + "\n"
        + _epoch(1, 1, 6)
        + "G99"
        + _cell(55)
        + "\n"
        + _epoch(2, 4, 1)  # interrupted by a new marker
        + "R10"
        + _cell(40)
        + "\n"
        + "G02"
        + "            >7  "
        + _cell(10, "84")[:-1]
        + "\n"
        + "G01\n"
        + _epoch(3, 1, 5)
        + _record("ignore > inside event text", "COMMENT")
        + _epoch(99, 1)  # invalid civil time
        + "G88"
        + _cell(15)
        + "\n"
        + _epoch(4, 0)
        + _epoch(5, 2)
        + "G02"
        + _cell(42.001)
        + "\n"
        + "G01"
        + _cell(42.002).rstrip()  # no final newline or indicators
    )


@pytest.mark.parametrize("size", [1, 63, 180, 1 << 20])
@pytest.mark.parametrize("compressed", [False, True])
def test_marker_only_scans_preserve_each_timestamp(monkeypatch, tmp_path, size, compressed):
    path = tmp_path / "sample.rnx"
    # A damaged observation containing a valid-looking marker must be
    # ignored. A final marker without newline should still be read.
    text = _text() + "\n?" + _epoch(6, 1) + _epoch(7, 0).rstrip()
    raw = text.replace("\n", "\r\n").encode("ascii")
    path.write_bytes(gzip.compress(raw) if compressed else raw)
    monkeypatch.setattr(_obs3_blocks, "_MARKER_CHARS", size)
    expected = rp.obstime3(StringIO(text), precise=True)
    assert expected.size == 5
    xr.testing.assert_identical(rp.gettime(path, precise=True), expected)
    np.testing.assert_array_equal(rp.obstime3(path), expected.values.astype("datetime64[us]"))


def test_marker_dispatch_excludes_borrowed_and_compact_streams(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        pytest.fail("unexpected block scan")

    path = tmp_path / "sample.rnx"
    path.write_text(_text(), encoding="ascii")
    monkeypatch.setattr(obs3, "Obs3Blocks", fail)
    with path.open(encoding="ascii") as stream:
        assert rp.gettime(stream).size == 4
        assert not stream.closed
    compact = fixture("P43300USA_R_20190012056_17M_15S_MO.crx.bz2")
    assert rp.gettime(compact, precise=True).size > 1


@requires_packer
@pytest.mark.parametrize("size", [1, 63, 180, 1 << 20])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"useindicators": True},
        {"meas": ["L1C", "S1C"], "useindicators": True},
        {"meas": "L", "use": "G", "useindicators": True},
        {"meas": "unavailable"},
        {"meas": "D1C", "interval": 3},
        {"tlim": ("2019-07-19T00:00:02.000000012347", "2019-07-19T00:00:05.000000012349")},
    ],
)
def test_packing_matches_line_reader(monkeypatch, tmp_path, size, options):
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", size)
    monkeypatch.setattr(_obs3_blocks, "_BATCH_CELLS", 4)
    path = tmp_path / "sample.rnx"
    path.write_bytes(_text().replace("\n", "\r\n").encode("ascii"))
    expected = rp.rinexobs3(path, use_native=False, use_jit=False, **options)
    actual = rp.rinexobs3(path, use_native=True, **options)
    xr.testing.assert_identical(actual, expected)


@requires_packer
@pytest.mark.parametrize("compression", ["none", "gzip", "bzip2", "zip"])
def test_only_selected_epochs_reach_packer(monkeypatch, tmp_path, compression, caplog):
    path = tmp_path / "sample.rnx"
    text = _text().encode("ascii")
    if compression == "zip":
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(path.name, text)
    else:
        if compression == "gzip":
            text = gzip.compress(text)
        elif compression == "bzip2":
            text = bz2.compress(text)
        path.write_bytes(text)
    packed = []
    kernel = _native.pack_obs3_rows

    def trace(block, epochs, layouts):
        packed.extend(epochs[:, [0, 2]].tolist())
        return kernel(block, epochs, layouts)

    monkeypatch.setattr(_native, "pack_obs3_rows", trace)
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 12)
    ds = rp.rinexobs3(path, use_native=True, tlim=("2019-07-19T00:00:02", "2019-07-19T00:00:05"))
    assert packed == [[0, 4], [1, 0]]
    assert "truncated OBS3 epoch" in caplog.text
    assert ds.sv.values.tolist() == ["G01", "G02", "R10"]
    assert ds.L1C.values[0, 1] == 1.0
    assert ds.epoch_flag.values.tolist() == [1, 0]
    assert ds.time_residual_ps.values.tolist() == [347, 349]
    assert ds.receiver_clock_offset.values.tolist() == [0.002, 0.004]


@requires_packer
def test_three_digit_counts_recovery_and_trailing_marker(monkeypatch, tmp_path, caplog):
    path = tmp_path / "sample.rnx"
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 1)
    records = "".join(f"G{i:02}" + _cell(i) + "\n" for i in range(1, 100))
    # 999 rows, most from unselected systems. An extra unclaimed line
    # occurs before the last two markers, both at the end of their block.
    path.write_text(
        _header()
        + _epoch(0, 999)
        + records
        + "E01\n" * 900
        + "ignored line\n"
        + _epoch(1, 2)
        + _epoch(2, 1).rstrip(),
        encoding="ascii",
    )
    ds = rp.rinexobs3(path, use_native=True)
    assert ds.sizes == {"time": 3, "sv": 99}
    np.testing.assert_array_equal(ds.C1C.values[0], np.arange(1, 100))
    assert np.isnan(ds.C1C.values[1:]).all()
    assert caplog.text.count("truncated OBS3 epoch") == 2


@requires_packer
def test_event_record_at_boundary_still_validated(monkeypatch, tmp_path):
    path = tmp_path / "sample.rnx"
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 1)
    path.write_text(
        _header() + _epoch(0, 0) + _epoch(1, 1, 4) + _record("G  100   1 L1C"), encoding="ascii"
    )
    with pytest.raises(ValueError, match="mid-file changes to SYS / SCALE FACTOR"):
        rp.rinexobs3(path, use_native=True)


@pytest.mark.skipif(not _native.is_available(), reason="native decoder unavailable")
def test_older_wheels_and_borrowed_streams_use_line_reader(monkeypatch, tmp_path):
    text = _text()
    path = tmp_path / "sample.rnx"
    path.write_text(text, encoding="ascii")

    def fail(*args):
        pytest.fail("unexpected read-ahead")

    monkeypatch.setattr(_native, "pack_obs3_rows", fail)
    stream = StringIO(text)
    borrowed = rp.rinexobs3(stream, use_native=True)
    assert not stream.closed
    with path.open(encoding="ascii") as handle:
        bounds = ("2019-07-19T00:00:00", "2019-07-19T00:00:01")
        assert rp.rinexobs3(handle, use_native=True, tlim=bounds).sizes["time"] == 1
        assert handle.readline().startswith("R10")
    monkeypatch.setattr(_native, "pack_obs3_rows", None)
    xr.testing.assert_equal(rp.rinexobs3(path, use_native=True), borrowed)


@requires_packer
@pytest.mark.parametrize("size", [1, 160, 1 << 20])
@pytest.mark.parametrize(
    "options",
    [
        {"useindicators": True},
        {"use": "R", "meas": "C"},
        {"meas": "D1C", "interval": 3},
        {"meas": "L9"},
    ],
)
def test_stream_packs_only_selected_rows_and_reuses_block_bytes(
    monkeypatch, tmp_path, size, options
):
    path = tmp_path / "sample.rnx.gz"
    path.write_bytes(gzip.compress(_text().replace("\n", "\r\n").encode("ascii")))
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", size)
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "0")
    expected = list(rp.iter_obs_chunks(path, chunk_size=2, **options))
    calls = []
    pack = _native.pack_obs3_rows

    def traced(block, epochs, layouts):
        calls.append(block)
        assert len(epochs) <= 2
        return pack(block, epochs, layouts)

    monkeypatch.setattr(_native, "pack_obs3_rows", traced)
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    actual = list(rp.iter_obs_chunks(path, chunk_size=2, **options))
    assert calls
    if size == 1 << 20:
        assert len(calls) == len(actual)
        assert all(block is calls[0] for block in calls)
    for loaded, reference in zip(actual, expected, strict=True):
        xr.testing.assert_identical(loaded, reference)


@requires_packer
def test_chunk_packer_never_reads_ahead_on_shared_streams_or_single_epochs(monkeypatch, tmp_path):
    path = tmp_path / "sample.rnx"
    path.write_text(_text())
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    monkeypatch.setattr(
        _native, "pack_obs3_rows", lambda *args: pytest.fail("unexpected packer read-ahead")
    )
    with path.open() as stream:
        assert next(rp.iter_obs_chunks(stream, chunk_size=2)).sizes["time"] == 2
        assert stream.readline().startswith("ignore > inside event text")
    assert next(rp.iter_obs_chunks(path, chunk_size=1)).sizes["time"] == 1
    compact = fixture("P43300USA_R_20190012056_17M_15S_MO.crx")
    assert next(rp.iter_obs_chunks(compact, chunk_size=8)).sizes["time"] == 8


@requires_packer
@pytest.mark.parametrize("size", [1, 1 << 20])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"use": "G", "meas": "D"},
        {"meas": "unavailable"},
        {"interval": 3},
        {"tlim": ("2019-07-19T00:00:02.000000012347", "2019-07-19T00:00:05.000000012349")},
    ],
)
def test_lazy_index_packs_labels_without_measurements(
    monkeypatch, tmp_path, size, compressed, options
):
    pytest.importorskip("dask.array")
    path = tmp_path / "sample.rnx"
    raw = _text().replace("\n", "\r\n").encode("ascii")
    path.write_bytes(gzip.compress(raw) if compressed else raw)
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", size)
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "0")
    expected = concat_files([path], strict=True, **options)
    pack = _native.pack_obs3_rows
    selected = []

    def traced(block, epochs, layouts):
        assert all(fields == [] for _, fields in layouts)
        selected.extend(epochs[:, 0].tolist())
        groups, truncated = pack(block, epochs, layouts)
        assert all(positions == cells == b"" for _, positions, cells in groups)
        return groups, truncated

    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    with monkeypatch.context() as index:
        index.setattr(_native, "pack_obs3_rows", traced)
        actual = rp.load_lazy([path], strict=True, **options)
    assert selected == list(range(expected.sizes["time"]))
    xr.testing.assert_identical(actual.compute(scheduler="synchronous"), expected)


@requires_packer
def test_lazy_index_keeps_line_reader_for_old_wheels_and_compact_files(monkeypatch, tmp_path):
    pytest.importorskip("dask.array")
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    monkeypatch.setattr(_native, "pack_obs3_rows", None)
    path = tmp_path / "sample.rnx"
    path.write_text(_text())
    assert rp.load_lazy([path], strict=True).sv.values.tolist() == ["G01", "G02", "R10"]
    monkeypatch.setattr(
        _native, "pack_obs3_rows", lambda *args: pytest.fail("unexpected compact block read")
    )
    compact = fixture("P43300USA_R_20190012056_17M_15S_MO.crx")
    actual = rp.load_lazy([compact], strict=True)
    expected = concat_files([compact], strict=True)
    xr.testing.assert_identical(actual.compute(scheduler="synchronous"), expected)


@requires_packer
def test_native_input_validation():
    pack = _native.pack_obs3_rows
    for descriptors in (
        [[0, 0]],
        [[-1, 0, 1]],
        [[0, -1, 1]],
        [[0, 4, 1]],
        [[0, 0, -1]],
        [[0, 0, 1000]],
        [[0, 0, 999]] * 2,
    ):
        with pytest.raises(ValueError):
            pack(b"G01", np.array(descriptors, dtype=np.int64), [("G", list(range(999)))])
    descriptors = np.array([[0, 0, 1]], dtype=np.int64)
    for layout in (
        [("G", [0]), ("G", [])],
        [("GR", [1])],
        [("G", [1, 0])],
        [("G", [-1])],
        [("G", [999])],
    ):
        with pytest.raises(ValueError):
            pack(b"G01", descriptors, layout)
    unaligned = np.ndarray((1, 3), dtype=np.int64, buffer=bytearray(25), offset=1)
    with pytest.raises(ValueError, match="aligned"):
        pack(b"G01", unaligned, [])
