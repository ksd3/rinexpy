"""NumPy block selection must agree with the portable line reader."""

from __future__ import annotations

import gzip
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native, _obs3_blocks, _obs3_numpy, obs3

from .conftest import fixture
from .test_obs3_blocks import _epoch, _header, _text
from .test_observation_scales import _cell


@pytest.mark.parametrize("size", [1, 180, 1 << 20])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"useindicators": True},
        {"meas": ["C1C", "S1C"], "useindicators": True},
        {"meas": "D1C", "use": "G"},
        {"meas": "unavailable"},
        {"tlim": ("2019-07-19T00:00:02.000000012347", "2019-07-19T00:00:05.000000012349")},
    ],
)
def test_numpy_selection_preserves_markers_and_masks(monkeypatch, tmp_path, size, options):
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", size)
    monkeypatch.setattr(_obs3_blocks, "_BATCH_CELLS", 4)
    path = tmp_path / "sample.rnx.gz"
    path.write_bytes(gzip.compress(_text().replace("\n", "\r\n").encode("ascii")))
    expected = rp.rinexobs3(path, use_native=False, use_jit=False, **options)
    called = []
    pack = _obs3_numpy.pack_obs3_rows

    def traced(block, epochs, layouts):
        called.extend(epochs[:, 0].tolist())
        return pack(block, epochs, layouts)

    monkeypatch.setattr(_native, "pack_obs3_rows", lambda *a: pytest.fail("native packer"))
    monkeypatch.setattr(_obs3_numpy, "pack_obs3_rows", traced)
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 0)
    actual = rp.rinexobs3(path, use_native=False, use_jit=False, **options)
    assert called == list(range(expected.sizes["time"]))
    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("meas", [None, ["C1C", "S1C"], ["L1C", "D1C"]])
def test_every_possible_short_row_is_padded_in_place(monkeypatch, tmp_path, meas):
    text = "".join(_cell(n + 0.125, "07") for n in range(4))
    rows = [f"G{i + 1:02}" + text[:i] + "\n" for i in range(65)]
    path = tmp_path / "short.rnx"
    path.write_text(
        _header()
        + _epoch(0, len(rows))
        + "".join(rows)
        + _epoch(1, 5)
        + "R\nG1\nG 1\nG01\nG0\n"
        + _epoch(2, 1)
        + "G99"
    )
    opts = {"use_native": False, "use_jit": False, "useindicators": True, "meas": meas}
    expected = rp.rinexobs3(path, **opts)
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 0)
    xr.testing.assert_identical(rp.rinexobs3(path, **opts), expected)


def test_sparse_late_fields_never_cross_rows_or_lose_the_first_column():
    # An early and a late observable, with 997 unrequested cells in between.
    first = "G01" + _cell(25) + " " * (997 * 16) + _cell(50) + "\n"
    short = "G02" + _cell(50) + "\n"
    raw = ("marker\n" + first + 998 * short).encode("ascii")
    descriptors = np.array([[13, 7, 999]], dtype="i8")
    groups, truncated = _obs3_numpy.pack_obs3_rows(raw, descriptors, [("G", [0, 998])])
    assert truncated.size == 0
    labels, positions, fields = groups[0]
    assert labels == ["G01", "G02"]
    assert positions.shape == (999, 2)
    assert fields.nbytes == 999 * 32
    expected = (_cell(25) + _cell(50) + (_cell(50) + " " * 16) * 998).encode("ascii")
    assert fields.tobytes() == expected


def test_zero_counts_and_empty_last_marker(monkeypatch, tmp_path, caplog):
    path = tmp_path / "empty.rnx"
    path.write_text(_header() + _epoch(0, 0) + _epoch(1, 2) + _epoch(2, 1).rstrip())
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 0)
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 1)
    actual = rp.rinexobs3(path, use_native=False, use_jit=False)
    assert actual.sizes == {"time": 3, "sv": 0}
    assert caplog.text.count("truncated OBS3 epoch") == 2


@pytest.mark.parametrize("jit", [False, True])
def test_gzip_chunks_with_late_selection_match_line_reads(monkeypatch, jit):
    if jit:
        pytest.importorskip("numba")
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "0")
    monkeypatch.setenv("RINEXPY_USE_JIT", str(int(jit)))
    path = fixture("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz")
    options = {"chunk_size": 128, "use": "E", "meas": ["C1C", "L1C"], "useindicators": True}
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 1 << 30)
    expected = list(rp.iter_obs_chunks(path, **options))
    assert len(expected) > 10
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 0)
    actual = rp.iter_obs_chunks(path, **options)
    for loaded, reference in zip(actual, expected, strict=True):
        xr.testing.assert_identical(loaded, reference)


def test_borrowed_streams_and_tiny_chunks_keep_the_line_reader(monkeypatch, tmp_path):
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "0")
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 0)
    monkeypatch.setattr(
        _obs3_numpy, "pack_obs3_rows", lambda *args: pytest.fail("unexpected block read")
    )
    stream = StringIO(_text())
    assert rp.rinexobs3(stream, use_native=False, use_jit=False).sizes["time"] == 4
    assert not stream.closed
    path = tmp_path / "tiny.rnx"
    path.write_text(_text())
    assert next(rp.iter_obs_chunks(path, chunk_size=2)).sizes["time"] == 2
