"""File lifetime and bounded reads for compressed observation streams."""

from __future__ import annotations

import bz2
import gzip
import io
import zipfile

import pytest

import rinexpy as rp
from rinexpy import _io
from rinexpy.crinex import crx2rnx

from .conftest import fixture
from .test_crinex_records import compact3

_P433 = "P43300USA_R_20190012056_17M_15S_MO.crx"


class BoundedSource(io.StringIO):
    def read(self, size=-1):
        assert 0 <= size <= 65536, "unbounded input read"
        return super().read(size)

    def readline(self, size=-1):
        assert 0 < size <= 65536, "unbounded line read"
        return super().readline(size)


@pytest.mark.parametrize("name", [_P433, "york0440.15d"])
def test_one_chunk_reads_a_prefix_and_keeps_borrowed_stream_open(name):
    text = fixture(name).read_text()
    source = BoundedSource(text)
    chunks = rp.iter_obs_chunks(source, chunk_size=1)
    first = next(chunks)
    assert first.time.size == 1
    assert source.tell() < len(text) // 5
    consumed = source.tell()
    chunks.close()
    assert not source.closed
    assert source.tell() == consumed
    assert rp.load(source, tlim=(first.time.values[0],) * 2).time.size == 1
    assert not source.closed


def test_damaged_tail_is_examined_only_when_requested():
    text = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 &7\n"
        "                    1\n\n"
    )
    source = BoundedSource(text)
    chunks = rp.iter_obs_chunks(source, chunk_size=1)
    assert next(chunks).C1C.item() == 1
    with pytest.raises(ValueError, match="truncated CRINEX observation"):
        next(chunks)
    assert not source.closed


def test_record_stream_supports_partial_reads_seeks_and_iteration():
    text = fixture(_P433).read_text()
    expected = crx2rnx(text)
    source = BoundedSource(text)
    with rp.opener(source) as f:
        assert f.readable() and f.seekable()
        assert f.tell() == 0
        assert f.read(0) == f.readline(0) == ""
        assert f.readline(12) == expected[:12]
        assert f.read(92) == expected[12:104]
        assert f.tell() == 104
        assert next(f) == expected[104:].splitlines(keepends=True)[0]
        assert f.seek(44) == 44
        assert f.read(18) == expected[44:62]
        assert f.seek(500) == 500
        assert f.read(123) == expected[500:623]
        assert f.seek(0, io.SEEK_CUR) == 623
        assert f.seek(0, io.SEEK_END) == len(expected)
        assert f.read() == f.readline() == ""
        assert f.seek(0) == 0
        assert f.read() == expected
        f.close()
        with pytest.raises(ValueError, match="closed"):
            f.read()
    assert f.closed and not source.closed


@pytest.mark.parametrize("container", ["plain", "gzip", "bzip2", "zip"])
def test_outer_container_does_not_eagerly_decode_tail(tmp_path, monkeypatch, container):
    monkeypatch.setattr(_io, "_crx2rnx", None)
    raw = fixture(_P433).read_bytes() + b"> corrupt final epoch\n"
    path = tmp_path / "unknown"
    if container == "gzip":
        path.write_bytes(gzip.compress(raw))
    elif container == "bzip2":
        path.write_bytes(bz2.compress(raw))
    elif container == "zip":
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("day/site.crx", raw)
    else:
        path.write_bytes(raw)
    chunks = rp.iter_obs_chunks(path, chunk_size=1)
    assert next(chunks).time.size == 1
    chunks.close()
    with pytest.raises(ValueError, match="CRINEX epoch"), rp.opener(path) as f:
        f.read()
    assert f.closed
    path.unlink()
