"""The optional gzip reader must still support probes, rewinds and checksums."""

import gzip
import sys
import zlib
from types import SimpleNamespace

import pytest

from rinexpy import _io

from .conftest import fixture


@pytest.fixture(params=["auto", "stdlib"])
def backend(request, monkeypatch):
    if request.param == "stdlib":
        monkeypatch.setattr(_io, "_gzip_backend", lambda: (gzip.GzipFile, ()))


@pytest.mark.parametrize("version", ["1.7.1", "1.8.0", "1.9.0rc0", "unknown"])
def test_ignore_old_or_unrecognized_isal(monkeypatch, version):
    package = SimpleNamespace(__version__=version, igzip=None, igzip_lib=None)
    monkeypatch.setitem(sys.modules, "isal", package)
    assert _io._gzip_backend.__wrapped__() == (gzip.GzipFile, ())


def test_use_supported_reader_when_installed():
    isal = pytest.importorskip("isal", minversion="1.9")
    from isal import igzip

    assert _io._gzip_backend()[0] is igzip.IGzipFile, isal.__version__


def test_large_probe_and_multiple_rewinds(backend):
    # Earlier igzip readers failed on the second header probe when a
    # product occupied more than one compressed buffer.
    path = fixture("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz")
    with gzip.open(path, "rt", encoding="ascii", errors="ignore") as reference:
        expected = reference.read()
    with _io.opener(path) as stream:
        for size in (93, 12345, 300_000):
            assert stream.read(size) == expected[:size]
            stream.seek(0)
        assert stream.read() == expected
        stream.seek(0)
        assert stream.readline() == expected.split("\n", 1)[0] + "\n"
    assert stream.closed


def test_concatenated_gzip_members_and_padding_under_another_name(tmp_path, backend):
    path = tmp_path / "observations.txt"
    path.write_bytes(gzip.compress(b"one\n") + bytes(14) + gzip.compress(b"two\n"))
    with _io.opener(path) as stream:
        assert list(stream) == ["one\n", "two\n"]


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("crc", gzip.BadGzipFile),
        ("size", gzip.BadGzipFile),
        ("truncated", EOFError),
        ("deflate", (gzip.BadGzipFile, zlib.error)),
    ],
)
def test_gzip_integrity_errors_reach_the_consumer(tmp_path, backend, damage, error):
    path = tmp_path / "clock.clk"
    tail = bytearray(gzip.compress(b"clock data\n" * 10000))
    if damage == "crc":
        tail[-8] ^= 1
    elif damage == "size":
        tail[-4] ^= 1
    elif damage == "deflate":
        tail[10] |= 6  # reserved block type
    else:
        tail.pop()
    path.write_bytes(gzip.compress(b"first member\n") + tail)
    with pytest.raises(error), _io.opener(path) as stream:
        stream.read()


def test_plain_input_never_imports_the_optional_gzip_backend(tmp_path, monkeypatch):
    def fail():
        pytest.fail("unexpected gzip backend probe")

    monkeypatch.setattr(_io, "_gzip_backend", fail)
    path = tmp_path / "text.gz"
    path.write_bytes(b"plaintext\n")
    with _io.opener(path) as stream:
        assert stream.read() == "plaintext\n"
