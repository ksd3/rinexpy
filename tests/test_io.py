"""Tests for the transparent file opener."""

from __future__ import annotations

import io

import pytest

from rinexpy._io import opener
from rinexpy._version import first_nonblank_line, rinex_version

from .conftest import fixture


def _peek_version(stream):
    return rinex_version(first_nonblank_line(stream))[0]


def test_open_plain_obs2():
    fn = fixture("demo.10o")
    with opener(fn) as f:
        v = _peek_version(f)
    assert v == 2.11


def test_open_gz():
    fn = fixture("brdc2420.18n.gz")
    with opener(fn) as f:
        v = _peek_version(f)
    assert v == 2.11


def test_open_zip():
    fn = fixture("ab430140.18o.zip")
    with opener(fn) as f:
        v = _peek_version(f)
    assert v == 2.11


def test_open_lzw():
    pytest.importorskip("ncompress")
    fn = fixture("ac660270.18o.Z")
    with opener(fn) as f:
        v = _peek_version(f)
    assert v == 2.11


def test_open_hatanaka_gz():
    pytest.importorskip("hatanaka")
    fn = fixture("CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz")
    with opener(fn) as f:
        line = first_nonblank_line(f)
    # After Hatanaka decompression the file should look like a normal RINEX 3.
    assert rinex_version(line)[0] == 3.03


def test_open_bz2():
    pytest.importorskip("hatanaka")
    fn = fixture("P43300USA_R_20190012056_17M_15S_MO.crx.bz2")
    with opener(fn) as f:
        line = first_nonblank_line(f)
    assert rinex_version(line)[0] == 3.03


def test_open_stringio_passthrough():
    text = "     2.11           OBSERVATION DATA    M (MIXED)           RINEX VERSION / TYPE\n"
    sio = io.StringIO(text)
    with opener(sio) as f:
        v = _peek_version(f)
    assert v == 2.11


def test_open_missing_file():
    with pytest.raises(FileNotFoundError), opener("/no/such/file.10o"):
        pass


def test_zip_streams_first_regular_file_only(tmp_path, monkeypatch):
    import zipfile

    from rinexpy import load

    path = tmp_path / "records.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.mkdir("day/")
        z.write(fixture("obs3.01gage.10o"), "day/site.rnx")
        z.writestr("extra.txt", "This member is unrelated.")

    read = zipfile.ZipExtFile.read

    def bounded_read(self, n=-1):
        assert n > 0, "ZIP member read without a size limit"
        return read(self, n)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", bounded_read)
    assert load(path).equals(load(fixture("obs3.01gage.10o")))
    with opener(path) as stream:
        assert _peek_version(stream) == 3.01
    assert stream.closed


def test_directory_only_zip(tmp_path):
    import zipfile

    path = tmp_path / "empty.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.mkdir("empty/")
    with pytest.raises(ValueError, match="no files"), opener(path):
        pass


def test_large_plain_file_streams_from_disk(tmp_path):
    path = tmp_path / "large.rnx"
    with path.open("wb") as f:
        f.write(fixture("demo.10o").read_bytes())
        f.truncate(60_000_000)
    with opener(path) as f:
        assert _peek_version(f) == 2.11
        assert f.seekable()
        assert f.buffer.tell() < 100_000


def test_container_magic_overrides_misleading_suffix(tmp_path):
    path = tmp_path / "demo.gz"
    path.write_bytes(fixture("ab430140.18o.zip").read_bytes())
    with opener(path) as f:
        assert _peek_version(f) == 2.11
    path.write_bytes(fixture("obs3.01gage.10o").read_bytes())
    with opener(path) as f:
        assert _peek_version(f) == 3.01


def test_crinex_in_zip_and_string_stream(tmp_path):
    import zipfile

    from rinexpy import load

    pytest.importorskip("hatanaka")
    compact = fixture("P43300USA_R_20190012056_17M_15S_MO.crx")
    path = tmp_path / "station.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(compact, "station.crx")
    expected = load(compact)
    assert expected.time.size
    assert load(path).equals(expected)
    user_stream = io.StringIO(compact.read_text())
    assert load(user_stream).equals(expected)
    assert not user_stream.closed
    with opener(path, header=True) as stream:
        assert rinex_version(first_nonblank_line(stream))[1]


def test_text_handle_can_be_reused_after_header_probes():
    from rinexpy import load, rinexinfo

    path = fixture("demo.10o")
    with path.open() as f:
        assert rinexinfo(f)["version"] == 2.11
        expected = load(path)
        assert load(f).equals(expected)
        assert load(f).equals(expected)
        assert not f.closed
