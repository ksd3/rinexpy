"""Resource lifetime and errors in the optional RNXCMP pipe backend."""

from __future__ import annotations

import subprocess
import threading
import zipfile

import pytest

import rinexpy as rp
from rinexpy import _native
from rinexpy._crinex_process import reference_records
from rinexpy.crinex import crx2rnx

from .conftest import fixture
from .test_crinex_records import compact3
from .test_crinex_stream import BoundedSource

pytest.importorskip("hatanaka")

_P433 = "P43300USA_R_20190012056_17M_15S_MO.crx"
_CEBR = "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"


@pytest.fixture
def processes(monkeypatch):
    opened = []
    create = subprocess.Popen

    def track(*args, **kwargs):
        child = create(*args, **kwargs)
        opened.append(child)
        return child

    monkeypatch.setattr(_native, "CrinexSVDecoder", None)
    monkeypatch.setattr(subprocess, "Popen", track)
    yield opened
    for child in opened:
        assert child.returncode is not None
        assert child.stdin.closed and child.stderr.closed and child.stdout.closed
    assert not [t for t in threading.enumerate() if t.name.startswith("rinexpy-crx-")]


@pytest.mark.parametrize("name", [_P433, _P433 + ".bz2", "york0440.15d"])
def test_reference_pipe_reads_all_lines_in_order(processes, name):
    original = fixture(name.removesuffix(".bz2")).read_text()
    with rp.opener(fixture(name)) as f:
        assert not processes
        assert f.read() == crx2rnx(original)
    assert len(processes) == 1


def test_header_and_borrowed_streams_do_not_start_processes(processes):
    with rp.opener(fixture(_P433), header=True) as f:
        assert "CRINEX VERS" in f.readline()
    source = BoundedSource(fixture(_P433).read_text())
    assert rp.load(source).sizes["time"] == 70
    assert not processes


def test_early_zip_and_gzip_exit_reap_child(tmp_path, processes):
    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(fixture(_P433), "site.crx")
    for p in (path, fixture(_CEBR)):
        chunks = rp.iter_obs_chunks(p, chunk_size=1)
        assert next(chunks).time.size == 1
        chunks.close()
    assert len(processes) == 2
    path.unlink()


def test_rewind_and_consumer_exception_reap_child(processes):
    with pytest.raises(RuntimeError, match="consumer stopped"), rp.opener(fixture(_CEBR)) as f:
        header = next(f)
        f.seek(0)
        assert processes[0].returncode is not None
        assert next(f) == header
        raise RuntimeError("consumer stopped")
    assert len(processes) == 2


def test_bounded_input_even_if_consumer_stops_immediately(processes):
    text = fixture(_P433).read_text() * 32
    source = BoundedSource(text)
    lines = reference_records(source)
    try:
        assert "RINEX VERSION" in next(lines)
    finally:
        lines.close()
    assert 0 < source.tell() < len(text) // 2
    assert not source.closed
    assert len(processes) == 1


def test_transport_failure_is_reported(processes):
    class BrokenInput(BoundedSource):
        def read(self, size=-1):
            raise OSError("bad gzip checksum")

    with pytest.raises(OSError, match="bad gzip checksum"):
        list(reference_records(BrokenInput()))
    assert len(processes) == 1


def test_child_diagnostics_survive_nonzero_exit(tmp_path, processes):
    path = tmp_path / "truncated.crx"
    path.write_text(compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n"))
    with pytest.raises(ValueError, match="CRINEX decompression failed"), rp.opener(path) as f:
        f.read()
    assert len(processes) == 1


def test_unavailable_executable_uses_python(monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("no executable access")

    monkeypatch.setattr(_native, "CrinexSVDecoder", None)
    monkeypatch.setattr(subprocess, "Popen", denied)
    with rp.opener(fixture(_P433)) as f:
        assert f.read() == crx2rnx(fixture(_P433).read_text())
