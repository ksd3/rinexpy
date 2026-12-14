"""Resource lifetime and errors in the optional RNXCMP pipe backend."""

from __future__ import annotations

import subprocess
import threading
import zipfile
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native
from rinexpy._crinex_process import _needs_strict_parser, reference_records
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
        # Optional xarray/Dask imports can launch unrelated platform probes.
        if str(child.args[0]).endswith(("crx2rnx", "crx2rnx.exe")):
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


@pytest.mark.parametrize("later_epoch", [False, True])
def test_omitted_initial_indicators_do_not_merge_records(tmp_path, processes, later_epoch):
    # RNXCMP 4.1 can end its output buffer at the first uninitialized
    # indicator. This drops the second satellite and possibly the newline.
    body = (
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 07\n"
        "> 2019 07 19 00 00 01.0000000  0  2      G01G02\n\n3&2000\n3&3000\n"
    )
    if later_epoch:
        body += "                    2\n\n100\n200\n"
    raw = compact3(body)
    path = tmp_path / "single.crx"
    path.write_text(raw)
    with rp.opener(path) as f:
        assert f.read() == crx2rnx(raw)
    expected = rp.load(StringIO(raw), useindicators=True)
    actual = rp.load(path, useindicators=True)
    xr.testing.assert_equal(actual, expected)
    np.testing.assert_equal(actual.C1C.values[1], [2, 3])
    assert actual.sizes["time"] == 2 + int(later_epoch)
    chunks = rp.iter_obs_chunks(path, useindicators=True, chunk_size=1)
    assert [chunk.time.item() for chunk in chunks] == expected.time.values.astype("i8").tolist()
    assert processes


@pytest.mark.parametrize(
    "delta",
    [
        "invalid",
        "1.5",
        "1_0",
        "23x",
        "G",
        "2G",
        "1-2",
        "--2",
        "-",
        "+",
        "+-1",
        "++234",
        "1+",
        "3&",
        "3&-",
        "00&66",
        "0&0&",
        "123&66",
        "3&100&",
        "3&1&2",
    ],
)
def test_non_integer_differences_are_not_coerced_by_the_executable(tmp_path, processes, delta):
    raw = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 &7\n"
        f"                    1\n\n{delta}\n"
    )
    path = tmp_path / "bad.crx"
    path.write_text(raw)
    with pytest.raises(ValueError, match="invalid CRINEX integer"):
        rp.load(path)
    assert len(processes) == 1


@pytest.mark.parametrize(
    "row",
    [
        b"3&-1254 3&+26154 6&      6",
        b"-1633 -4914  -1683 -39587  1700 -1600   5     5&",
        b" " * 32 + b"G01R02",
        b" " * 41 + b"E02  1J01",
        b"",
    ],
)
def test_valid_indicator_changes_and_satellite_lists_avoid_replay(row):
    assert not _needs_strict_parser(row + b"\n")


def test_modern_lazy_index_defers_compact_measurements_with_external_extra(tmp_path, processes):
    pytest.importorskip("dask.array")
    raw = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n3&-2\n3&1000\n"
        "                    1\n3\n100\n"
        "                    2\n2\ninvalid\n"
    )
    path = tmp_path / "lazy.crx"
    path.write_text(raw)
    data = rp.load_lazy([path], strict=True, interval=2)
    np.testing.assert_equal(data.receiver_clock_offset.values, [-2e-12, 6e-12])
    assert not processes
    with pytest.raises(ValueError, match="invalid CRINEX integer"):
        data.compute(scheduler="synchronous")
    assert len(processes) == 1
