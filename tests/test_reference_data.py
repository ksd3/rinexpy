"""Check public benchmark manifests without downloading observations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from benchmarks import igs_2018 as reference


def test_all_weekly_files_have_checksums_and_correct_url_paths(monkeypatch, tmp_path):
    seen = []
    data = b"sample"

    class FakeServer:
        def __init__(self, host, timeout):
            assert host == "garner.ucsd.edu" and timeout > 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def login(self):
            pass

        def retrbinary(self, request, write, blocksize):
            assert blocksize > 0
            seen.append(request)
            write(data)

    monkeypatch.setattr(reference, "FTP", FakeServer)
    names = reference._FILES
    assert len(names) == len(reference._MANIFEST.read_text().splitlines())
    assert all(len(digest) == 64 and int(digest, 16) > 0 for digest in names.values())
    assert all(Path(name).name == name for name in names)
    monkeypatch.setattr(reference, "_FILES", dict.fromkeys(names, hashlib.sha256(data).hexdigest()))
    for day in reference.DAYS:
        gps = reference.gps_day(day)
        for site in reference.STATIONS:
            source = reference.station_file(tmp_path, site, day, True)
            assert source.read_bytes() == data
            assert seen[-1] == f"RETR /pub/rinex/2018/{day}/{source.name}"
        station = f"igs18p{gps}.ssc.Z"
        reference.product(tmp_path, station, True)
        assert seen[-1] == f"RETR /pub/products/{gps[:4]}/{station}"
        reference.product(tmp_path, f"cod{gps}.tro.Z", True)
        for i in (day - 1, day, day + 1):
            for ending in ("sp3", "clk"):
                reference.product(tmp_path, f"igs{reference.gps_day(i)}.{ending}.Z", True)


def test_replay_missing_changed_and_reused_inputs(monkeypatch, tmp_path):
    key = "igs14.atx"
    calls = []

    def download(name):
        calls.append(name)
        return b"changed"

    monkeypatch.setattr(reference, "_download", download)
    with pytest.raises(FileNotFoundError):
        reference.product(tmp_path, key, False)
    with pytest.raises(ValueError, match="no reference"):
        reference.product(tmp_path, "../input", True)
    with pytest.raises(ValueError, match="unique station"):
        reference.station_file(tmp_path, "ABMF", 1, True)
    assert not calls
    with pytest.raises(ValueError, match="checksum"):
        reference.product(tmp_path, key, True)
    path = tmp_path / key
    assert calls == [key] and not path.exists()
    path.write_bytes(b"local data")
    with pytest.raises(ValueError, match="checksum"):
        reference.product(tmp_path, key, True)
    assert path.read_bytes() == b"local data" and calls == [key]
    monkeypatch.setitem(reference._FILES, key, hashlib.sha256(b"local data").hexdigest())
    assert reference.product(tmp_path, key, True) == path
    assert calls == [key]
