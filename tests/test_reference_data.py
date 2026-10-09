"""Check public benchmark manifests without downloading observations."""

from __future__ import annotations

import hashlib
import io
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
        nav = f"BRDC00IGS_R_2018{day}0000_01D_MN.rnx.gz"
        reference.product(tmp_path, nav, True)
        assert seen[-1] == f"RETR /pub/rinex/2018/{day}/{nav}"
        for site in reference.STATIONS:
            source = reference.station_file(tmp_path, site, day, True)
            assert source.read_bytes() == data
            assert seen[-1] == f"RETR /pub/rinex/2018/{day}/{source.name}"
        for site in reference.MET_STATIONS:
            name = f"{site.lower()}{day}0.18m.Z"
            reference.product(tmp_path, name, True)
            assert seen[-1] == f"RETR /pub/met/2018/{day}/{name}"
        station = f"igs18p{gps}.ssc.Z"
        reference.product(tmp_path, station, True)
        assert seen[-1] == f"RETR /pub/products/{gps[:4]}/{station}"
        reference.product(tmp_path, f"cod{gps}.tro.Z", True)
        for i in (day - 1, day, day + 1):
            for ending in ("sp3", "clk"):
                reference.product(tmp_path, f"igs{reference.gps_day(i)}.{ending}.Z", True)


def test_ionosphere_products_require_checksum_and_explicit_download(monkeypatch, tmp_path):
    requested = []

    def download(url, timeout):
        assert timeout > 0
        requested.append(url)
        return io.BytesIO(b"example")

    monkeypatch.setattr(reference, "urlopen", download)
    for name in ["P1C11807.DCB.Z", *(f"CODG{day}0.18I.Z" for day in reference.DAYS)]:
        with pytest.raises(FileNotFoundError):
            reference.product(tmp_path, name, False)
        with pytest.raises(ValueError, match="checksum"):
            reference.product(tmp_path, name, True)
        assert requested[-1] == "https://www.aiub.unibe.ch/download/CODE/2018/" + name
        assert not (tmp_path / name).exists()
        monkeypatch.setitem(reference._FILES, name, hashlib.sha256(b"example").hexdigest())
        assert reference.product(tmp_path, name, True).read_bytes() == b"example"
    assert len(requested) == 2 * (1 + len(reference.DAYS))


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
