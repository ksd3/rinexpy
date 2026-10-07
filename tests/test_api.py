"""Tests for the high-level public API in :mod:`rinexpy.api`."""

from __future__ import annotations

import importlib.resources as ir
from datetime import datetime

import pytest

import rinexpy as rp

from .conftest import fixture


def test_load_obs2():
    obs = rp.load(fixture("demo.10o"))
    assert obs.attrs["rinextype"] == "obs"
    assert "C1" in obs.data_vars


def test_load_nav2():
    nav = rp.load(fixture("demo.10n"))
    assert nav.attrs["rinextype"] == "nav"


def test_load_nav3():
    nav = rp.load(fixture("demo_nav3.17n"))
    assert nav.attrs["rinextype"] == "nav"


def test_load_sp3_via_dispatch():
    ds = rp.load(fixture("example1.sp3a"))
    assert "position" in ds.data_vars


def test_load_nc_obs(tmp_path):
    pytest.importorskip("netCDF4")
    out = tmp_path / "out.nc"
    rp.load(fixture("demo.10o"), out=out)
    re = rp.load(out)
    assert "C1" in re.data_vars


def test_load_nc_nav(tmp_path):
    pytest.importorskip("netCDF4")
    out = tmp_path / "out.nc"
    rp.load(fixture("demo.10n"), out=out)
    re = rp.load(out)
    assert "SVclockBias" in re.data_vars


def test_load_nc_both(tmp_path):
    pytest.importorskip("netCDF4")
    out = tmp_path / "out.nc"
    rp.load(fixture("demo.10o"), out=out)
    rp.load(fixture("demo.10n"), out=out)
    both = rp.load(out)
    assert isinstance(both, dict)
    assert "obs" in both and "nav" in both


def test_load_tlim_strings():
    nav = rp.load(
        fixture("CEDA00USA_R_20182100000_01D_MN.rnx.gz"),
        tlim=("2018-07-29T23", "2018-07-29T23:30"),
    )
    times = rp.to_datetime(nav.time)
    assert times == datetime(2018, 7, 29, 23)


def test_load_invalid_tlim_order():
    with pytest.raises(ValueError):
        rp.load(fixture("demo.10o"), tlim=("2018-01-02", "2018-01-01"))


def test_batch_convert(tmp_path):
    pytest.importorskip("netCDF4")
    src = fixture("demo.10o")
    out = tmp_path
    written = rp.batch_convert(src.parent, src.name, out)
    assert len(written) == 1


def test_batch_convert_parallel(tmp_path):
    """Two-worker pool converts the same files as the serial path."""
    pytest.importorskip("netCDF4")
    src_dir = fixture("demo.10o").parent
    out = tmp_path
    written = rp.batch_convert(src_dir, "demo.10o", out, workers=2)
    assert len(written) == 1
    assert written[0].is_file()


def test_batch_convert_workers_zero_uses_all_cpus(tmp_path):
    """workers=0 should pick os.cpu_count() and not error on small input."""
    pytest.importorskip("netCDF4")
    src_dir = fixture("demo.10o").parent
    out = tmp_path
    written = rp.batch_convert(src_dir, "minimal2.10o", out, workers=0)
    assert len(written) == 1


def test_gettime_obs2():
    times = rp.gettime(fixture("demo.10o"))
    assert times.size == 2


def test_gettime_nav3():
    times = rp.gettime(fixture("demo_nav3.17n"))
    assert times.size >= 1


def test_rinexheader_dispatch():
    hdr = rp.rinexheader(fixture("demo.10o"))
    assert hdr["rinextype"] == "obs"


def test_to_datetime():
    obs = rp.load(fixture("demo.10o"))
    t = rp.to_datetime(obs.time)
    assert t.size == 2


def test_importlib_resources_compat():
    """Mimic georinex test pattern using importlib.resources."""
    fn = ir.files(f"{__package__}.data") / "demo.10o"
    obs = rp.load(fn)
    assert obs.C1.size > 0


def test_load_obs4_dispatch_and_netcdf(tmp_path):
    import io

    import numpy as np

    source = io.StringIO(
        "     4.02           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'G    1 C1C':60s}SYS / # / OBS TYPES\n"
        f"{'':60s}END OF HEADER\n"
        "> 2023 01 02 00 00 00.0000001  0  1                      01789\n"
        "G01  12345678.500\n"
    )
    ds = rp.load(source)
    assert ds.C1C.item() == 12345678.5
    assert ds.time.values[0] == np.datetime64("2023-01-02T00:00:00.000000101")
    assert ds.time_residual_ps.item() == 789
    pytest.importorskip("netCDF4")
    out = tmp_path / "exact.nc"
    rp.rinexobs(source, outfn=out)
    with rp.load(out) as restored:
        assert restored.equals(ds)


def test_sp3_load_open_text_and_protect_existing_output(tmp_path):
    import io

    source = fixture("igs19362.sp3c")
    stream = io.StringIO(source.read_text())
    assert rp.load(stream).equals(rp.load_sp3(source))
    pytest.importorskip("netCDF4")
    path = tmp_path / "orbit.nc"
    rp.load(stream, path)
    with pytest.raises(ValueError, match="exists"):
        rp.load(stream, path)
    rp.load(stream, path, overwrite=True)
    assert not stream.closed


@pytest.mark.parametrize("file", ["demo.10n", "demo_nav3.17n"])
def test_load_compact_navigation(file):
    path = fixture(file)
    ds = rp.load(path, records=True)
    assert list(ds.dims) == ["record"]
    assert ds.equals(rp.rinexnav(path, records=True))
    assert ds.sizes["record"] == rp.load(path).SVclockBias.count().item()


def test_load_rejects_record_layout_for_observations():
    with pytest.raises(ValueError, match="navigation"):
        rp.load(fixture("demo.10o"), records=True)


@pytest.mark.parametrize(
    "name", ["obs3.01gage.10o", "ab430140.18o.zip", "demo_nav3.17n", "demo.10n"]
)
def test_dispatch_probes_file_kind_once(name, monkeypatch):
    from rinexpy import api

    calls = []
    real = api.rinexinfo

    def probe(fn):
        calls.append(fn)
        return real(fn)

    monkeypatch.setattr(api, "rinexinfo", probe)
    path = fixture(name)
    rp.load(path)
    assert calls == [path]


@pytest.mark.parametrize("workers", [1, 2])
def test_recursive_batch_preserves_station_directories(tmp_path, workers):
    pytest.importorskip("netCDF4")
    root = tmp_path / "inputs"
    output = tmp_path / "output" / "stations"
    for folder in ("A", "B"):
        folder_path = root / folder
        folder_path.mkdir(parents=True)
        (folder_path / "day.10o").write_bytes(fixture("demo.10o").read_bytes())
    results = rp.batch_convert(root, "**/*.10o", output, workers=workers)
    assert results == [output / f / "day.10o.nc" for f in ("A", "B")]
    assert all(path.is_file() for path in results)


def test_batch_netcdf_preserves_extension_and_protects_collisions(tmp_path):
    pytest.importorskip("netCDF4")
    root = tmp_path / "inputs"
    root.mkdir()
    source = root / "day.10o.nc"
    target = tmp_path / "output"
    rp.load(fixture("demo.10o"), out=source)
    assert rp.batch_convert(root, "*.nc", target) == [target / source.name]
    assert (target / source.name).is_file()
    (root / "day.10o").write_bytes(fixture("demo.10o").read_bytes())
    with pytest.raises(ValueError, match="multiple inputs"):
        rp.batch_convert(root, "*", tmp_path / "new", workers=2)
    with pytest.raises(ValueError, match="replace an input"):
        rp.batch_convert(root, "*", root, workers=2)


def test_batch_single_archive_serializes_workers(tmp_path):
    pytest.importorskip("netCDF4")
    root = tmp_path / "inputs"
    root.mkdir()
    for name in ("demo.10o", "demo.10n"):
        (root / name).write_bytes(fixture(name).read_bytes())
    path = tmp_path / "out" / "day.nc"
    assert rp.batch_convert(root, "*", path, workers=2) == [path, path]
    assert set(rp.rinexinfo(path)["rinextype"]) == {"nav", "obs"}


def test_batch_workers_after_background_threads(tmp_path):
    import multiprocessing as mp
    from concurrent.futures import ThreadPoolExecutor

    from rinexpy.api import _worker_context

    pytest.importorskip("netCDF4")
    directory = tmp_path / "data"
    directory.mkdir()
    for number in range(2):
        (directory / f"{number}.10o").write_bytes(fixture("demo.10o").read_bytes())
    default = mp.get_start_method()
    with ThreadPoolExecutor(max_workers=1) as threads:
        assert threads.submit(lambda: True).result()
        assert _worker_context(None).get_start_method() in ("forkserver", "spawn")
        written = rp.batch_convert(directory, "*.10o", tmp_path / "out", workers=2)
    assert mp.get_start_method() == default
    assert [path.name for path in written] == ["0.10o.nc", "1.10o.nc"]
    for path in written:
        with rp.load(path) as result:
            assert result.sizes["time"] == 2


def test_batch_worker_context_override_is_local(monkeypatch):
    import multiprocessing as mp

    import __main__
    from rinexpy.api import _worker_context

    chosen = mp.get_context("spawn")
    assert _worker_context(chosen) is chosen
    assert _worker_context("spawn") is chosen
    with pytest.raises(ValueError):
        _worker_context("not-a-context")
    monkeypatch.setattr(__main__, "__file__", "<stdin>", raising=False)
    monkeypatch.setattr(mp, "get_context", lambda: chosen)
    assert _worker_context(None) is None
