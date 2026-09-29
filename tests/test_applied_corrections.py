"""RINEX 3/4 header records describing corrections already applied."""

from __future__ import annotations

from io import StringIO

import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.zarr_io import to_zarr

from .conftest import fixture
from .test_observation_scales import _obs3, _record

_DCB = "SYS / DCBS APPLIED"
_PCV = "SYS / PCVS APPLIED"
_GPS = "G CC2NONCC          p1c1bias.hist @ goby.nrl.navy.mil"
_GLO = "R TEST PROGRAM      example.test/receiver/phase corrections"
_ANT = "G PAGES             igs05.atx @ igscb.jpl.nasa.gov"


def _source(version="3.05"):
    header = (
        _record(_GPS, _DCB)
        + _record(_GLO, _DCB)
        + _record(_ANT, _PCV)
        + _record("R", _PCV)
        + _record("", _PCV)
    )
    end = _record("", "END OF HEADER")
    return _obs3(version).replace(end, header + end)


def _check(ds):
    assert ds.attrs["dcbs_applied"] == _GPS + "\n" + _GLO
    assert ds.attrs["pcvs_applied"] == _ANT


@pytest.mark.parametrize("sample", ["obs3.01gage.10o", "obs3.05gage.19o"])
def test_gage_correction_program_and_source(sample):
    ds = rp.load(fixture(sample))
    assert ds.attrs["dcbs_applied"] == _GPS
    assert ds.attrs["pcvs_applied"] == _ANT


@pytest.mark.parametrize("version", ["3.05", "4.02"])
@pytest.mark.parametrize("compact", [False, True])
def test_preserve_applied_corrections_and_signals_in_plain_and_compact_output(
    tmp_path, version, compact
):
    if compact:
        pytest.importorskip("hatanaka")
    stream = StringIO(_source(version))
    header = rp.rinexheader(stream)
    assert header[_DCB] == _GPS.ljust(60) + " " + _GLO.ljust(60)
    assert header["dcbs_applied"] == _GPS + "\n" + _GLO
    ds = rp.load(StringIO(_source(version)), useindicators=True)
    _check(ds)
    path = tmp_path / ("station.crx.gz" if compact else "station.rnx")
    rp.to_rinex_obs(ds, path)
    if not compact:
        records = [line[:60] for line in path.read_text().splitlines() if "APPLIED" in line]
        assert records == [text.ljust(60) for text in [_GPS, _GLO, _ANT]]
    restored = rp.load(path, useindicators=True)
    _check(restored)
    xr.testing.assert_equal(restored, ds)
    for chunk in rp.iter_obs_chunks(path, chunk_size=1):
        _check(chunk)


def test_correction_metadata_follows_system_selection_and_ignores_blank_fields(tmp_path):
    ds = rp.load(StringIO(_source()), use="R", meas="L1C")
    assert ds.attrs["dcbs_applied"] == _GLO
    assert "pcvs_applied" not in ds.attrs
    ds.attrs["dcbs_applied"] = _GPS + "\n" + _GLO
    ds.attrs["pcvs_applied"] = "R"
    out = rp.to_rinex_obs(ds, tmp_path / "selected.rnx")
    assert [line[:60].rstrip() for line in out.read_text().splitlines() if "APPLIED" in line] == [
        _GLO
    ]


@pytest.mark.parametrize("kind", ["netcdf", "zarr"])
def test_cache_preserves_metadata_and_storage_precision(tmp_path, kind):
    ds = rp.load(StringIO(_source()), useindicators=True)
    if kind == "netcdf":
        pytest.importorskip("netCDF4")
        path = tmp_path / "observations.nc"
        ds.to_netcdf(path)
        cached = xr.open_dataset(path)
    else:
        pytest.importorskip("zarr")
        path = to_zarr(ds, tmp_path / "observations.zarr")
        cached = xr.open_zarr(path)
    with cached:
        _check(cached)
        assert cached.L1C.attrs == ds.L1C.attrs
        out = rp.to_rinex_obs(cached, tmp_path / "export.rnx")
    restored = rp.load(out, useindicators=True)
    _check(restored)
    xr.testing.assert_equal(restored, ds)


@pytest.mark.parametrize("label", [_DCB, _PCV])
def test_mid_file_correction_change_is_not_a_static_dataset_attribute(tmp_path, label):
    path = tmp_path / "update.rnx"
    path.write_text(_source() + "> 2019 07 19 00 00 02.0000000  4  1\n" + _record(_GPS, label))
    with pytest.raises(ValueError, match="mid-file changes"):
        rp.load(path)
    with pytest.raises(ValueError, match="mid-file changes"):
        list(rp.iter_obs_chunks(path, chunk_size=1))


@pytest.mark.parametrize("value", [1, "G " + "x" * 59, "GPS invalid", "G program\rtext"])
def test_invalid_correction_payload_rejected_on_write(tmp_path, value):
    ds = rp.load(StringIO(_source()))
    ds.attrs["dcbs_applied"] = value
    with pytest.raises(ValueError, match="DCBS APPLIED"):
        rp.to_rinex_obs(ds, tmp_path / "invalid.rnx")


def test_version_two_does_not_silently_drop_the_correction_state(tmp_path):
    ds = rp.load(fixture("demo.10o"))
    ds.attrs["pcvs_applied"] = _ANT
    with pytest.raises(ValueError, match="RINEX 2 cannot represent SYS / PCVS APPLIED"):
        rp.to_rinex_obs(ds, tmp_path / "legacy.rnx")
