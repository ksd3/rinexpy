"""GLONASS code/phase alignment in RINEX 3.05 section 5.2.16."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.tools import concat_files

from .conftest import fixture
from .test_observation_scales import _cell, _record

_LABEL = "GLONASS COD/PHS/BIS"
_BIAS = "glonass_code_phase_bias_m"
_ABMF = "ABMF00GLP_R_20181330000_01D_30S_MO.zip"
_VALUES = " C1C  -10.000 C1P  -10.123 C2C  -10.432 C2P  -10.634"


def _source(biases=_VALUES, day=19, version="3.05"):
    return (
        _record(f"     {version}           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("G    2 C1C L1C", "SYS / # / OBS TYPES")
        + _record("R    8 C1C L1C C1P L1P C2C L2C C2P L2P", "SYS / # / OBS TYPES")
        + _record("  1 R03 -7", "GLONASS SLOT / FRQ #")
        + (_record(biases, _LABEL) if biases is not None else "")
        + _record("", "END OF HEADER")
        + f"> 2019 07 {day} 00 00 00.0000000  0  2\n"
        + "G01"
        + _cell(23_456_789.012)
        + _cell(123_456.789, "16")
        + "\nR03"
        + "".join(_cell(v, "07") for v in range(100, 108))
        + "\n"
    )


def test_real_nonzero_and_zero_corrections_are_retained_on_selected_pairs():
    header = rp.rinexheader(fixture(_ABMF))
    assert header[_BIAS] == {"C1C": -71.940, "C2P": -71.940}
    day = rp.load(fixture(_ABMF), meas="L", use="R")
    assert day.L1C.attrs[_BIAS] == day.L2P.attrs[_BIAS] == -71.940
    first, empty, last = rp.iter_obs_chunks(fixture(_ABMF), chunk_size=1, use="R", meas="C")
    assert not empty.sizes["sv"]
    for chunk in (first, last):
        assert chunk.C1C.attrs[_BIAS] == chunk.C2P.attrs[_BIAS] == -71.940
    zero = rp.load(fixture("obs3.05gage.19o"), useindicators=True)
    assert zero.L1P.attrs[_BIAS] == zero.C2C.attrs[_BIAS] == 0
    for name in ("L1Plli", "C2Cssi", "D2C", "S1P", "L3X"):
        assert _BIAS not in zero[name].attrs
    gps = rp.load(fixture(_ABMF), use="G")
    assert _BIAS not in gps.L1C.attrs


@pytest.mark.parametrize("suffix", [".rnx", ".crx.gz"])
def test_no_double_application_on_read_write_and_measurement_selection(tmp_path, suffix):
    if ".crx" in suffix:
        pytest.importorskip("hatanaka")
    obs = rp.load(StringIO(_source()), useindicators=True)
    unlabelled = rp.load(StringIO(_source(None)), useindicators=True)
    xr.testing.assert_equal(obs, unlabelled)
    assert obs.L1C.sel(sv="R03").item() == 101
    assert obs.L2P.attrs[_BIAS] == obs.C2P.attrs[_BIAS] == -10.634
    path = rp.to_rinex_obs(obs, tmp_path / ("station" + suffix))
    header = rp.rinexheader(path)
    assert header[_LABEL].rstrip() == _VALUES
    restored = rp.load(path, useindicators=True)
    xr.testing.assert_equal(restored, obs)
    for name in obs:
        assert restored[name].attrs == obs[name].attrs
    partial = rp.to_rinex_obs(obs[["L1C", "C2P"]], tmp_path / "part.rnx")
    assert rp.rinexheader(partial)[_LABEL].rstrip() == " C1C  -10.000 C2P  -10.634"
    gps = rp.load(StringIO(_source()), use="G")
    assert _LABEL not in rp.rinexheader(rp.to_rinex_obs(gps, tmp_path / "gps.rnx"))


@pytest.mark.parametrize("payload", [None, "", " C1C    0.000"])
def test_unknown_is_not_zero(tmp_path, payload):
    data = rp.load(StringIO(_source(payload)))
    assert _BIAS not in data.L2P.attrs
    if payload:
        assert data.L1C.attrs[_BIAS] == 0
    else:
        assert _BIAS not in data.L1C.attrs
    path = rp.to_rinex_obs(data, tmp_path / "site.rnx")
    assert rp.rinexheader(path)[_LABEL].rstrip() == (payload or "")


@pytest.mark.parametrize("payload", [" C1C NaN", " C1C 0 C1C 2", " C3X 1", " C1P", " C2P -0.0001"])
def test_bad_annotation_keeps_raw_header_but_does_not_change_measurements(payload, caplog):
    data = rp.load(StringIO(_source(payload)))
    assert _BIAS not in data.L1C.attrs
    assert "invalid GLONASS code/phase metadata" in caplog.text
    assert rp.rinexheader(StringIO(_source(payload)))[_LABEL].rstrip() == payload
    xr.testing.assert_equal(data, rp.load(StringIO(_source(None))))


@pytest.mark.parametrize("bad", [np.inf, "1.000", False, 1.0001, -1000, -11.000])
def test_invalid_or_conflicting_biases_are_rejected_on_write(tmp_path, bad):
    data = rp.load(StringIO(_source()))
    data.C1C.attrs[_BIAS] = bad
    with pytest.raises(ValueError, match=_LABEL):
        rp.to_rinex_obs(data, tmp_path / "bad.rnx")


def test_deprecated_in_version_four_and_static_within_version_three(tmp_path):
    event = "> 2019 07 19 00 00 02.0000000  4  1\n" + _record(_VALUES, _LABEL)
    with pytest.raises(ValueError, match="mid-file"):
        rp.load(StringIO(_source() + event))
    modern = rp.load(StringIO(_source(version="4.02") + event))
    assert _BIAS not in modern.L1C.attrs
    path = rp.to_rinex_obs(rp.load(StringIO(_source())), tmp_path / "modern.rnx", version=4)
    assert _LABEL not in rp.rinexheader(path)


@pytest.mark.parametrize("storage", ["netcdf", "zarr"])
def test_cached_glonass_phase_correction_round_trip(tmp_path, storage):
    obs = rp.load(fixture(_ABMF), use="R")
    if storage == "netcdf":
        pytest.importorskip("netCDF4")
        file = tmp_path / "obs.nc"
        obs.to_netcdf(file)
        cached = xr.open_dataset(file)
    else:
        pytest.importorskip("zarr")
        from rinexpy.zarr_io import to_zarr

        cached = xr.open_zarr(to_zarr(obs, tmp_path / "obs.zarr"))
    with cached:
        assert cached.L1C.attrs[_BIAS] == -71.940
        out = rp.to_rinex_obs(cached, tmp_path / "out.rnx")
    restored = rp.load(out)
    assert restored.C2P.attrs[_BIAS] == -71.940
    xr.testing.assert_equal(obs.sel(time=restored.time), restored)


@pytest.mark.parametrize("lazy", [False, True])
def test_join_only_reports_unambiguous_glonass_biases(tmp_path, lazy, caplog):
    if lazy:
        pytest.importorskip("dask.array")
    join = rp.load_lazy if lazy else concat_files
    paths = [tmp_path / "a.rnx", tmp_path / "b.rnx"]
    paths[0].write_text(_source())
    paths[1].write_text(_source(_VALUES.replace("-10.000", "-11.200"), day=20))
    joined = join(paths)
    assert _BIAS not in joined.L1C.attrs and _BIAS not in joined.C1C.attrs
    assert "GLONASS COD/PHS/BIS varies" in caplog.text
    assert joined.L2P.attrs[_BIAS] == -10.634
    paths[1].write_text(_source(None, day=20))
    assert _BIAS not in join(paths).L2P.attrs
    assert join(paths, tlim=("2019-07-19", "2019-07-19T01:00:00")).L2P.attrs[_BIAS] == -10.634
    paths[1].write_text(_source(None, day=20, version="4.02"))
    assert _BIAS not in join(paths).L2P.attrs
