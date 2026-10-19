"""RINEX signal strength values and integer tracking indicators have distinct units."""

from __future__ import annotations

from io import StringIO

import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.gnssr import reflector_heights
from rinexpy.tools import concat_files

from .conftest import fixture
from .test_observation_scales import _obs3, _record

_LABEL = "SIGNAL STRENGTH UNIT"


def _source(unit, *, version="3.05", day=19):
    text = _obs3(version).replace("19 00 00", f"{day} 00 00")
    if unit is None:
        return text
    end = _record("", "END OF HEADER")
    return text.replace(end, _record(unit, _LABEL) + end)


def test_real_carrier_to_noise_declaration_survives_chunking_and_filtering():
    path = fixture("P43300USA_R_20190012056_17M_15S_MO.crx")
    assert rp.rinexheader(path)[_LABEL].strip() == "DBHZ"
    for chunk in rp.iter_obs_chunks(path, use="G", meas="S", chunk_size=8, useindicators=True):
        for name, var in chunk.data_vars.items():
            if name.endswith(("lli", "ssi")):
                assert "units" not in var.attrs
            else:
                assert var.attrs["units"] == "dB-Hz"


@pytest.mark.parametrize("suffix", [".rnx", ".crx.gz"])
@pytest.mark.parametrize("version", ["3.05", "4.02"])
@pytest.mark.parametrize("unit", ["DBHZ", None, "RAW"])
def test_declared_units_survive_export_without_scaling(tmp_path, unit, version, suffix):
    if ".crx" in suffix:
        pytest.importorskip("hatanaka")
    obs = rp.load(StringIO(_source(unit, version=version)), useindicators=True)
    assert obs.S1C.attrs.get("units") == ("dB-Hz" if unit == "DBHZ" else unit)
    assert obs.S1C.sel(sv="G07").values.tolist() == [45.5, 45.5]
    for name in set(obs.data_vars) - {"S1C"}:
        assert "units" not in obs[name].attrs
    path = rp.to_rinex_obs(obs, tmp_path / ("site" + suffix))
    header = rp.rinexheader(path)
    assert (header.get(_LABEL, "").strip() or None) == unit
    again = rp.load(path, useindicators=True)
    assert again.S1C.attrs == obs.S1C.attrs
    xr.testing.assert_equal(obs, again)
    only_phase = rp.to_rinex_obs(obs[["L1C"]], tmp_path / "phase.rnx")
    assert _LABEL not in rp.rinexheader(only_phase)


def test_receiver_specific_strengths_do_not_enter_reflectometry_as_dbhz():
    obs = rp.load(StringIO(_source("COUNTS")))
    with pytest.raises(ValueError, match="dB-Hz"):
        reflector_heights(obs)


@pytest.mark.parametrize("storage", ["netcdf", "zarr"])
def test_storage_roundtrip_keeps_declared_units(tmp_path, storage):
    obs = rp.load(StringIO(_source("DBHZ")), useindicators=True)
    if storage == "netcdf":
        pytest.importorskip("netCDF4")
        path = tmp_path / "daily.nc"
        obs.to_netcdf(path)
        saved = xr.open_dataset(path)
    else:
        pytest.importorskip("zarr")
        from rinexpy.zarr_io import to_zarr

        saved = xr.open_zarr(to_zarr(obs, tmp_path / "daily.zarr"))
    with saved:
        assert saved.S1C.attrs["units"] == "dB-Hz"
        out = rp.to_rinex_obs(saved, tmp_path / "export.rnx")
    assert rp.rinexheader(out)[_LABEL].strip() == "DBHZ"
    xr.testing.assert_equal(rp.load(out, useindicators=True), obs)


@pytest.mark.parametrize("unit", [100, "DBHZ\n", "RAW\x00", "U" * 21])
def test_bad_unit_cannot_write_an_invalid_header(tmp_path, unit):
    data = rp.load(StringIO(_source(None)))
    data.S1C.attrs["units"] = unit
    with pytest.raises(ValueError, match=_LABEL):
        rp.to_rinex_obs(data, tmp_path / "bad.rnx")


def test_single_header_declaration_covers_all_strengths(tmp_path):
    data = rp.load(StringIO(_source("DBHZ")))
    data["S2C"] = data.S1C.copy()
    data.S2C.attrs["units"] = "dB Hz"
    path = rp.to_rinex_obs(data, tmp_path / "site.rnx")
    assert path.read_text().count(_LABEL) == 1
    assert rp.load(path).S2C.attrs["units"] == "dB-Hz"
    for unit in (None, "VOLTS"):
        data.S2C.attrs["units"] = unit
        with pytest.raises(ValueError, match="must agree"):
            rp.to_rinex_obs(data, tmp_path / "site.rnx")


def test_mid_file_unit_change_cannot_use_a_single_column_label():
    source = _source("DBHZ") + "> 2019 07 19 00 00 02.0000000  4  1\n" + _record("RAW", _LABEL)
    with pytest.raises(ValueError, match=_LABEL):
        rp.load(StringIO(source))


@pytest.mark.parametrize("lazy", [False, True])
def test_combined_signal_units_reflect_only_contributing_days(tmp_path, lazy):
    if lazy:
        pytest.importorskip("dask.array")
    join = rp.load_lazy if lazy else concat_files
    paths = [tmp_path / "day1.rnx", tmp_path / "day2.rnx"]
    paths[0].write_text(_source("DBHZ"))
    paths[1].write_text(_source("dB-Hz", day=20))
    assert join(paths).S1C.attrs["units"] == "dB-Hz"
    paths[1].write_text(_source(None, day=20))
    assert "units" not in join(paths).S1C.attrs
    paths[1].write_text(_source("COUNTS", day=20))
    with pytest.raises(ValueError, match="SIGNAL STRENGTH UNIT for S1C"):
        join(paths)
    selected = join(paths, strict=True, tlim=("2019-07-20", "2019-07-21"))
    assert selected.S1C.attrs["units"] == "COUNTS"
    assert "S1C" not in join(paths, meas="C", strict=True)
    paths[1].write_text(_source("COUNTS"))
    assert join(paths, strict=True).S1C.attrs["units"] == "dB-Hz"
