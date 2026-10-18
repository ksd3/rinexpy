"""RINEX 3.02 BDS B1 frequency aliases during export and series assembly."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import lazy
from rinexpy._signals import select_signals
from rinexpy.tools import concat_files

from .test_observation_scales import _cell, _record


def _station(b1="1X", version="3.02", day=19):
    epoch = f"> 2019 07 {day} 00 00 00.0000000  0  2"
    if version == "4.02":
        epoch = epoch.ljust(57) + "52708"
    return (
        _record(f"     {version}           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("G    3 C1X L1X L2X", "SYS / # / OBS TYPES")
        + _record(f"C    5 C{b1} L{b1} D{b1} S{b1} L7I", "SYS / # / OBS TYPES")
        + _record(f"C  100   1 L{b1}")
        + _record("G   10   1 L1X")
        + _record("G 1000   1 L2X")
        + _record(f"  2019     7    {day}     0     0    0.0000000     GPS", "TIME OF FIRST OBS")
        + _record("", "END OF HEADER")
        + epoch
        + "\nG07"
        + _cell(22_222_222.222, "04")
        + _cell(1_020_304_050.607, "16")
        + _cell(1_122_334_455.667, "27")
        + "\nC01"
        + _cell(23_000_000.001, "48")
        + _cell(1_234_567_890.123, "15")
        + _cell(-13.125)
        + _cell(46.125)
        + _cell(234_567.891, " 7")
        + "\n"
    )


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("band", ["1I", "1Q", "1X", "2I", "2Q", "2X"])
def test_export_preserves_b1_frequency_and_shared_signal_columns(tmp_path, version, band):
    obs = rp.load(StringIO(_station(band)), useindicators=True)
    original = obs.copy(deep=True)
    out = rp.to_rinex_obs(obs, tmp_path / "station.rnx", version=version)
    xr.testing.assert_identical(obs, original)
    header = rp.rinexheader(out)
    modern = "2" + band[-1]
    assert set(header["fields"]["G"]) == {"C1X", "L1X", "L2X"}
    assert header["fields"]["C"] == [kind + modern for kind in "CLDS"] + ["L7I"]
    assert header["scale_factors"] == {"G": {"L1X": 10, "L2X": 1000}, "C": {"L" + modern: 100}}
    again = rp.load(out, useindicators=True)
    assert next(s for s in select_signals(obs) if s.sv == "C01").f1_hz == 1561.098e6
    assert next(s for s in select_signals(again) if s.sv == "C01").f1_hz == 1561.098e6
    for system, sv in (("G", "G07"), ("C", "C01")):
        for code, variable in obs.data_vars.items():
            if system not in variable.attrs["systems"]:
                continue
            target = code.replace(band, modern) if system == "C" else code
            np.testing.assert_equal(again[target].sel(sv=sv).values, variable.sel(sv=sv).values)


@pytest.mark.parametrize("suffix", [".crx.gz", ".rnx"])
def test_ambiguous_b1_aliases_do_not_overwrite_each_other(tmp_path, suffix):
    if ".crx" in suffix:
        pytest.importorskip("hatanaka")
    obs = rp.load(StringIO(_station("1I")))
    obs["C2I"] = obs["C1I"] + 1
    obs.C2I.attrs["systems"] = "C"
    path = tmp_path / ("station" + suffix)
    with pytest.raises(ValueError, match="BeiDou B1 has both C1I and C2I"):
        rp.to_rinex_obs(obs, path)
    assert not path.exists()
    again = rp.load(rp.to_rinex_obs(obs.drop_vars("C1I"), path))
    np.testing.assert_equal(again.C2I.values, obs.C2I.values)


def test_modern_b1c_keeps_its_distinct_carrier(tmp_path):
    source = rp.load(StringIO(_station("1X", version="3.05")))
    again = rp.load(rp.to_rinex_obs(source, tmp_path / "modern.rnx"))
    c01 = next(s for s in select_signals(again) if s.sv == "C01")
    assert c01.l1 == "L1X" and c01.f1_hz == 1575.42e6


@pytest.fixture(params=["eager", "lazy"])
def join(request):
    if request.param == "lazy":
        pytest.importorskip("dask.array")
        return rp.load_lazy
    return concat_files


def _paths(tmp_path, *days):
    files = []
    for i, text in enumerate(days):
        p = tmp_path / f"station{i}.rnx"
        p.write_text(text)
        files.append(p)
    return files


@pytest.mark.parametrize("indicators", [True, False])
@pytest.mark.parametrize("version", ["3.05", "4.02"])
def test_mixed_revisions_split_shared_bds_and_gps_columns(
    join, tmp_path, monkeypatch, indicators, version
):
    paths = _paths(tmp_path, _station("1X", version, 20), _station("1X"))
    with monkeypatch.context() as patch:
        patch.setattr(lazy, "load", lambda *a, **k: pytest.fail("loaded deferred data"))
        data = join(paths, useindicators=indicators, strict=True)
        assert data.attrs["version"] == float(version)
        assert data.L1X.attrs["systems"] == data.L2X.attrs["systems"] == "CG"
        assert data.L1X.attrs["scale_factors"] == "C=100 G=10"
        assert data.L2X.attrs["scale_factors"] == "C=100 G=1000"
        if join is rp.load_lazy:
            assert data.L1X.chunks and data.L2X.chunks
    data = data.compute()
    np.testing.assert_equal(data.L1X.sel(sv="C01").values, [np.nan, 1_234_567_890.123 / 100])
    np.testing.assert_equal(data.L2X.sel(sv="C01").values, [1_234_567_890.123 / 100, np.nan])
    np.testing.assert_allclose(data.L1X.sel(sv="G07"), [102_030_405.0607] * 2, atol=2e-8, rtol=0)
    np.testing.assert_allclose(data.L2X.sel(sv="G07"), [1_122_334.455667] * 2, atol=2e-9, rtol=0)
    if indicators:
        np.testing.assert_equal(data.L1Xlli.sel(sv="C01").values, [np.nan, 1])
        np.testing.assert_equal(data.L2Xlli.sel(sv="C01").values, [1, np.nan])
        np.testing.assert_equal(data.C2Xlli.sel(sv="C01").values, [4, np.nan])
        np.testing.assert_equal(data.C1Xlli.sel(sv="G07").values, [0, 0])
        np.testing.assert_equal(data.L2Xssi.sel(sv="G07").values, [7, 7])
    if version == "4.02":
        np.testing.assert_equal(data.time_residual_ps.values, [0, 708])
    path = rp.to_rinex_obs(data, tmp_path / "week.rnx")
    restored = rp.load(path, useindicators=indicators)
    xr.testing.assert_equal(restored, data)


def test_mixed_source_aliases_become_one_continuous_b1i_series(join, tmp_path):
    paths = _paths(tmp_path, _station("1I"), _station("2I", "3.05", 20))
    ds = join(paths, strict=True, use="C", useindicators=True).compute()
    assert "L1I" not in ds
    assert ds.L2I.attrs == {"systems": "C", "scale_factors": "C=100"}
    assert ds.L2Illi.attrs["systems"] == "C"
    np.testing.assert_equal(ds.L2Illi.values[:, 0], [1, 1])
    (pair,) = select_signals(ds)
    assert pair.l1 == "L2I" and pair.f1_hz == 1561.098e6
    np.testing.assert_equal(ds.L2I.values[0], ds.L2I.values[1])


def test_one_revision_preserves_original_aliases(join, tmp_path):
    paths = _paths(tmp_path, _station("1I"), _station("1I", day=20))
    ds = join(paths, strict=True, use="C")
    assert ds.attrs["version"] == 3.02 and "L1I" in ds and "L2I" not in ds
