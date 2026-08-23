"""Preserve RINEX storage precision through filtering and re-encoding."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .test_observation_scales import _obs2, _obs3


@pytest.mark.parametrize("revision", ["2.20", "3.05", "4.02"])
@pytest.mark.parametrize("compact", [False, True])
def test_scaled_observation_round_trip_preserves_precision_and_input(tmp_path, revision, compact):
    legacy = revision == "2.20"
    if compact:
        pytest.importorskip("hatanaka")
    text = _obs2() if legacy else _obs3(revision)
    ds = rp.load(StringIO(text), useindicators=True)
    if legacy:
        ds.attrs["marker_type"] = "SPACEBORNE"
    snapshot = ds.copy(deep=True)
    filename = ("sample.19d" if legacy else "sample.crx.gz") if compact else "sample.rnx"
    out = rp.to_rinex_obs(ds, tmp_path / filename)
    xr.testing.assert_identical(ds, snapshot)
    again = rp.load(out, useindicators=True)
    assert again.attrs["version"] == float(revision)
    if legacy:
        assert again.attrs["marker_type"] == "SPACEBORNE"
    xr.testing.assert_equal(again, ds)
    for name in ds.data_vars:
        assert again[name].attrs == ds[name].attrs
    if not compact:
        rows = out.read_text().split("END OF HEADER")[1].splitlines()
        if legacy:
            assert rows[2][16:32] == "      1234.56716"
        else:
            assert rows[2][19:35] == "1203456789.12317"
            assert rows[3][19:35] == "1234567890.12323"


def test_filtered_and_reordered_signals_emit_only_effective_factors(tmp_path):
    ds = rp.load(StringIO(_obs3()), useindicators=True)
    subset = ds[["L1C", "L1Cssi", "L1Clli"]].isel(time=[0], sv=[1, 0])
    out = rp.to_rinex_obs(subset, tmp_path / "only_phase.rnx", version=4)
    records = [
        line[:60].rstrip() for line in out.read_text().splitlines() if "SCALE FACTOR" in line
    ]
    assert records == ["G   10   0", "R  100   0"]
    loaded = rp.load(out, useindicators=True)
    xr.testing.assert_equal(loaded, subset.sortby("sv"))
    assert loaded.L1C.attrs["scale_factors"] == "G=10 R=100"


@pytest.mark.needs_netcdf
def test_netcdf_to_rinex_reconstructs_the_original_storage_scale(tmp_path):
    pytest.importorskip("netCDF4")
    ds = rp.load(StringIO(_obs3()), useindicators=True)
    path = tmp_path / "filtered.nc"
    ds.to_netcdf(path)
    with xr.open_dataset(path) as from_cache:
        out = rp.to_rinex_obs(from_cache, tmp_path / "cached.rnx")
    xr.testing.assert_equal(rp.load(out, useindicators=True), ds)


@pytest.mark.parametrize("n", [12, 13, 24, 25, 101])
def test_scale_record_capacity_and_continuation(tmp_path, n):
    names = [f"{kind}{band}{track}" for kind in "CLDS" for band in "125" for track in "CPWXYMNLSQ"][
        :n
    ]
    fields = {name: (("time", "sv"), [[123.45678]], {"scale_factors": "G=100"}) for name in names}
    fields["S8Z"] = (("time", "sv"), [[54.3]])
    coords = {"time": [np.datetime64("2025-01-01", "ns")], "sv": ["G12"]}
    ds = xr.Dataset(fields, coords=coords)
    out = rp.to_rinex_obs(ds, tmp_path / "many.rnx")
    records = [line for line in out.read_text().splitlines() if "SCALE FACTOR" in line]
    assert all(len(line) == 80 and len(line[10:60].split()) <= 12 for line in records)
    assert [int(r[8:10]) for r in records if r[0] == "G"] == ([n] if n < 100 else [99, n - 99])
    assert rp.rinexheader(out)["scale_factors"] == {"G": dict.fromkeys(names, 100)}
    xr.testing.assert_allclose(rp.load(out), ds, rtol=0, atol=5e-14)


def test_legacy_uses_eight_codes_per_record_and_an_explicit_leo_revision(tmp_path):
    names = ["C1", "L1", "L2", "C2", "D1", "D2", "S1", "S2", "LA", "SA"]
    fields = {name: (("time", "sv"), [[10.0123]], {"scale_factors": "*=10"}) for name in names}
    ds = xr.Dataset(fields, coords={"time": [np.datetime64("2024-01-01", "ns")], "sv": ["G04"]})
    path = rp.to_rinex_obs(ds, tmp_path / "ten.24o", version=2)
    lines = [line for line in path.read_text().splitlines() if "OBS SCALE FACTOR" in line]
    assert [int(line[6:12]) for line in lines] == [8, 2]
    assert rp.rinexheader(path)["version"] == 2.20
    xr.testing.assert_allclose(rp.load(path), ds, rtol=0, atol=5e-15)


@pytest.mark.parametrize(
    "attr",
    ["G=0", "G=7", "E=10", "G=10 G=100", "*=10", "G=1.0", "G=10000", " ", 10, None],
)
def test_invalid_factor_metadata_never_replaces_a_destination(tmp_path, attr):
    ds = rp.load(StringIO(_obs3()))
    ds.L1C.attrs["scale_factors"] = attr
    path = tmp_path / "old.rnx"
    path.write_text("existing data")
    with pytest.raises(ValueError, match="scale_factors"):
        rp.to_rinex_obs(ds, path)
    assert path.read_text() == "existing data"


@pytest.mark.parametrize("physical", [1e9, -1e8, 1e308])
def test_scaled_observations_must_fit_in_the_stored_field(tmp_path, physical):
    ds = rp.load(StringIO(_obs3()))
    ds.L1C.values[0, 0] = physical
    path = tmp_path / "bad.rnx"
    with pytest.raises(ValueError, match="field width"):
        rp.to_rinex_obs(ds, path)
    assert not path.exists()
