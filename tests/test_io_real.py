"""Real-file integration for the high-level I/O surface:

- RINEX 2 and RINEX 3 OBS readers (api.load),
- writer.to_rinex_obs round-trip on a bundled fixture,
- streaming.iter_obs3_epochs vs the bulk OBS3 reader,
- api.batch_convert on a small directory of real files.

Uses fixtures that already ship under tests/data/, so no network
required for this module.
"""

from __future__ import annotations

from contextlib import closing
from itertools import islice

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.streaming import iter_obs3_epochs
from rinexpy.writer import to_rinex_obs

_RINEX2_OBS = "tests/data/14601736.18o"
_RINEX3_OBS = "tests/data/ABMF00GLP_R_20181330000_01D_30S_MO.zip"
_CEDA = "tests/data/CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz"


def test_rinex2_obs_has_expected_observations():
    """Reading a real RINEX 2 OBS file returns sensible measurement vars."""
    ds = rp.load(_RINEX2_OBS)
    assert "L1" in ds.data_vars
    assert "C1" in ds.data_vars or "P1" in ds.data_vars
    assert ds.time.size > 0
    assert ds.sv.size > 0
    # Pseudoranges should be in the typical GNSS receive range.
    c1 = ds["C1"].values
    finite = c1[np.isfinite(c1)]
    if finite.size:
        assert finite.min() > 1.0e7
        assert finite.max() < 5.0e7


def test_rinex3_obs_multi_system_present():
    """ABMF MO file has GPS, GLONASS, Galileo, SBAS together."""
    ds = rp.load(_RINEX3_OBS)
    systems = {str(sv)[0] for sv in ds.sv.values}
    assert {"G", "R", "E"}.issubset(systems), f"expected GPS/GLONASS/Galileo, got {systems}"


def test_rinex3_obs_writer_round_trips_values():
    """Read a real OBS3, write it back, re-read; data on epochs with at
    least one observation should round-trip to mm precision.

    The writer correctly omits epochs that have zero observations for the
    selected systems (this can happen if a multi-system fixture is sliced
    to a single system that wasn't observed at every input epoch).
    """
    src = rp.load(_RINEX3_OBS, use="G")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_path = f"{tmp}/roundtrip.rnx"
        to_rinex_obs(src, out_path, version=3)
        reread = rp.load(out_path)
        # SV set should match.
        assert set(src.sv.values) == set(reread.sv.values)
        # The written file has only the epochs with at least one finite
        # observation across the selected SVs.
        src_epochs_with_data = []
        for ti in range(src.time.size):
            if np.isfinite(src["C1C"].isel(time=ti).values).any():
                src_epochs_with_data.append(src.time.values[ti])
        assert reread.time.size == len(src_epochs_with_data), (
            f"reread has {reread.time.size}, expected {len(src_epochs_with_data)} non-empty epochs"
        )
        # C1C values should round-trip to within mm precision (RINEX OBS
        # stores 3 decimal digits = 1 mm).
        for t in reread.time.values:
            a = src["C1C"].sel(time=t).values
            b = reread["C1C"].sel(time=t).values
            finite = np.isfinite(a) & np.isfinite(b)
            if finite.any():
                err = np.abs(a[finite] - b[finite])
                assert err.max() < 1.0e-2, f"round-trip {err.max():.4f} m"


def test_streaming_matches_bulk_across_real_epochs():
    """Compare every Galileo signal, flag and missing value in a 15-minute window."""
    bulk = rp.load(_CEDA, use="E", useindicators=True)
    with closing(iter_obs3_epochs(_CEDA, use="E", useindicators=True)) as stream:
        epochs = list(islice(stream, 60))
    assert len(epochs) == 60
    for i, (stamp, data) in enumerate(epochs):
        assert np.datetime64(stamp, "ns") == bulk.time.values[i]
        assert set(data.sv.values) <= set(bulk.sv.values)
        assert set(data.data_vars) == set(bulk.data_vars)
        aligned = data.reindex(sv=bulk.sv)
        for name in bulk.data_vars:
            np.testing.assert_array_equal(
                aligned[name].values[0], bulk[name].values[i], err_msg=f"{i=} {name=}"
            )


def test_batch_convert_processes_multi_files(tmp_path, caplog):
    """batch_convert on a 1-element glob should produce a NetCDF output."""
    out = rp.batch_convert(
        "tests/data",
        "demo.10o",
        str(tmp_path),
        verbose=False,
    )
    assert isinstance(out, list)
    if not {"netcdf4", "h5netcdf"}.intersection(xr.backends.list_engines()):
        assert not out and "rinexpy[netcdf]" in caplog.text
        assert not list(tmp_path.iterdir())
        return
    assert len(out) == 1
    with rp.load(out[0]) as nc:
        xr.testing.assert_equal(nc, rp.load("tests/data/demo.10o"))


def test_grouped_export_rejects_netcdf3_only_before_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(xr.backends, "list_engines", lambda: {"scipy": object()})
    with pytest.raises(ValueError, match="netCDF4 or h5netcdf"):
        rp.load("tests/data/demo.10o", out=tmp_path / "demo.nc")
    assert not list(tmp_path.iterdir())


def test_load_dispatch_detects_file_type():
    """rp.load auto-detects OBS vs NAV vs SP3 from the file content."""
    obs = rp.load(_RINEX3_OBS)
    nav = rp.load("tests/data/brdc2800.15n")
    sp3 = rp.load_sp3("tests/data/igs19362.sp3c")

    # OBS dataset has L1C or similar; NAV has clock bias; SP3 has position.
    assert any(v.startswith("L") for v in obs.data_vars)
    assert "SVclockBias" in nav.data_vars
    assert "position" in sp3.data_vars


def test_h5netcdf_only_catalog_reads_groups_once(tmp_path, monkeypatch):
    import sys

    pytest.importorskip("h5netcdf")
    from rinexpy.netcdf import netcdf_info

    path = tmp_path / "archive.nc"
    obs = rp.load("tests/data/demo.10o")
    nav = rp.load("tests/data/demo.10n")
    obs.to_netcdf(path, engine="h5netcdf")
    nav.to_netcdf(path, group="NAV", mode="a", engine="h5netcdf")
    monkeypatch.setitem(sys.modules, "netCDF4", None)

    def unexpected(*args, **kwargs):
        pytest.fail("metadata lookup should not decode the coordinate arrays")

    monkeypatch.setattr(xr, "open_dataset", unexpected)
    info = netcdf_info(path)
    assert info["rinextype"] == ["obs", "nav"]
    assert float(info["version"]) == nav.attrs["version"]


def test_ceda_irregular_cadence_respects_minimum_spacing():
    """Reading 15-minute samples must restart the wait at the last retained record."""
    import gzip
    from decimal import Decimal

    expected = []
    with gzip.open(_CEDA, "rt", encoding="ascii") as source:
        for line in source:
            if not line.startswith(">"):
                continue
            year, month, day, hour, minute, second, flag = line[1:].split()[:7]
            if int(flag) > 1:
                continue
            base = np.datetime64(
                f"{year}-{month.zfill(2)}-{day.zfill(2)}T{hour.zfill(2)}:{minute.zfill(2)}", "ns"
            )
            epoch = base + np.timedelta64(int(Decimal(second) * 1_000_000_000), "ns")
            if not expected or epoch - expected[-1] >= np.timedelta64(15, "m"):
                expected.append(epoch)
    assert len(expected) == 95
    np.testing.assert_array_equal(rp.load(_CEDA, interval=900).time.values, expected)
    chunks = rp.iter_obs_chunks(_CEDA, interval=900, chunk_size=7)
    np.testing.assert_array_equal(np.concatenate([chunk.time.values for chunk in chunks]), expected)
