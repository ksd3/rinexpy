"""Receiver offsets, including the 4.02 picosecond remainder."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp


def _observations():
    times = np.array(["2025-01-01", "2025-01-01T00:00:01"], dtype="datetime64[ns]")
    dims = ("time", "sv")
    return xr.Dataset(
        {
            "C1C": (dims, [[23000000, 22000000], [0, 22000001]], {"units": "m"}),
            "L1C": (dims[::-1], [[-530.0, np.nan], [120.0, 240.0]]),
            "L1Clli": (dims, [[0, 1], [0, 2]]),
            "D1C": (dims, [[0, -1], [2, 3]]),
            "S1C": (dims, [[40, 42], [30, 28]]),
        },
        coords={
            "time": ("time", times, {"label": "receiver time"}),
            "sv": ["G01", "R01"],
            "receiver_clock_offset": ("time", [0.003, -0.002]),
            "epoch_flag": ("time", [1, 0]),
        },
        attrs={"version": 3.05, "time_offset": [0.1], "glonass_slot_freq": "1 R01 -4"},
    )


def test_receiver_clock_table5_and_undo():
    obs = _observations()
    before = obs.copy(deep=True)
    result = rp.apply_receiver_clock(obs, drift_s_s=1e-8)
    freq = np.array([1575.42e6, 1602e6 - 4 * 562500])
    np.testing.assert_array_equal(result.time.values, obs.time.values + np.array([-3, 2], "m8[ms]"))
    np.testing.assert_allclose(result.C1C[0], obs.C1C[0] - 0.003 * 299792458)
    assert result.C1C.values[1, 0] == 0
    assert result.C1C.values[1, 1] == pytest.approx(22000001 + 0.002 * 299792458)
    np.testing.assert_allclose(result.L1C[:, 0], obs.L1C[:, 0] - freq * 0.003)
    assert np.isnan(result.L1C.values[0, 1])
    np.testing.assert_allclose(result.D1C, obs.D1C.values - freq * 1e-8)
    np.testing.assert_array_equal(result.L1Clli, obs.L1Clli)
    np.testing.assert_array_equal(result.S1C, obs.S1C)
    np.testing.assert_array_equal(result.epoch_flag, [1, 0])
    assert result.time.attrs == obs.time.attrs
    assert result.C1C.attrs == {"units": "m"}
    assert result.attrs["interval"] == pytest.approx(1.005)
    assert result.attrs["time_offset"] == [0.003, -0.002]
    assert result.attrs["receiver_clock_offset_applied"] == 1
    xr.testing.assert_identical(obs, before)
    restored = rp.apply_receiver_clock(result, undo=True)
    assert restored.attrs["receiver_clock_offset_applied"] == 0
    np.testing.assert_array_equal(restored.time, obs.time)
    for name in obs.data_vars:
        np.testing.assert_allclose(restored[name], obs[name], rtol=0, atol=1e-8)
    with pytest.raises(ValueError, match="already"):
        rp.apply_receiver_clock(result)
    with pytest.raises(ValueError, match="not been"):
        rp.apply_receiver_clock(obs, undo=True)


def test_receiver_clock_legacy_and_single_satellite():
    obs = _observations().sel(sv="G01").drop_vars("receiver_clock_offset")
    obs["P2"] = obs.C1C
    obs.attrs["time_offset"] = [1e-6, 2e-6]
    corrected = rp.apply_receiver_clock(obs)
    assert corrected.P2.values[0] == pytest.approx(23000000 - 299.792458)
    assert corrected.L1C.values[0] == pytest.approx(-530.0 - 1575.42)
    np.testing.assert_array_equal(corrected.D1C, obs.D1C)
    del obs.attrs["time_offset"]
    with pytest.raises(ValueError, match="missing"):
        rp.apply_receiver_clock(obs)


def test_receiver_clock_glonass_and_empty_columns():
    obs = _observations()
    del obs.attrs["glonass_slot_freq"]
    with pytest.raises(ValueError, match="frequency for R01"):
        rp.apply_receiver_clock(obs)
    obs.L1C.values[1] = [0, np.nan]
    assert rp.apply_receiver_clock(obs).L1C.values[1, 0] == 0
    with pytest.raises(ValueError, match="frequency for R01"):
        rp.apply_receiver_clock(obs, drift_s_s=1e-7)
    obs.coords["sv"] = ["C01", "R01"]
    obs.attrs["version"] = 3.02
    assert rp.apply_receiver_clock(obs).L1C.values[0, 0] == pytest.approx(-530 - 1561.098e6 * 0.003)


def test_receiver_clock_picosecond_borrow_and_carry():
    obs = _observations()
    obs.coords["time_residual_ps"] = ("time", [123, 910])
    corrected = rp.apply_receiver_clock(obs, [125e-12, -190e-12])
    np.testing.assert_array_equal(
        corrected.time.values, obs.time.values + np.array([-1, 1], "m8[ns]")
    )
    np.testing.assert_array_equal(corrected.time_residual_ps, [998, 100])
    restored = rp.apply_receiver_clock(corrected, undo=True)
    np.testing.assert_array_equal(restored.time_residual_ps, [123, 910])
    np.testing.assert_array_equal(restored.time, obs.time)
    with pytest.raises(ValueError, match="time_residual_ps"):
        rp.apply_receiver_clock(obs, obs.receiver_clock_offset.drop_vars("time_residual_ps"))


def test_receiver_clock_written_flag_and_epochs(tmp_path):
    obs = _observations().sel(sv=["G01"])
    corrected = rp.apply_receiver_clock(obs)
    loaded = rp.rinexobs(rp.to_rinex_obs(corrected, tmp_path / "clock.rnx"))
    np.testing.assert_array_equal(loaded.time, corrected.time)
    np.testing.assert_array_equal(loaded.receiver_clock_offset, corrected.receiver_clock_offset)
    assert loaded.attrs["receiver_clock_offset_applied"] == 1


@pytest.mark.parametrize("bad", [[0, np.nan], [np.inf, 0], [0], [False, True], "s", 1e7])
def test_receiver_clock_invalid(bad):
    with pytest.raises(ValueError, match="receiver"):
        rp.apply_receiver_clock(_observations(), bad)


def test_receiver_clock_wrong_order_or_overflow():
    obs = _observations()
    with pytest.raises(ValueError, match="increasing"):
        rp.apply_receiver_clock(obs, [0, 1])
    with pytest.raises(ValueError, match="match observation times"):
        rp.apply_receiver_clock(obs, obs.receiver_clock_offset[::-1])
    obs = obs.isel(time=[0]).assign_coords(time=np.array([np.iinfo("i8").max], "datetime64[ns]"))
    with pytest.raises(ValueError, match="outside"):
        rp.apply_receiver_clock(obs, -1e-9)


def _grid_observations():
    obs = _observations().drop_vars("receiver_clock_offset")
    del obs.attrs["time_offset"]
    return obs


def test_align_receiver_clock():
    obs = _grid_observations()
    nominal = obs.time.values.copy()
    obs.coords["time"] = nominal + np.array([3, -2], "m8[ms]")
    obs.coords["time_residual_ps"] = ("time", [235, 778])
    aligned = rp.align_receiver_clock(obs, 0.2, max_offset_s=0.004)
    np.testing.assert_array_equal(aligned.time, nominal)
    np.testing.assert_array_equal(aligned.time_residual_ps, [0, 0])
    np.testing.assert_allclose(
        aligned.receiver_clock_offset, [0.003000000235, -0.001999999222], rtol=0, atol=1e-15
    )
    restored = rp.apply_receiver_clock(aligned, undo=True)
    np.testing.assert_array_equal(restored.time, obs.time)
    np.testing.assert_array_equal(restored.time_residual_ps, obs.time_residual_ps)
    with pytest.raises(ValueError, match="exceeds"):
        rp.align_receiver_clock(obs, 0.2, max_offset_s=0.003)


def test_alignment_refuses_conflicts():
    with pytest.raises(ValueError, match="recorded"):
        rp.align_receiver_clock(_observations(), 1, max_offset_s=0.1)
    with pytest.raises(ValueError, match="increasing"):
        rp.align_receiver_clock(_grid_observations(), 4, max_offset_s=1)
    with pytest.raises(ValueError, match="halfway"):
        rp.align_receiver_clock(_grid_observations(), 2, max_offset_s=1)


@pytest.mark.parametrize("interval,limit", [(0, 0), (1, -0.1), (1, 0.51), (1.1e-9, 0), (np.nan, 0)])
def test_alignment_invalid(interval, limit):
    with pytest.raises(ValueError, match=r"interval_s|max_offset_s"):
        rp.align_receiver_clock(_grid_observations(), interval, max_offset_s=limit)


def test_join_clock_drift_and_reset_decisions_after_overlap():
    from rinexpy.tools import _combine_products

    obs = _observations().assign_attrs(rinextype="obs")
    with_rate = rp.apply_receiver_clock(obs, drift_s_s=[1e-9, 2e-9])
    with_rate.coords["receiver_clock_reset"] = ("time", [True, False])
    without = rp.apply_receiver_clock(obs)
    before = without.copy(deep=True)
    join = _combine_products([without, with_rate], dim="time", strict=True)
    assert "receiver_clock_drift" not in join.coords
    np.testing.assert_array_equal(join.receiver_clock_reset, False)
    np.testing.assert_array_equal(join.D1C, without.D1C)
    xr.testing.assert_identical(without, before)
    early = with_rate.isel(time=[0])
    late = with_rate.isel(time=[1]).drop_vars("receiver_clock_reset")
    join = _combine_products([late, early], dim="time", strict=True)
    np.testing.assert_array_equal(join.receiver_clock_reset, [True, False])
    np.testing.assert_array_equal(join.receiver_clock_drift, [1e-9, 2e-9])
    np.testing.assert_allclose(rp.apply_receiver_clock(join, undo=True).D1C, obs.D1C, atol=1e-12)
    with pytest.raises(ValueError, match="drift corrections"):
        _combine_products([early, without], dim="time", strict=False)


def test_join_clock_rate_metadata_from_netcdf(tmp_path):
    pytest.importorskip("netCDF4")
    from rinexpy.tools import concat_files

    obs = _observations().assign_attrs(rinextype="obs")
    first = rp.apply_receiver_clock(obs.isel(time=[0]), drift_s_s=1e-8)
    second = rp.apply_receiver_clock(obs.isel(time=[1]))
    first.to_netcdf(tmp_path / "first.nc")
    second.to_netcdf(tmp_path / "second.nc")
    with pytest.raises(ValueError, match="drift corrections"):
        concat_files([tmp_path / "first.nc", tmp_path / "second.nc"])
