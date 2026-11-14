"""GPS time differences with moving, rotating receivers and interrupted arcs."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.multifreq import LAMBDA_L1
from rinexpy.tdcp import _solve

from .conftest import fixture

_C = 299792458.0


def _track():
    """Generate measurements with independent reception-frame flight iterations."""
    data = rp.rinexobs(fixture("14601736.18o"), use="G")
    nav = rp.rinexnav(fixture("14601736.18n"), use="G", records=True)
    labels = data.sv.values
    dt = np.arange(11)
    times = data.time.values[1] + dt * np.timedelta64(1, "s")
    xyz = np.asarray(data.attrs["position"]) + dt[:, None] * [5.5, -22.25, 8.0]
    clock = (0.003 + dt * 1.2e-7)[:, None]
    tau = np.full((len(times), len(labels)), 0.07)
    for _ in range(7):
        tx = times[:, None] - np.rint((tau + clock) * 1e9).astype("timedelta64[ns]")
        state = rp.broadcast_state(nav, labels, tx)
        angle = 7.2921151467e-5 * tau
        x, y, z = xyz.T[:, :, None]
        rx = np.stack(
            (
                x * np.cos(angle) - y * np.sin(angle),
                x * np.sin(angle) + y * np.cos(angle),
                np.broadcast_to(z, tau.shape),
            ),
            axis=-1,
        )
        tau = np.linalg.norm(rx - state["position_m"], axis=-1) / _C
    pr = _C * (tau + clock - state["clock_bias_s"] + state["tgd_s"])
    carrier = pr / LAMBDA_L1 + np.arange(len(labels)) * 132
    obs = xr.Dataset(
        {
            "C1C": (("time", "sv"), pr),
            "L1C": (("time", "sv"), carrier),
            "L1Clli": (("time", "sv"), np.zeros_like(pr)),
        },
        coords={"time": times, "sv": labels},
        attrs={"time_system": "GPS", "version": 3.05},
    )
    return obs, nav, xyz


def test_tdcp_moving_receiver_and_clock():
    obs, nav, xyz = _track()
    snapshot = obs.copy(deep=True)
    out = rp.tdcp_from_rinex(obs, nav, receiver_ecef_m=xyz, apply_tropo=False)
    xr.testing.assert_identical(obs, snapshot)
    assert out.status.values[0] == "no_previous_epoch"
    assert np.isnan(out.velocity_m_s[0]).all()
    assert (out.status.values[1:] == "ok").all()
    np.testing.assert_allclose(out.displacement_m[1:], np.diff(xyz, axis=0), rtol=0, atol=2e-6)
    np.testing.assert_allclose(out.clock_change_s[1:], 1.2e-7, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(out.velocity_enu_m_s[1:], axis=1),
        np.linalg.norm(out.velocity_m_s[1:], axis=1),
        rtol=1e-12,
    )
    assert out.n_used.values[-1] == 6
    assert set(out.phase_l1.values) == {"L1C"}
    estimated = rp.tdcp_from_rinex(obs, nav, apply_tropo=False)
    np.testing.assert_allclose(estimated.velocity_m_s[1:], np.diff(xyz, axis=0), atol=0.002)


def test_tdcp_slips_half_cycles_resets_and_missing_labels():
    obs, nav, xyz = _track()
    obs.L1Clli.values[2, 0] = 1
    obs.L1Clli.values[3, 1] = 2
    obs.L1C.values[2:, 0] += 100
    obs.coords["epoch_flag"] = ("time", np.arange(len(xyz)) == 5)
    obs.coords["receiver_clock_reset"] = ("time", np.arange(len(xyz)) == 6)
    obs.L1C.values[8, 3] = np.nan
    flags = {str(obs.sv.values[0]): np.arange(len(xyz)) == 7}
    out = rp.tdcp_from_rinex(obs, nav, receiver_ecef_m=xyz, apply_tropo=False, slip_masks=flags)
    np.testing.assert_array_equal(out.n_used, [0, 6, 5, 5, 5, 0, 0, 5, 5, 5, 6])
    assert not out.used.values[7, 0] and not out.used.values[2, 0]
    assert not out.used.values[8, 3] and not out.used.values[9, 3]
    assert np.isnan(out.velocity_m_s[5:7]).all()
    assert np.all(out.status.values[5:7] == "insufficient_satellites")
    with pytest.raises(ValueError, match="unknown"):
        rp.tdcp_from_rinex(obs, nav, slip_masks={"G97": flags[obs.sv.values[0]]})


def test_tdcp_screens_large_unflagged_slips_and_allows_four_if_requested():
    obs, nav, xyz = _track()
    obs.L1C.values[3:, 3] += 30
    options = {"apply_tropo": False, "receiver_ecef_m": xyz}
    out = rp.tdcp_from_rinex(obs, nav, **options)
    assert out.excluded.values[3, 3]
    assert out.n_used.values[3] == 5
    np.testing.assert_allclose(out.displacement_m[3], xyz[3] - xyz[2], atol=2e-6)
    strict = rp.tdcp_from_rinex(obs, nav, max_exclusions=0, **options)
    assert strict.status.values[3] == "residual_limit" and np.isnan(strict.velocity_m_s[3]).all()
    four = obs.isel(sv=[0, 1, 2, 4])
    assert not rp.tdcp_from_rinex(four, nav, **options).n_used.values.any()
    unchecked = rp.tdcp_from_rinex(four, nav, max_residual_m=None, **options)
    np.testing.assert_array_equal(unchecked.n_used.values[1:], 4)


def test_tdcp_gaps_and_receiver_alignment():
    obs, nav, xyz = _track()
    keep = [0, 1, 2, 4, 5, 6]
    short = obs.isel(time=keep)
    short.coords["time_residual_ps"] = ("time", np.arange(len(keep)))
    track = xr.DataArray(
        xyz[keep],
        dims=("time", "ECEF"),
        coords={"time": short.time, "ECEF": ["x", "y", "z"]},
        attrs={"units": "m"},
    )
    track.coords["time_residual_ps"] = short.time_residual_ps.variable
    track.values[4] = np.nan
    out = rp.tdcp_from_rinex(short, nav, receiver_ecef_m=track)
    assert out.status.values[3] == "gap"
    assert out.status.values[4] == "ok" and out.status.values[5] == "no_receiver_position"
    np.testing.assert_array_equal(out.time_residual_ps, short.time_residual_ps)
    assert out.interval_s.values[1] == pytest.approx(1.000000000001, abs=1e-15)
    with pytest.raises(ValueError, match="times"):
        rp.tdcp_from_rinex(short, nav, receiver_ecef_m=track[::-1])
    with pytest.raises(ValueError, match="time_residual_ps"):
        rp.tdcp_from_rinex(short, nav, receiver_ecef_m=track.drop_vars("time_residual_ps"))
    with pytest.raises(ValueError, match="metres"):
        rp.tdcp_from_rinex(short, nav, receiver_ecef_m=track.assign_attrs(units="km"))


def test_tdcp_paths_and_receiver_label_errors():
    obs, nav = fixture("14601736.18o"), fixture("14601736.18n")
    out = rp.tdcp_from_rinex(obs, nav)
    np.testing.assert_array_equal(out.n_used, [0, 5, 5])
    data = rp.rinexobs(obs)
    with pytest.raises(ValueError, match="two epochs"):
        rp.tdcp_from_rinex(data.isel(time=[1]), nav)
    with pytest.raises(ValueError, match="GPS"):
        rp.tdcp_from_rinex(data.assign_attrs(time_system="UTC"), nav)
    with pytest.raises(ValueError, match="matching"):
        rp.tdcp_from_rinex(data.drop_vars("L1"), nav)
    with pytest.raises(ValueError, match="unique"):
        rp.tdcp_from_rinex(data.isel(sv=[0, 0]), nav)
    for opts in (
        {"max_exclusions": -1},
        {"max_residual_m": np.nan},
        {"elevation_mask_deg": 90},
        {"code": "C2P"},
        {"receiver_ecef_m": (0, 0, 0)},
        {"max_gap_s": -1},
    ):
        with pytest.raises(ValueError):
            rp.tdcp_from_rinex(obs, nav, **opts)


def test_tdcp_unobservable_geometry_and_large_batch():
    directions = np.tile(np.eye(3)[[0, 1, 2, 1, 2, 1]], (4100, 1, 1))
    changes = np.ones(directions.shape[:2])
    result, _, used, _, status = _solve(directions, changes, changes * 2e7, 0.1, 1)
    assert not used.any() and np.isnan(result).all() and (status == "rank_deficient").all()


def test_tdcp_uses_one_clock_at_a_message_handover():
    obs, nav, xyz = _track()
    start = float((obs.time.values[0] - np.datetime64("2018-06-17")) / np.timedelta64(1, "s"))
    nav.TransTime.values[:] = start - 100
    later = nav.copy(deep=True)
    later.TransTime.values[:] = start + 2.5
    later.SVclockBias.values[:] += np.arange(nav.sizes["record"]) * 1e-6
    updated = xr.concat([nav, later], dim="record")
    # The upload is between samples 2 and 3. Choosing two broadcasts
    # would inject hundreds of metres into this displacement.
    motion = rp.tdcp_from_rinex(
        obs, updated, receiver_ecef_m=xyz, selection="available", apply_tropo=False
    )
    assert motion.n_used.values[3] == 6
    np.testing.assert_allclose(motion.displacement_m[3], xyz[3] - xyz[2], rtol=0, atol=2e-6)


def test_longer_lag_maintains_intermediate_lock_and_true_span():
    obs, nav, xyz = _track()
    obs.L1Clli.values[4, 0] = 1
    obs.L1C.values[4:, 0] += 400
    out = rp.tdcp_from_rinex(obs, nav, receiver_ecef_m=xyz, apply_tropo=False, lag=3)
    np.testing.assert_array_equal(out.n_used, [0, 0, 0, 6, 5, 5, 5, 6, 6, 6, 6])
    np.testing.assert_allclose(out.displacement_m[3:], xyz[3:] - xyz[:-3], atol=2e-6, rtol=0)
    np.testing.assert_allclose(out.velocity_m_s[3:], (xyz[3:] - xyz[:-3]) / 3, atol=2e-6, rtol=0)
    shortened = np.delete(np.arange(len(xyz)), 7)
    trimmed = obs.isel(time=shortened)
    gap = rp.tdcp_from_rinex(trimmed, nav, lag=3, receiver_ecef_m=xyz[shortened], apply_tropo=False)
    assert (gap.status.values[-3:] == "gap").all()
    np.testing.assert_array_equal(gap.interval_s.values[-3:], [4, 4, 4])
    allowed = rp.tdcp_from_rinex(
        trimmed, nav, lag=3, max_gap_s=2, receiver_ecef_m=xyz[shortened], apply_tropo=False
    )
    np.testing.assert_allclose(allowed.velocity_m_s.values[-1], [5.5, -22.25, 8], atol=2e-6)
    for bad in (0, -1, True, 2.3, len(xyz)):
        with pytest.raises(ValueError, match="lag"):
            rp.tdcp_from_rinex(obs, nav, lag=bad)
