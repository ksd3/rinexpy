"""Paired observation files, real broadcasts and independently simulated clocks."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.api import rinexnav, rinexobs
from rinexpy.broadcast import broadcast_state
from rinexpy.geodesy import enu_to_ecef
from rinexpy.multifreq import LAMBDA_L1 as L1
from rinexpy.rtk_rinex import rtk_from_rinex

from .conftest import fixture

_C = 299_792_458.0


@pytest.fixture
def receivers():
    obs = rinexobs(fixture("14601736.18o"), use="G")
    nav = rinexnav(fixture("14601736.18n"), use="G")
    labels = obs.sv.values
    times = obs.time.values[1] + np.arange(8) * np.timedelta64(30, "s")
    base = np.array(obs.attrs["position"])
    rover = base + [15.0, -24.0, 7.0]

    def station(marker, offset_enu, clock, integers):
        # Solve the implicit flight time using a rotating *receiver*
        # evaluated in the satellite's transmission frame.
        xyz = enu_to_ecef(offset_enu, marker)
        tau = np.full((len(times), len(labels)), 0.07)
        for _ in range(6):
            tx = times[:, None] - np.rint((tau + clock) * 1e9).astype("timedelta64[ns]")
            state = broadcast_state(nav, labels, tx)
            angle = 7.2921151467e-5 * tau
            x = xyz[0] * np.cos(angle) - xyz[1] * np.sin(angle)
            y = xyz[0] * np.sin(angle) + xyz[1] * np.cos(angle)
            rx = np.stack((x, y, np.full_like(x, xyz[2])), axis=-1)
            tau = np.linalg.norm(rx - state["position_m"], axis=-1) / _C
        code = _C * (tau + clock - state["clock_bias_s"] + state["tgd_s"])
        phase = code / L1 + integers
        return xr.Dataset(
            {
                "C1C": (("time", "sv"), code),
                "L1C": (("time", "sv"), phase),
                "L1Clli": (("time", "sv"), np.zeros_like(code)),
            },
            coords={"time": times, "sv": labels},
            attrs={
                "version": 3.05,
                "time_system": "GPS",
                "position": marker.tolist(),
                "antenna_delta_hen": np.asarray(offset_enu)[[2, 0, 1]].tolist(),
            },
        )

    left = station(rover, [0.1, 0.23, 1.2], 0.003, [47, -82, 19, 10, 110, -69])
    right = station(base, [-0.1, 0, 0.08], -0.0004, [110, 3, -41, -12, 120, -102])
    return left, right, nav, rover, base


def test_real_rinex2_paths_and_record_navigation():
    obs, nav = fixture("14601736.18o"), fixture("14601736.18n")
    options = {"sigma_pr": 0.01, "sigma_phase": 0.001}
    track = rtk_from_rinex(obs, obs, nav, **options)
    np.testing.assert_array_equal(track.n_used, [5, 6, 5])
    np.testing.assert_array_equal(track.status, ["float", "partial", "fixed"])
    np.testing.assert_array_equal(track.n_fixed, [0, 4, 4])
    np.testing.assert_allclose(track.baseline, 0, atol=1e-7)
    assert set(track.rover_phase.values) == {"L1"}
    single = rtk_from_rinex(obs, obs, rinexnav(nav, records=True), epoch=-1, **options)
    xr.testing.assert_allclose(single, track.isel(time=[-1]))


def test_separate_transmit_times_survey_offsets_and_permuted_columns(receivers):
    rover, base, nav, truth, known = receivers
    snapshot = rover.copy(deep=True)
    base = base.isel(sv=slice(None, None, -1))
    base.attrs["position"] = [0, 0, 0]
    track = rtk_from_rinex(rover, base, nav, apply_tropo=False, base_position_ecef=known)
    assert rover.identical(snapshot)
    assert set(track.status.values) <= {"fixed", "float"}
    np.testing.assert_allclose(track.position.values - truth, 0, atol=0.0001)
    np.testing.assert_allclose(track.baseline.values - (truth - known), 0, atol=0.0001)
    assert track.n_used.min() == 6
    assert track.height_m.attrs["units"] == "m"
    # Omitting the survey offsets changes the vertical component by over a metre.
    raw = rtk_from_rinex(
        rover, base, nav, apply_tropo=False, base_position_ecef=known, apply_offsets=False
    )
    assert np.linalg.norm(raw.position.values[0] - truth) > 1


def test_pairwise_signal_coverage_and_lock_flags(receivers):
    rover, base, nav, _, _ = receivers
    for station in (rover, base):
        station["C1W"] = station.C1C.copy()
        station["L1W"] = station.L1C.copy()
        station["L1Wlli"] = station.L1Clli.copy()
    base["L1C"].values[:, 2] = np.nan
    base["L1Wlli"].values[3, 2] = 1
    rover["L1Clli"].values[4, 1] = 2  # possible half-cycle ambiguity
    rover["L1W"].values[:, 1] = np.nan
    track = rtk_from_rinex(rover, base, nav)
    assert track.base_code.values[2] == track.rover_code.values[2] == "C1W"
    assert track.rover_phase.values[2] == "L1W"
    assert track.slipped.values[3, 2]
    assert not track.used.values[4, 1]
    assert np.isnan(track.integer_ambiguity.values[4, 1])
    forced = rtk_from_rinex(rover, base, nav, code="C1C")
    assert not forced.used.values[:, 2].any()


def test_survey_and_calibrated_phase_centres_are_applied_once(receivers):
    rover, base, nav, truth, _ = receivers
    entries = []
    for label, station in (("TEST-R NONE", rover), ("TEST-B NONE", base)):
        station.attrs["antenna"] = " " * 20 + label
        h, e, n = station.attrs["antenna_delta_hen"]
        # Split the physical displacement between survey and PCO.
        station.attrs["antenna_delta_hen"] = [h / 2, e / 2, n / 2]
        offsets = {"up": 500 * h, "east": 500 * e, "north": 500 * n}
        entries.append({"type": label, "frequencies": {"G01": offsets}})
    fixed = rtk_from_rinex(rover, base, nav, antex=entries, apply_tropo=False)
    np.testing.assert_allclose(fixed.position.values - truth, 0, atol=0.0001)
    with pytest.raises(ValueError, match="both rover and base"):
        rtk_from_rinex(rover, base, nav, antex=entries[:1])


def test_unequal_sampling_preserves_skipped_loss_and_picosecond_alignment(receivers):
    rover, base, nav, _, _ = receivers
    rover["L1Clli"].values[1, 3] = 1
    base = base.isel(time=[0, 2, 4, 6])
    base.coords["time_residual_ps"] = ("time", [0, 0, 247, 0])
    rover.coords["time_residual_ps"] = ("time", [0] * len(rover.time))
    track = rtk_from_rinex(rover, base, nav)
    assert track.slipped.values[2, 3]
    assert not track.slipped.values[2, 0]
    assert track.status.values[4] == "no_base_epoch"
    assert track.position.isel(time=4).isnull().all()
    assert track.time.equals(rover.time)
    rover.coords["time_residual_ps"].values[4] = 247
    matched = rtk_from_rinex(rover, base, nav, epoch=4)
    assert matched.time_residual_ps.item() == 247 and matched.n_used.item() == 6


def test_power_reset_and_failed_epochs_retain_time_axis(receivers):
    rover, base, nav, _, _ = receivers
    base.coords["epoch_flag"] = ("time", [0, 0, 0, 1, 0, 0, 0, 0])
    rover["L1C"].values[5, :3] = np.nan
    track = rtk_from_rinex(rover, base, nav, min_likelihood_ratio=1)
    assert track.status.values[2] == "fixed"
    assert track.slipped.values[3].all()
    assert track.n_fixed.values[3] == 0
    assert track.status.values[5] == "insufficient_satellites"
    assert np.isnan(track.position.values[5]).all()
    assert track.n_fixed.values[6] == 0
    expired = rtk_from_rinex(rover, base, nav, max_age_s=0)
    assert expired.position.isnull().all()


def test_distinct_picosecond_epochs_with_the_same_nanosecond(receivers):
    rover, base, nav, _, _ = receivers
    left = rover.isel(time=[0, 0]).assign_coords(time_residual_ps=("time", [123, 124]))
    right = base.isel(time=[0]).assign_coords(time_residual_ps=("time", [124]))
    track = rtk_from_rinex(left, right, nav)
    np.testing.assert_array_equal(track.status, ["no_base_epoch", "float"])
    np.testing.assert_array_equal(track.time_residual_ps, [123, 124])


def test_invalid_alignment_and_base(receivers):
    rover, base, nav, _, _ = receivers
    with pytest.raises(ValueError, match="base_position"):
        rtk_from_rinex(rover, base.assign_attrs(position=[0, 0, 0]), nav)
    with pytest.raises(ValueError, match="GPS time"):
        rtk_from_rinex(rover, base.assign_attrs(time_system="UTC"), nav)
    with pytest.raises(ValueError, match="strictly increasing"):
        rtk_from_rinex(rover.isel(time=[1, 1]), base, nav)
    with pytest.raises(ValueError, match="matching GPS L1"):
        rtk_from_rinex(rover, base, nav, code="C2W")
    with pytest.raises(ValueError, match="ANTEX"):
        rtk_from_rinex(rover, base, nav, antex=[])
    with pytest.raises(IndexError, match="epoch"):
        rtk_from_rinex(rover, base, nav, epoch=20)
