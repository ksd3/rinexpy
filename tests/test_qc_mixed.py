"""Mixed-constellation cycle slip checks with known frequencies and interruptions."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.qc import detect_slips, hatch_filter, multipath_rms

from .conftest import fixture


def _mixed():
    n = 24
    # One slip per SV, zero noise, constant geometry rate. Evaluating
    # the non-GPS signals at GPS frequencies produces false jumps.
    spec = [
        ("G05", "1C", "2W", 1575.42e6, 1227.60e6, 12),
        ("E13", "1C", "5Q", 1575.42e6, 1176.45e6, 7),
        ("R08", "1C", "2P", 1605.375e6, 1248.625e6, 5),
        ("C24", "2I", "7I", 1561.098e6, 1207.14e6, 14),
        ("S20", "1C", None, 1575.42e6, None, 10),
    ]
    rho = 2.1e7 + np.arange(n) * 400
    obs = xr.Dataset(
        coords={"sv": [row[0] for row in spec], "time": np.arange(n)},
        attrs={"glonass_slot_freq": "  1 R08  6"},
    )
    for j, (sv, first, second, f1, f2, slip) in enumerate(spec):
        for label, freq in ((first, f1), (second, f2)):
            if label is None:
                continue
            for kind in ("L", "C"):
                name = kind + label
                if name not in obs:
                    obs[name] = (("time", "sv"), np.full((n, len(spec)), np.nan))
                if kind == "L":
                    obs[name].values[:, j] = rho * freq / 299792458 + 31
                elif sv != "E13":
                    obs[name].values[:, j] = rho
        obs["L" + first].values[slip:, j] += 4
    obs.C2W.values[12, 0] = np.nan
    return obs


def test_per_satellite_methods_use_actual_frequencies_and_available_code_samples():
    report = detect_slips(_mixed().transpose("sv", "time"))
    assert report["methods_by_sv"] == {
        "G05": "mw",
        "E13": "gf",
        "R08": "mw",
        "C24": "mw",
        "S20": "phase",
    }
    assert report["slips_by_sv"] == {"G05": [12], "E13": [7], "R08": [5], "C24": [14], "S20": [10]}
    assert report["checks_by_sv"]["G05"] == {"mw": 21, "gf": 2, "phase": 0}
    assert report["checks_by_sv"]["E13"] == {"mw": 0, "gf": 23, "phase": 0}
    assert report["checks_by_sv"]["S20"]["phase"] == 22
    assert report["signals_by_sv"]["R08"]["f1_hz"] == 1605.375e6
    assert report["signals_by_sv"]["C24"]["l2"] == "L7I"


def test_adaptive_predictors_share_arc_masks_and_use_gf_during_code_dropouts():
    obs = _mixed()
    obs.L1C.values[7:13, 1] -= 4  # Move the Galileo jump beyond GF warm-up.
    report = detect_slips(obs.transpose("sv", "time"), adaptive=True)
    assert report["checks_by_sv"]["G05"] == {"mw": 13, "gf": 1, "phase": 0, "code_phase": 0}
    # GPS loses C2 just at the step. Galileo has no code at all.
    assert report["slips_by_sv"]["G05"] == [12]
    assert report["slips_by_sv"]["E13"] == [13]
    assert report["slips_by_sv"]["R08"] == [5]
    assert report["slips_by_sv"]["C24"] == [14]
    assert report["methods_by_sv"]["S20"] == "phase"
    assert report["slips_by_sv"]["S20"] == [10]
    assert report["methods_by_sv"]["E13"] == "gf"


def test_no_numeric_comparison_across_power_events_missing_phases_or_time_gaps():
    obs = _mixed().sel(sv=["G05"]).copy(deep=True)
    obs["L1C"].values[12:] -= 4
    obs["L1C"].values[3:] += 40
    obs["L1C"].values[5] = np.nan
    obs["L1C"].values[6:] -= 15
    obs["L1C"].values[9:] += 22
    obs["L1C"].values[12:] -= 7
    obs["L1C"].values[15:] += 100
    obs["L2Wlli"] = (("time", "sv"), np.zeros((24, 1)))
    obs["L2Wlli"].values[9] = 1
    obs["L2Wlli"].values[12] = 2
    obs = obs.assign_coords(
        time=np.arange(24) + 30 * (np.arange(24) >= 15),
        epoch_flag=("time", (np.arange(24) == 3).astype(int)),
    )
    report = detect_slips(obs)
    assert report["loss_of_lock_by_sv"] == {"G05": [9]}
    assert report["slips_by_sv"] == {"G05": [9]}
    assert report["checks_by_sv"]["G05"] == {"mw": 16, "gf": 0, "phase": 0}
    assert report["arc_starts_by_sv"]["G05"] == [0, 3, 6, 9, 13, 15]


def test_return_masks_are_aligned_and_can_reset_a_filter_without_fabricating_slips():
    obs = _mixed().sel(sv=["G05"]).assign_coords(time=np.arange(24) + 75 * (np.arange(24) >= 9))
    report = detect_slips(obs, as_mask=True)
    starts = report["arc_starts_by_sv"]["G05"]
    slips = report["slips_by_sv"]["G05"]
    assert starts.dtype == slips.dtype == np.bool_
    assert starts.shape == slips.shape == obs.time.shape
    np.testing.assert_equal(np.flatnonzero(starts), [0, 9, 12])
    np.testing.assert_equal(np.flatnonzero(slips), [12])
    assert not report["loss_of_lock_by_sv"]["G05"].any()
    phase = obs.L1C.values[:, 0] * 299792458 / 1575.42e6
    code = obs.C1C.values[:, 0] + np.arange(24)
    filtered = hatch_filter(code, phase, slips=starts)
    np.testing.assert_equal(filtered[starts], code[starts])
    assert np.isfinite(multipath_rms(filtered - code, slips=starts))


def test_single_phase_uses_actual_time_steps_and_skips_sparse_series_by_default():
    t = np.array([0, 0.5, 1.5, 2.5, 3.0, 4.0])
    phase = 99e6 + 300 * t + 10 * (t >= 2.5)
    obs = xr.Dataset({"L1C": ("time", phase)}, coords={"time": t})
    assert detect_slips(obs)["slips_by_sv"] == {"<single>": [3]}
    minute = obs.assign_coords(time=t * 60)
    report = detect_slips(minute)
    assert report["methods_by_sv"] == {"<single>": "none"}
    assert report["slips_by_sv"] == {"<single>": []}
    assert detect_slips(minute, max_phase_step_s=None)["slips_by_sv"] == {"<single>": [3]}


def test_unsupported_or_empty_satellites_do_not_claim_dual_coverage():
    obs = _mixed().sel(sv=["G05", "R08"])
    obs.attrs.pop("glonass_slot_freq")
    obs["L1C"].values[:, 0] = np.nan
    obs["L2W"].values[:, 0] = 0
    report = detect_slips(obs)
    assert report["methods_by_sv"] == {"G05": "none", "R08": "phase"}
    nav = xr.Dataset({"FreqNum": ("sv", [6])}, coords={"sv": ["R08"]})
    report = detect_slips(obs, nav=nav)
    assert report["methods_by_sv"]["R08"] == "mw"
    assert report["slips_by_sv"]["R08"] == [5]


def test_real_galileo_can_use_e1_e5a_even_when_glonass_l2_exists():
    obs = rp.load(fixture("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz"))
    report = detect_slips(obs, bands=(1, 5), threshold_cycles_mw=20)
    checked = [
        sv for sv, count in report["checks_by_sv"].items() if sv.startswith("E") and count["mw"]
    ]
    assert len(checked) >= 10
    assert all(report["signals_by_sv"][sv]["l2"] == "L5Q" for sv in checked)


@pytest.mark.parametrize("step", [0, -1, np.inf, np.nan, True])
def test_invalid_phase_cadence_limit(step):
    with pytest.raises(ValueError, match="max_phase_step_s"):
        detect_slips(_mixed(), max_phase_step_s=step)
