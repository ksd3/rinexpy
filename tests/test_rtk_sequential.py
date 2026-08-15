"""Tests for the sequential (multi-epoch) RTK solver with carry-over."""

from __future__ import annotations

import numpy as np
import pytest
from pytest import approx

from rinexpy.geodesy import lla_to_ecef
from rinexpy.rtk import SequentialRTK

_LAMBDA_L1 = 0.190293672798365


def _obs(rover, base, sv, true_amb, wavelength):
    rho_r = np.linalg.norm(sv - rover, axis=1)
    rho_b = np.linalg.norm(sv - base, axis=1)
    return rho_r.copy(), rho_b.copy(), rho_r / wavelength + true_amb, rho_b / wavelength + true_amb


def _setup_geometry():
    base = np.array(lla_to_ecef(40, -3, 0))
    sv = np.array(
        [
            base + np.array([2.0e7, 1.0e7, 1.5e7]),
            base + np.array([-2.0e7, 1.0e7, 1.5e7]),
            base + np.array([0, 2.0e7, 2.0e7]),
            base + np.array([0, -2.0e7, 1.0e7]),
            base + np.array([1.5e7, 0, 1.7e7]),
            base + np.array([-1.0e7, -1.5e7, 1.3e7]),
        ]
    )
    return base, sv


def test_sequential_rtk_carries_fix_across_clean_epochs():
    base, sv = _setup_geometry()
    rover = base + np.array([2.5, 1.7, -0.4])
    rng = np.random.default_rng(11)
    true_amb = rng.integers(-100, 100, size=sv.shape[0])
    sv_ids = [f"G{i:02d}" for i in range(sv.shape[0])]

    rtk = SequentialRTK(tuple(base), wavelength=_LAMBDA_L1, min_lock_to_fix=1)

    # Epoch 1: cold start, should resolve fix.
    pr_r, pr_b, ph_r, ph_b = _obs(rover, base, sv, true_amb, _LAMBDA_L1)
    r1 = rtk.update(sv_ids, pr_r, pr_b, ph_r, ph_b, sv)
    assert r1["fixed_accepted"]
    bx = r1["baseline"][0]
    assert bx == approx(2.5, abs=1e-3)
    assert r1["carry_over_count"] == 0

    # Epoch 2: rover moves slightly, same SVs, no slip.
    rover2 = rover + np.array([0.5, -0.2, 0.1])
    pr_r2, pr_b2, ph_r2, ph_b2 = _obs(rover2, base, sv, true_amb, _LAMBDA_L1)
    r2 = rtk.update(sv_ids, pr_r2, pr_b2, ph_r2, ph_b2, sv)
    assert r2["fixed_accepted"]
    bx2 = r2["baseline"][0]
    assert bx2 == approx(3.0, abs=1e-3)
    assert r2["carry_over_count"] > 0


def test_sequential_rtk_detects_cycle_slip():
    base, sv = _setup_geometry()
    rover = base + np.array([1.0, 2.0, 0.5])
    true_amb = np.array([10, 20, 30, 40, 50, 60])
    sv_ids = [f"G{i:02d}" for i in range(sv.shape[0])]

    rtk = SequentialRTK(tuple(base), wavelength=_LAMBDA_L1)
    pr_r, pr_b, ph_r, ph_b = _obs(rover, base, sv, true_amb, _LAMBDA_L1)
    rtk.update(sv_ids, pr_r, pr_b, ph_r, ph_b, sv)

    # Inject a 5-cycle slip on SV index 2 (rover-side only).
    rover2 = rover + np.array([0.2, 0.1, 0.0])
    pr_r2, pr_b2, ph_r2, ph_b2 = _obs(rover2, base, sv, true_amb, _LAMBDA_L1)
    ph_r2[2] += 5  # rover-only carrier-phase jump = slip
    r2 = rtk.update(sv_ids, pr_r2, pr_b2, ph_r2, ph_b2, sv)
    assert "G02" in r2["slipped_svs"]


def test_sequential_rtk_replay_no_epoch_rejected():
    """Roadmap acceptance: a moving-baseline replay produces continuous
    fixed solutions without rejecting > 5 % of epochs."""
    base, sv = _setup_geometry()
    true_amb = np.array([10, 20, 30, 40, 50, 60])
    sv_ids = [f"G{i:02d}" for i in range(sv.shape[0])]
    rtk = SequentialRTK(tuple(base), wavelength=_LAMBDA_L1)

    n_epochs = 20
    rejected = 0
    for k in range(n_epochs):
        rover = base + np.array([1.0 + 0.1 * k, 2.0 - 0.05 * k, 0.5 + 0.02 * k])
        pr_r, pr_b, ph_r, ph_b = _obs(rover, base, sv, true_amb, _LAMBDA_L1)
        r = rtk.update(sv_ids, pr_r, pr_b, ph_r, ph_b, sv)
        if not r["fixed_accepted"]:
            rejected += 1
    assert rejected / n_epochs <= 0.05


def test_sequential_rtk_reset_clears_state():
    base, sv = _setup_geometry()
    true_amb = np.array([10, 20, 30, 40, 50, 60])
    rover = base + np.array([1.0, 2.0, 0.5])
    sv_ids = [f"G{i:02d}" for i in range(sv.shape[0])]
    rtk = SequentialRTK(tuple(base), wavelength=_LAMBDA_L1)
    pr_r, pr_b, ph_r, ph_b = _obs(rover, base, sv, true_amb, _LAMBDA_L1)
    rtk.update(sv_ids, pr_r, pr_b, ph_r, ph_b, sv)
    assert rtk._lock
    rtk.reset()
    assert not rtk._lock
    assert not rtk._integer_amb


def _paired(offset=(1.5, -1.35, 0.3), *, order=None, noise=None, slip=None):
    """Moving rover, independent integer offsets and optional one-way noise."""
    base, sv = _setup_geometry()
    rover = base + np.array(offset)
    pr = np.linalg.norm(sv - rover, axis=1)
    pb = np.linalg.norm(sv - base, axis=1)
    nr = np.array([12, 34, 58, -27, 13, 22])
    nb = np.array([4, -9, 13, 110, -3, 6])
    if slip is not None:
        nr[slip] += 5
    lr, lb = pr / _LAMBDA_L1 + nr, pb / _LAMBDA_L1 + nb
    if noise is not None:
        pr += noise.normal(0, 0.3, len(pr))
        pb += noise.normal(0, 0.3, len(pr))
        lr += noise.normal(0, 0.003 / _LAMBDA_L1, len(pr))
        lb += noise.normal(0, 0.003 / _LAMBDA_L1, len(pr))
    indices = np.arange(len(sv)) if order is None else np.asarray(order)
    return [indices.tolist()] + [values[indices] for values in (pr, pb, lr, lb, sv)]


def test_minimum_lock_gates_new_fixes_and_carried_integers_drive_position():
    base, _ = _setup_geometry()
    tracker = SequentialRTK(base, wavelength=_LAMBDA_L1, min_lock_to_fix=3)
    for _ in range(2):
        result = tracker.update(*_paired())
        assert not result["fixed_accepted"] and not result["n_fixed"]
        assert not result["carry_over_count"]
    fixed = tracker.update(*_paired())
    assert fixed["fixed_accepted"] and not fixed["carry_over_count"]
    np.testing.assert_array_equal(fixed["integer_ambiguities"], [-8, 27, 29, -153, 0])
    moved = [2.1, -0.46, 0.39]
    inputs = _paired(moved, order=[3, 2, 0, 5, 4, 1])
    inputs[1][:] += [0.5, 0.2, -0.3, 0.1, -0.4, 0.3]
    carried = tracker.update(*inputs)
    assert carried["carry_over_count"] == carried["n_fixed"] == 5
    assert carried["ratio"] == 0
    assert not carried["slipped_svs"]
    np.testing.assert_allclose(carried["baseline"], moved, atol=0.001)


@pytest.mark.parametrize("slip", [2, 5])
def test_cycle_slip_releases_only_affected_satellite_including_reference(slip):
    base, _ = _setup_geometry()
    tracker = SequentialRTK(base, wavelength=_LAMBDA_L1)
    assert not tracker.update(*_paired())["n_fixed"]
    assert tracker.update(*_paired())["n_fixed"] == 5
    current = _paired(slip=slip)
    result = tracker.update(*current)
    assert result["slipped_svs"] == {slip}
    assert result["partial_fixed"] and not result["fixed_accepted"]
    assert result["reference_sv"] != slip
    assert result["n_fixed"] == result["carry_over_count"] == 4
    assert slip not in tracker._integer_amb
    following = tracker.update(*current)
    assert not following["slipped_svs"]
    assert following["fixed_accepted"] and following["carry_over_count"] == 4
    np.testing.assert_allclose(following["baseline"], [1.5, -1.35, 0.3], atol=1e-5)


def test_missing_satellite_reacquires_lock_and_receiver_flags_force_reset():
    base, _ = _setup_geometry()
    tracker = SequentialRTK(base, wavelength=_LAMBDA_L1)
    tracker.update(*_paired())
    tracker.update(*_paired())
    missing = _paired()
    missing[3][5] = np.nan
    retained = tracker.update(*missing)
    assert retained["n_total"] == 5 and retained["carry_over_count"] == 4
    assert 5 not in tracker._lock
    reacquired = tracker.update(*_paired(slip=5))
    assert reacquired["partial_fixed"] and tracker._lock[5] == 1
    assert tracker.update(*_paired(slip=5))["fixed_accepted"]
    flagged = tracker.update(*_paired(slip=5), cycle_slips={2, 3})
    assert flagged["slipped_svs"] == {2, 3}
    assert flagged["carry_over_count"] == flagged["n_fixed"] == 3


@pytest.mark.parametrize("seed", [6, 311])
def test_motion_and_code_noise_do_not_masquerade_as_cycle_slips(seed):
    base, _ = _setup_geometry()
    tracker = SequentialRTK(
        base,
        wavelength=_LAMBDA_L1,
        sigma_pr=0.3,
        sigma_phase=0.003,
        min_likelihood_ratio=10_000,
    )
    rng = np.random.default_rng(seed)
    fixed = 0
    for t in range(100):
        moved = np.array([1.5 + 0.7 * t, -1.35 + 0.1 * t, 0.3 + np.sin(t)])
        solution = tracker.update(*_paired(moved, noise=rng))
        assert not solution["slipped_svs"]
        if solution["fixed_accepted"]:
            fixed += 1
            np.testing.assert_array_equal(solution["integer_ambiguities"], [-8, 27, 29, -153, 0])
            assert np.linalg.norm(solution["baseline"] - moved) < 0.1
    assert fixed >= 85


def test_uninterrupted_float_covariance_accumulates_independent_information():
    base, _ = _setup_geometry()
    tracker = SequentialRTK(base, wavelength=_LAMBDA_L1, min_lock_to_fix=50)
    first = tracker.update(*_paired())
    for _ in range(4):
        later = tracker.update(*_paired())
    assert not later["n_fixed"]
    np.testing.assert_allclose(later["ambiguity_covariance"], first["ambiguity_covariance"] / 5)
    # The rover can move freely. Current phase noise sets a floor even
    # with perfectly known ambiguities from earlier observations.
    fraction = 0.005**2 / (1 + 0.005**2)
    expected = first["position_covariance"] * (1 / 5 + 4 / 5 * fraction)
    np.testing.assert_allclose(later["position_covariance"], expected, atol=1e-8)
    tracker.reset()
    assert not tracker.update(*_paired())["n_fixed"]


def test_invalid_tracking_inputs():
    base, _ = _setup_geometry()
    with pytest.raises(ValueError, match="min_lock_to_fix"):
        SequentialRTK(base, wavelength=_LAMBDA_L1, min_lock_to_fix=0)
    tracker = SequentialRTK(base, wavelength=_LAMBDA_L1)
    with pytest.raises(ValueError, match="unique"):
        tracker.update([0] * 6, *_paired()[1:])


def test_likelihood_gate_depends_on_noise_calibration():
    """A weak six-satellite sky admits a wrong but high-ratio candidate."""
    base, _ = _setup_geometry()
    observed = _paired(noise=np.random.default_rng(12))

    def solve(scale, threshold):
        tracker = SequentialRTK(
            base,
            wavelength=_LAMBDA_L1,
            sigma_pr=0.3 * scale,
            sigma_phase=0.003 * scale,
            min_lock_to_fix=1,
            min_likelihood_ratio=threshold,
            partial=False,
        )
        return tracker.update(*observed)

    ordinary = solve(1, 1)
    calibrated = solve(1, 10_000)
    optimistic = solve(0.1, 10_000)
    assert ordinary["ratio"] > 3 and ordinary["fixed_accepted"]
    assert not calibrated["fixed_accepted"]
    assert calibrated["log_likelihood_ratio"] < np.log(10_000)
    # The ratio alone is scale invariant. Dividing the assumed noise by
    # ten inflates the log likelihood difference by one hundred.
    assert optimistic["ratio"] == approx(calibrated["ratio"])
    assert optimistic["log_likelihood_ratio"] == approx(100 * calibrated["log_likelihood_ratio"])
    assert optimistic["fixed_accepted"]
    assert np.linalg.norm(optimistic["baseline"] - np.array([1.5, -1.35, 0.3])) > 1
