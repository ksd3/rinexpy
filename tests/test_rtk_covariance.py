"""Single-baseline RTK against dense double-difference generalized least squares."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.multifreq import LAMBDA_L1 as L1
from rinexpy.rtk import SequentialRTK, double_difference_solve, rtk_fix


def _measurements(seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    base = np.array([6_378_100.0, 2.0, -9.0])
    rover = base + np.array([30.2, -12.7, 5.8])
    sv = rng.normal(size=(9, 3))
    sv[:, 0] = np.abs(sv[:, 0])
    sv = base + sv / np.linalg.norm(sv, axis=1)[:, None] * rng.uniform(2e7, 2.4e7, (9, 1))
    # Independent receiver clocks and satellite-specific ambiguities.
    rr = np.linalg.norm(rover - sv, axis=1) + 12003.5
    rb = np.linalg.norm(base - sv, axis=1) - 2031.7
    nr, nb = rng.integers(-1000, 1000, (2, 9))
    code_r = rr + rng.normal(0, noise, 9)
    code_b = rb + rng.normal(0, noise, 9)
    phase_r = rr / L1 + nr + rng.normal(0, noise * 0.01 / L1, 9)
    phase_b = rb / L1 + nb + rng.normal(0, noise * 0.01 / L1, 9)
    args = (code_r, code_b, phase_r, phase_b, sv, base)
    return args, rover, nr - nb


def _dense_system(args, sol, sigma_pr, sigma_phase):
    """Construct full code + phase DD design and covariance independently."""
    pr, pb, lr, lb, sv, base = args
    ref = sol["reference_sv_index"]
    rover = np.asarray(sol["rover_position"])
    n = len(sv) - 1
    D = np.delete(np.eye(n + 1), ref, axis=0)
    D[:, ref] = -1
    rr = np.linalg.norm(rover - sv, axis=1)
    rb = np.linalg.norm(base - sv, axis=1)
    H = D @ ((rover - sv) / rr[:, None])
    A = np.block([[H, np.zeros((n, n))], [H, L1 * np.eye(n)]])
    geom = D @ (rr - rb)
    y = np.r_[D @ (pr - pb) - geom, D @ (lr - lb) * L1 - geom]
    # Each observation starts as one independent receiver measurement.
    R = np.kron(np.diag([sigma_pr**2, sigma_phase**2]), 2 * D @ D.T)
    return A, y, R


def test_float_and_covariance_equal_joint_least_squares():
    args, _, _ = _measurements(noise=0.4)
    sol = double_difference_solve(*args, wavelength=L1, sigma_pr=0.4, sigma_phase=0.004)
    A, y, R = _dense_system(args, sol, 0.4, 0.004)
    chol = np.linalg.cholesky(R)
    design = np.linalg.solve(chol, A)
    x = np.linalg.lstsq(design, np.linalg.solve(chol, y), rcond=None)[0]
    cov = np.linalg.inv(design.T @ design)
    np.testing.assert_allclose(x[:3], 0, atol=5e-8)
    np.testing.assert_allclose(sol["ambiguities"], x[3:], atol=5e-7, rtol=0)
    np.testing.assert_allclose(sol["residuals"], (y - A @ x)[:8], atol=5e-8)
    np.testing.assert_allclose(sol["position_covariance"], cov[:3, :3], rtol=2e-8)
    np.testing.assert_allclose(sol["ambiguity_covariance"], cov[3:, 3:], rtol=2e-8)


def test_fixed_solution_is_reference_invariant_and_uses_both_observables():
    args, rover, amb = _measurements(seed=124, noise=0.02)
    previous = None
    for ref in range(9):
        result = rtk_fix(
            *args, wavelength=L1, sigma_pr=0.02, sigma_phase=0.002, reference_sv_index=ref
        )
        assert result["fixed_accepted"]
        fixed = result["fixed"]
        expected_int = np.delete(amb - amb[ref], ref)
        np.testing.assert_array_equal(fixed["ambiguities"], expected_int)
        np.testing.assert_allclose(fixed["rover_position"], rover, rtol=0, atol=0.002)
        A, y, R = _dense_system(args, fixed, 0.02, 0.002)
        B = A[:, :3]
        residuals = y - A[:, 3:] @ expected_int
        cov = np.linalg.inv(B.T @ np.linalg.solve(R, B))
        correction = cov @ B.T @ np.linalg.solve(R, residuals)
        np.testing.assert_allclose(correction, 0, atol=2e-8)
        np.testing.assert_allclose(fixed["position_covariance"], cov, rtol=1e-7)
        np.testing.assert_allclose(fixed["phase_residuals"], residuals[8:], atol=1e-9)
        if previous is not None:
            np.testing.assert_allclose(fixed["baseline"], previous["fixed"]["baseline"], atol=1e-8)
            assert result["lambda"]["ratio"] == pytest.approx(previous["lambda"]["ratio"], rel=1e-6)
        previous = result


@pytest.mark.parametrize("solve", [rtk_fix, double_difference_solve])
def test_finite_common_rows_keep_original_indices(solve):
    args, rover, amb = _measurements()
    args[0][1] = np.nan
    args[3][4] = np.inf
    args[4][6, 0] = np.nan
    result = solve(*args, wavelength=L1, reference_sv_index=7)
    sol = result.get("fixed", result)
    assert sol["reference_sv_index"] == 7
    np.testing.assert_array_equal(sol["other_sv_indices"], [0, 2, 3, 5, 8])
    expected = amb[sol["other_sv_indices"]] - amb[7]
    np.testing.assert_allclose(sol["ambiguities"], expected, atol=5e-6, rtol=0)
    np.testing.assert_allclose(sol["rover_position"], rover, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="reference"):
        solve(*args, wavelength=L1, reference_sv_index=4)
    args[2][[3, 8]] = np.nan
    with pytest.raises(ValueError, match=">= 5"):
        solve(*args, wavelength=L1)


@pytest.mark.parametrize("solve", [rtk_fix, double_difference_solve])
def test_rank_deficient_and_invalid_inputs(solve):
    args, _, _ = _measurements()
    for invalid in (
        {"wavelength": 0},
        {"wavelength": L1, "sigma_pr": -1},
        {"wavelength": L1, "sigma_phase": np.inf},
    ):
        with pytest.raises(ValueError):
            solve(*args, **invalid)
    with pytest.raises(ValueError, match="shape"):
        solve(args[0][:-1], *args[1:], wavelength=L1)
    with pytest.raises(RuntimeError, match="converge"):
        solve(*args, wavelength=L1, max_iter=1)
    args[4][:] = args[4][0]
    with pytest.raises(RuntimeError, match="rank deficient"):
        solve(*args, wavelength=L1)


def test_incomplete_search_leaves_solution_float():
    args, rover, _ = _measurements()
    result = rtk_fix(*args, wavelength=L1, max_nodes=1)
    assert result["lambda"]["aborted"]
    assert not result["fixed_accepted"]
    assert result["fixed"] is None
    np.testing.assert_allclose(result["float"]["rover_position"], rover, rtol=0, atol=1e-6)


def test_partial_fix_changes_the_estimated_baseline():
    args, rover, amb = _measurements(seed=483, noise=0.3)
    options = {"wavelength": L1, "sigma_pr": 0.3, "sigma_phase": 0.005}
    full = rtk_fix(*args, **options)
    assert not full["fixed_accepted"]
    assert np.linalg.norm(full["float"]["rover_position"] - rover) > 0.3
    tracker = SequentialRTK(args[5], min_lock_to_fix=1, **options)
    result = tracker.update(range(len(args[0])), *args[:5])
    assert result["partial_fixed"] and not result["fixed_accepted"]
    assert result["n_fixed"] == 7
    selected = np.isfinite(result["integer_ambiguities"])
    expected = amb[result["other_svs"]] - amb[result["reference_sv"]]
    np.testing.assert_array_equal(result["integer_ambiguities"][selected], expected[selected])
    assert np.linalg.norm(result["rover_position"] - rover) < 0.03
