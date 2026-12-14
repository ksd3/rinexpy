"""Check the reduced batch solver against explicit weighted observation rows."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.positioning import ppp_solve_static_batch

_C = 299_792_458.0
_RX = np.array([4_846_664.918, -370_195.2, 4_116_929.526])


def _session():
    rng = np.random.default_rng(906)
    xyz = rng.normal(size=(12, 8, 3))
    xyz *= 26_560_000.0 / np.linalg.norm(xyz, axis=2, keepdims=True)
    sat = rng.normal(0.0, 1e-4, xyz.shape[:2])
    delay = rng.uniform(2.0, 8.0, xyz.shape[:2])
    clk = np.linspace(4e-6, 6e-6, len(sat))
    amb = rng.uniform(-100.0, 100.0, xyz.shape[1])
    amb[1] -= 20_000_000.0
    code = np.linalg.norm(xyz - _RX, axis=2) + _C * (clk[:, None] - sat) + delay
    phase = code + amb
    return code, phase, xyz, sat, delay, clk, amb


def test_postfit_clock_and_residuals_keep_distinct_masks_at_equal_weights():
    pr, ph, xyz, sat, delay, clk, amb = _session()
    pr[4] = np.nan
    ph[4] = np.nan
    ph[:, 2] = np.nan
    pr[2, 1] = np.nan
    ph[1, 0] = np.nan
    sat[6, 4] = np.nan
    delay[2, 4] = np.nan
    xyz[3, 3, 1] = np.nan
    original = pr.copy()
    sol = ppp_solve_static_batch(
        pr,
        ph,
        xyz,
        sat,
        tropo=delay,
        initial_position=_RX,
        sigma_code=1.0,
        sigma_phase=1.0,
        max_iter=1,
    )
    clk[4] = np.nan
    amb[2] = np.nan
    np.testing.assert_allclose(sol["position"], _RX, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sol["clock_per_epoch"], clk, rtol=0, atol=1e-14)
    np.testing.assert_allclose(sol["ambiguities_m"], amb, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sol["code_residuals"], np.zeros(84), atol=1e-6)
    np.testing.assert_allclose(sol["phase_residuals"], np.zeros(73), atol=1e-6)
    np.testing.assert_array_equal(original, pr)


def test_noisy_sparse_fit_matches_dense_lstsq():
    pr, ph, xyz, sat, delay, _, _ = _session()
    rng = np.random.default_rng(7)
    sigma_code, sigma_phase = 0.6, 0.004
    pr += rng.normal(0, sigma_code, pr.shape)
    ph += rng.normal(0, sigma_phase, ph.shape)
    pr[::3, 1::2] = np.nan
    ph[::2, ::3] = np.nan
    start = _RX + [17.0, -25.0, 6.0]
    sol = ppp_solve_static_batch(
        pr,
        ph,
        xyz,
        sat,
        tropo=delay,
        initial_position=start,
        sigma_code=sigma_code,
        sigma_phase=sigma_phase,
    )

    # Solve the original rectangular system, including all clock columns.
    # Build independent code and phase rows in output order.
    t, s = pr.shape
    obs = np.vstack((pr, ph))
    row, j = np.nonzero(np.isfinite(obs))
    k = row % t
    phase = row >= t
    sigma = np.where(phase, sigma_phase, sigma_code)
    design = np.zeros((len(row), 3 + t + s))
    design[np.arange(len(row)), 3 + k] = 1.0
    design[phase, 3 + t + j[phase]] = 1.0
    corrected = obs[row, j] + _C * sat[k, j] - delay[k, j]
    rx = start.copy()
    for _ in range(5):
        diff = rx - xyz[k, j]
        rho = np.linalg.norm(diff, axis=1)
        design[:, :3] = diff / rho[:, None]
        fit = np.linalg.lstsq(design / sigma[:, None], (corrected - rho) / sigma, rcond=None)[0]
        rx += fit[:3]
    residuals = corrected - rho - design @ fit
    np.testing.assert_allclose(sol["position"], rx, rtol=0, atol=1e-5)
    np.testing.assert_allclose(sol["clock_per_epoch"] * _C, fit[3 : 3 + t], rtol=0, atol=1e-5)
    np.testing.assert_allclose(sol["ambiguities_m"], fit[3 + t :], rtol=0, atol=1e-5)
    np.testing.assert_allclose(sol["code_residuals"], residuals[~phase], atol=1e-5)
    np.testing.assert_allclose(sol["phase_residuals"], residuals[phase], atol=1e-5)


def test_code_only_needs_no_ambiguity_columns():
    pr, ph, xyz, sat, delay, _, _ = _session()
    ph[:] = np.nan
    sol = ppp_solve_static_batch(pr, ph, xyz, sat, tropo=delay, initial_position=_RX + 4.0)
    np.testing.assert_allclose(sol["position"], _RX, rtol=0, atol=1e-6)
    assert np.isnan(sol["ambiguities_m"]).all()
    assert sol["phase_residuals"].size == 0


def test_batch_rejects_unobservable_states_and_inconsistent_inputs():
    pr, ph, xyz, sat, delay, _, _ = _session()
    with pytest.raises(RuntimeError, match="rank deficient"):
        ppp_solve_static_batch(pr, ph, xyz * 0.0, sat, initial_position=_RX)
    with pytest.raises(RuntimeError, match="rank deficient"):
        ppp_solve_static_batch(pr * np.nan, ph, xyz, sat, initial_position=_RX)
    with pytest.raises(ValueError, match="observations"):
        ppp_solve_static_batch(pr * np.nan, ph * np.nan, xyz, sat, initial_position=_RX)
    with pytest.raises(ValueError, match="sigma_phase"):
        ppp_solve_static_batch(pr, ph, xyz, sat, initial_position=_RX, sigma_phase=0)
    with pytest.raises(ValueError, match="tropo"):
        ppp_solve_static_batch(pr, ph, xyz, sat, initial_position=_RX, tropo=delay[:, :1])
    with pytest.raises(RuntimeError, match="converge"):
        ppp_solve_static_batch(pr, ph, xyz, sat, initial_position=_RX + 1e4, max_iter=1)
