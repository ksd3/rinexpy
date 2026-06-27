"""Slip corrections under repeated events, outages and mixed carrier frequencies."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.qc import repair_slips, repair_slips_dual


@pytest.mark.parametrize("window", [2, 3, 7, 30])
@pytest.mark.parametrize("spacing", [1, 32])
def test_single_repairs_preserve_cycle_precision_for_overlapping_and_disjoint_fits(window, spacing):
    t = np.arange(4096)
    truth = 1.2e8 + 3_648.12345 * t + np.sin(t / 5) * 0.005
    flags = (t >= 32) & (t % spacing == 0)
    jumps = np.random.default_rng(457).integers(-20, 21, len(t)) * flags
    observed = truth + jumps.cumsum()
    fixed = repair_slips(observed, flags, fit_window=window)
    np.testing.assert_allclose(fixed, truth, rtol=0, atol=5e-8)
    np.testing.assert_equal(observed, truth + jumps.cumsum())


def test_single_actual_epoch_spacing_matches_independent_lstsq_with_missing_values():
    t = np.arange(113)
    truth = 1.1e8 + 2_112.123 * t + 0.013 * t**2
    flags = np.isin(t, [0, 1, 2, 5, 7, 10, 11, 12, 18, 20, 44, 78, 100, 111, 112])
    measured = truth + np.cumsum(np.where(flags, (t % 5) - 2, 0))
    measured[[4, 5, 6, 7, 49, 98, 109]] = np.nan
    expected = measured.copy()
    for k in np.flatnonzero(flags & np.isfinite(measured)):
        indices = np.flatnonzero((k - 6 <= t) & (t < k) & np.isfinite(expected))
        if indices.size < 2:
            continue
        design = np.column_stack((indices - k, np.ones(len(indices))))
        prediction = np.linalg.lstsq(design, expected[indices], rcond=None)[0][1]
        expected[k:] -= round(expected[k] - prediction)
    actual = repair_slips(measured, flags, fit_window=6)
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize(
    ("f1", "f2"),
    [(1575.42e6, 1227.60e6), (1598.0625e6, 1242.9375e6), (1575.42e6, 1176.45e6)],
)
def test_many_dual_repairs_recover_both_phases_at_cycle_precision(f1, f2):
    rng = np.random.default_rng(9201)
    n = 12_000
    t = np.arange(n)
    rho = 23e6 + 350 * t + 200 * np.cos(t * 0.001)
    ion1 = 5 + 0.1 * np.sin(t * 0.01)
    ion2 = ion1 * (f1 / f2) ** 2
    true1 = (rho - ion1) * f1 / 299792458 + 45.5
    true2 = (rho - ion2) * f2 / 299792458 - 123
    p1 = rho + ion1 + rng.normal(0, 0.01, n)
    p2 = rho + ion2 + rng.normal(0, 0.01, n)
    slips = rng.random(n) < 0.35
    slips[[0, 1, 2, -1]] = True
    jump1 = rng.integers(-80, 81, n) * slips
    jump2 = rng.integers(-80, 81, n) * slips
    # There is no bracket at epoch zero. Equal jumps leave MW unchanged.
    jump1[:3] = [0, 20, -15]
    jump2[:3] = [0, 20, 17]
    phase1 = true1 + jump1.cumsum()
    phase2 = true2 + jump2.cumsum()
    fixed1, fixed2 = repair_slips_dual(phase1, phase2, p1, p2, slips, f1=f1, f2=f2)
    # Even a one-cycle error would pass a relative check on ~1e8 cycles.
    np.testing.assert_allclose(fixed1, true1, rtol=0, atol=5e-8)
    np.testing.assert_allclose(fixed2, true2, rtol=0, atol=5e-8)
    np.testing.assert_equal(phase1, true1 + jump1.cumsum())
    np.testing.assert_equal(phase2, true2 + jump2.cumsum())


def test_unbracketed_dual_events_are_skipped_without_poisoning_later_repairs():
    rho = 23e6 + 15 * np.arange(10)
    truth1 = rho * 1575.42e6 / 299792458
    truth2 = rho * 1227.60e6 / 299792458
    phase1 = truth1.copy()
    phase2 = truth2.copy()
    phase1[1:] += 4
    phase2[3:] -= 2
    phase1[6:] += 5
    phase2[6:] += 5
    phase1[8:] -= 15
    phase2[4] = np.nan
    p1 = rho.copy()
    p1[2] = np.nan
    slips = np.isin(np.arange(10), [0, 1, 3, 4, 5, 6, 8])
    fixed1, fixed2 = repair_slips_dual(phase1, phase2, p1, rho, slips)
    truth2[3:] -= 2  # No code immediately before event 3.
    truth2[4] = np.nan
    np.testing.assert_allclose(fixed1, truth1, rtol=0, atol=1e-8)
    np.testing.assert_allclose(fixed2, truth2, rtol=0, atol=1e-8)


@pytest.mark.parametrize("n", [0, 1, 30])
def test_no_events_returns_independent_arrays(n):
    phase = np.arange(n, dtype=float)
    flags = np.zeros(n, dtype=bool)
    fixed1, fixed2 = repair_slips_dual(phase, phase, phase, phase, flags)
    for fixed in (fixed1, fixed2, repair_slips(phase, flags)):
        assert not np.shares_memory(fixed, phase)
        np.testing.assert_equal(fixed, phase)
