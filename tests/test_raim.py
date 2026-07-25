"""Tests for the RAIM fault-detection-and-exclusion wrapper."""

from __future__ import annotations

import numpy as np
import pytest
from pytest import approx

from rinexpy.geodesy import lla_to_ecef
from rinexpy.positioning import _chi2_quantile, _chi2_threshold, _norm_quantile, spp_solve_raim

_C = 299_792_458.0


def _synthetic_pseudoranges(rx_ecef, sv_ecef, clock_bias_s=0.0):
    rx = np.asarray(rx_ecef)
    diff = np.asarray(sv_ecef) - rx
    return np.linalg.norm(diff, axis=1) + _C * clock_bias_s


SV_GEOMETRY = np.array(
    [
        [2.0e7, 1.0e7, 1.5e7],
        [-2.0e7, 1.0e7, 1.5e7],
        [0.0, 2.0e7, 2.0e7],
        [0.0, -2.0e7, 1.0e7],
        [1.5e7, 0.0, 1.7e7],
        [-1.5e7, -1.0e7, 1.8e7],
        [1.0e7, -1.5e7, 1.6e7],
    ]
)


def test_raim_passes_on_clean_data():
    """No injected fault: RAIM accepts the solution on the first try."""
    truth = np.array(lla_to_ecef(40, -3, 100))
    pr = _synthetic_pseudoranges(truth, SV_GEOMETRY)
    sol = spp_solve_raim(SV_GEOMETRY, pr, sigma_pr=5.0, p_fa=1e-4)
    assert not sol["fault_detected"]
    assert not sol["raim_failed"]
    assert sol["excluded_svs"] == []
    assert sol["raim_test"] < sol["raim_threshold"]
    for i in range(3):
        assert sol["position"][i] == approx(truth[i], abs=1e-3)


def test_raim_flags_50m_bias():
    """ROADMAP acceptance: a 50 m bias on one SV is detected and excluded."""
    truth = np.array(lla_to_ecef(40, -3, 100))
    pr = _synthetic_pseudoranges(truth, SV_GEOMETRY)
    bad_sv = 2
    pr[bad_sv] += 50.0
    sol = spp_solve_raim(SV_GEOMETRY, pr, sigma_pr=5.0, p_fa=1e-4)
    assert sol["fault_detected"]
    assert not sol["raim_failed"]
    assert bad_sv in sol["excluded_svs"]
    # After excluding the bad SV, the recovered position should match truth.
    for i in range(3):
        assert sol["position"][i] == approx(truth[i], abs=1e-3)


def test_raim_gives_up_after_too_many_exclusions():
    """Two bad SVs but max_exclusions=1: RAIM reports failure."""
    truth = np.array(lla_to_ecef(40, -3, 100))
    pr = _synthetic_pseudoranges(truth, SV_GEOMETRY)
    pr[2] += 200.0
    pr[5] += 200.0
    sol = spp_solve_raim(
        SV_GEOMETRY, pr, sigma_pr=5.0, p_fa=1e-4, max_exclusions=1
    )
    assert sol["fault_detected"]
    assert sol["raim_failed"]
    assert len(sol["excluded_svs"]) == 1
    kept = sol["used_svs"]
    assert len(kept) == len(SV_GEOMETRY) - 1
    expected = pr[kept] - _synthetic_pseudoranges(
        sol["position"], SV_GEOMETRY[kept], sol["clock_bias"]
    )
    np.testing.assert_allclose(sol["residuals"], expected, atol=1e-7)


def test_raim_clock_update_alone_does_not_trigger_faults():
    truth = np.array(lla_to_ecef(40, -3, 100))
    pr = _synthetic_pseudoranges(truth, SV_GEOMETRY, clock_bias_s=3e-6)
    sol = spp_solve_raim(SV_GEOMETRY, pr, initial_guess=truth)
    assert sol["raim_test"] < 1e-12
    assert not sol["fault_detected"]
    assert not sol["raim_failed"]


@pytest.mark.parametrize("bad", range(6))
def test_raim_standardizes_high_leverage_residuals_and_maps_missing_svs(bad):
    truth = np.array([4_846_664.918, -370_195.2, 4_116_929.526])
    sv = np.insert(SV_GEOMETRY[:6], 1, np.nan, axis=0)
    pr = _synthetic_pseudoranges(truth, sv)
    pr[1] = 2e7  # Valid signal without a satellite position.
    index = bad if bad == 0 else bad + 1
    pr[index] += 250.0
    sol = spp_solve_raim(sv, pr, sigma_pr=1.0, max_exclusions=1)
    assert sol["fault_detected"]
    assert not sol["raim_failed"]
    assert sol["excluded_svs"] == [index]
    assert sol["used_svs"] == [i for i in range(len(sv)) if i not in (1, index)]
    np.testing.assert_allclose(sol["position"], truth, rtol=0, atol=1e-4)


@pytest.mark.parametrize(("n", "budget"), [(5, 2), (7, 0)])
def test_raim_keeps_failed_fit_when_no_retest_is_possible(n, budget):
    truth = np.array(lla_to_ecef(40, -3, 100))
    sv = SV_GEOMETRY[:n]
    pr = _synthetic_pseudoranges(truth, sv)
    pr[2] += 1_000.0
    sol = spp_solve_raim(sv, pr, max_exclusions=budget)
    assert sol["fault_detected"]
    assert sol["raim_failed"]
    assert sol["raim_test"] > sol["raim_threshold"]
    assert sol["excluded_svs"] == []
    assert sol["used_svs"] == list(range(n))


def test_raim_needs_five_usable_and_independent_geometry():
    pr = np.full(len(SV_GEOMETRY), 2.5e7)
    with pytest.raises(RuntimeError, match="singular"):
        spp_solve_raim(np.repeat(SV_GEOMETRY[:1], len(pr), axis=0), pr)
    pr[4:] = np.nan
    with pytest.raises(ValueError, match="5 usable"):
        spp_solve_raim(SV_GEOMETRY, pr)


@pytest.mark.parametrize(
    "options", [{"max_exclusions": -1}, {"sigma_pr": 0}, {"sigma_pr": np.nan}, {"p_fa": 1}]
)
def test_raim_rejects_invalid_settings(options):
    with pytest.raises(ValueError):
        spp_solve_raim(SV_GEOMETRY, np.full(len(SV_GEOMETRY), 2.5e7), **options)


def test_raim_rejects_too_few_sats():
    sv = SV_GEOMETRY[:4]
    pr = np.array([2.5e7, 2.6e7, 2.7e7, 2.8e7])
    with pytest.raises(ValueError):
        spp_solve_raim(sv, pr)


def test_spp_solve_kwarg_raim_matches_dedicated_function():
    """ROADMAP signature: spp_solve(..., raim=True) delegates to RAIM."""
    from rinexpy.positioning import spp_solve

    truth = np.array(lla_to_ecef(40, -3, 100))
    pr = _synthetic_pseudoranges(truth, SV_GEOMETRY)
    pr[2] += 50.0
    via_kwarg = spp_solve(SV_GEOMETRY, pr, raim=True, sigma_pr=5.0, p_fa=1e-4)
    via_func = spp_solve_raim(SV_GEOMETRY, pr, sigma_pr=5.0, p_fa=1e-4)
    assert via_kwarg["fault_detected"] == via_func["fault_detected"]
    assert via_kwarg["excluded_svs"] == via_func["excluded_svs"]
    for i in range(3):
        assert via_kwarg["position"][i] == approx(via_func["position"][i], abs=1e-9)


def test_spp_solve_default_raim_false_unchanged():
    """raim=False (default) keeps the legacy minimal return shape."""
    from rinexpy.positioning import spp_solve

    truth = np.array(lla_to_ecef(40, -3, 100))
    pr = _synthetic_pseudoranges(truth, SV_GEOMETRY)
    sol = spp_solve(SV_GEOMETRY, pr)
    assert "raim_test" not in sol
    assert "fault_detected" not in sol
    for i in range(3):
        assert sol["position"][i] == approx(truth[i], abs=1e-3)


def test_norm_quantile_endpoints():
    """Standard normal quantiles at canonical points."""
    assert _norm_quantile(0.5) == approx(0.0, abs=1e-9)
    assert _norm_quantile(0.975) == approx(1.959964, abs=1e-4)
    assert _norm_quantile(0.99) == approx(2.326348, abs=1e-4)
    # Wide-tail
    assert _norm_quantile(1 - 1e-4) == approx(3.71902, abs=1e-3)


def test_chi2_quantile_matches_table():
    """Compare small and large satellite sets to scipy.stats.chi2.isf(1e-4, df)."""
    cases = {
        1: 15.136705226623397,
        2: 18.420680743952364,
        3: 21.10751346616021,
        5: 25.744831959055876,
        10: 35.56401394195211,
        30: 67.63263025741402,
    }
    for df, expected in cases.items():
        assert _chi2_quantile(1 - 1e-4, df) == approx(expected, rel=1e-12)
        assert _chi2_threshold(1e-4, df) == approx(expected, rel=1e-12)


def test_five_satellite_fault_exceeds_exact_threshold():
    truth = np.array([4_846_664.918, -370_195.2, 4_116_929.526])
    sv = SV_GEOMETRY[:5]
    pr = _synthetic_pseudoranges(truth, sv)
    pr[1] += 7.0
    sol = spp_solve_raim(sv, pr, sigma_pr=1.0)
    # A cube-root approximation gave 16.21 here and accepted this fit.
    assert 15.14 < sol["raim_test"] < 16.2
    assert sol["raim_failed"]


def test_norm_quantile_rejects_out_of_range():
    with pytest.raises(ValueError):
        _norm_quantile(0.0)
    with pytest.raises(ValueError):
        _norm_quantile(1.0)


def test_chi2_quantile_rejects_zero_df():
    with pytest.raises(ValueError):
        _chi2_quantile(0.5, 0)
