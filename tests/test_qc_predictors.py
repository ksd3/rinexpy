"""Independent reference checks for history-dependent cycle slip detectors."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.qc import (
    SlipDiagnostics,
    detect_slips_geometry_free,
    detect_slips_gf_polynomial,
    detect_slips_mw,
)

L1 = 299_792_458 / 1575.42e6
L2 = 299_792_458 / 1227.60e6


def _quadratic_reference(series, t, resets, window, limit):
    """Refit each epoch from scratch, without cached weights or batched solves."""
    history = []
    flags = np.zeros(len(series), dtype=bool)
    innovations = np.full(len(series), np.nan)
    for i, current in enumerate(series):
        if not np.isfinite(current):
            history.clear()
            continue
        if resets[i] or (i and t[i] - t[i - 1] > 60):
            history.clear()
        if len(history) >= window:
            ix = history[-window:]
            x = t[ix] - t[i]
            design = np.column_stack((np.ones(window), x, x**2))
            expected = np.linalg.lstsq(design, series[ix], rcond=None)[0][0]
            innovations[i] = current - expected
            if abs(innovations[i]) > limit:
                flags[i] = True
                history.clear()
        history.append(i)
    return flags, innovations


@pytest.mark.parametrize("window", [3, 5, 10, 32])
@pytest.mark.parametrize("irregular", [False, True])
def test_quadratic_fit_matches_independent_reference_across_gaps_and_slips(window, irregular):
    rng = np.random.default_rng(508)
    steps = rng.choice([0.25, 1.0, 3.5], size=1500) if irregular else np.ones(1500)
    steps[[240, 960]] = 61
    t = np.cumsum(steps)
    gf = 12 + 0.002 * t - 2e-7 * t**2 + rng.normal(0, 0.0002, len(t))
    gf[125:] -= 2.2
    gf[126:] += 0.3
    gf[240:] += 4
    gf[[333, 470, 471, 1200]] = np.nan
    gf[335:] += 3.5
    gf[600:] -= 15
    gf[720:] += 1.5
    gf[1150:] -= 0.5
    gf[1460:] += 0.4
    resets = np.isin(np.arange(len(t)), [600, 1460])
    phase1 = gf / L1
    phase2 = np.zeros_like(gf)
    result = detect_slips_gf_polynomial(
        phase1,
        phase2,
        time=t,
        window=window,
        resets=resets,
        threshold_m=0.075,
        return_diagnostics=True,
    )
    assert isinstance(result, SlipDiagnostics)
    assert result.units == "m"
    flags, residuals = _quadratic_reference(gf, t, resets, window, 0.075)
    np.testing.assert_equal(result.slips, flags)
    np.testing.assert_equal(result.tested, np.isfinite(residuals))
    np.testing.assert_allclose(result.residual, residuals, atol=2e-10, rtol=0)
    np.testing.assert_equal(result.threshold[result.tested], 0.075)
    assert np.isnan(result.threshold[~result.tested]).all()


def test_quadratic_prediction_distinguishes_smooth_drift_from_a_one_cycle_jump():
    t = np.arange(120)
    rho = 20_000_000 + 300 * t
    first = (rho + 0.08 * t + 0.0001 * t**2) / L1
    second = rho / L2
    first[43:] += 1
    assert detect_slips_geometry_free(first, second).sum() == 119
    detected = detect_slips_gf_polynomial(first, second)
    np.testing.assert_equal(np.flatnonzero(detected), [43])


def test_equal_cycle_jumps_cancel_in_mw_but_are_visible_in_geometry_free_prediction():
    t = np.arange(100)
    rho = 21_500_000 + t * 500
    first = rho / L1 + (t >= 60)
    second = rho / L2 + (t >= 60)
    assert not detect_slips_mw(first, second, rho, rho).any()
    detected = detect_slips_gf_polynomial(first, second, time=1, return_diagnostics=True)
    np.testing.assert_equal(np.flatnonzero(detected.slips), [60])
    assert detected.threshold[60] == pytest.approx(1.5 * (L2 - L1) * (1 - np.exp(-1 / 60) / 2))
    assert detected.residual[60] == pytest.approx(L1 - L2, abs=1e-8)
    assert not detected.tested[61:70].any()
    assert detected.tested[70]


def test_sampling_threshold_accepts_actual_datetimes_and_optional_picoseconds():
    times = np.datetime64("2025-01-01", "ns") + np.array([0, 0, 0, 1, 2, 3], "timedelta64[ns]")
    axis = xr.DataArray(
        times,
        dims="time",
        coords={"time_residual_ps": ("time", [997, 998, 999, 0, 0, 0])},
    )
    first = np.r_[np.ones(3), np.full(3, 2)]
    second = np.ones(6)
    detected = detect_slips_gf_polynomial(first, second, time=axis, window=3)
    assert np.flatnonzero(detected).tolist() == [3]
    stamps = np.datetime64("2025-01-01", "ns") + np.array([0, 1, 2, 3, 33, 93], "timedelta64[s]")
    result = detect_slips_gf_polynomial(
        second, second, time=stamps, window=3, return_diagnostics=True
    )
    expected = 1.5 * (L2 - L1) * (1 - np.exp(-np.array([1, 30, 60]) / 60) / 2)
    np.testing.assert_allclose(result.threshold[3:], expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("n", [0, 1, 9, 10])
def test_short_arcs_remain_untested(n):
    values = np.arange(n)
    result = detect_slips_gf_polynomial(values, values, return_diagnostics=True)
    assert not result.tested.any()
    assert not result.slips.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 2},
        {"time": 0},
        {"max_gap_s": np.nan},
        {"time": np.arange(4)},
        {"time": [0, 1, 2, 2, 3]},
        {"time_constant_s": -1},
        {"resets": [True]},
        {"threshold_m": -0.1},
    ],
)
def test_bad_sampling_or_predictor_parameters(kwargs):
    with pytest.raises(ValueError):
        detect_slips_gf_polynomial(np.ones(5), np.ones(5), **kwargs)
