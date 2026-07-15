"""Independent reference checks for history-dependent cycle slip detectors."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.qc import (
    SlipDiagnostics,
    detect_slips,
    detect_slips_code_phase,
    detect_slips_geometry_free,
    detect_slips_gf_polynomial,
    detect_slips_mw,
    detect_slips_mw_adaptive,
)

L1 = 299_792_458 / 1575.42e6
L2 = 299_792_458 / 1227.60e6


def _code_phase_reference(values, t, resets, window):
    """Literal rolling history, centering each window before taking statistics."""
    flags = np.zeros(len(values), dtype=bool)
    sigma = np.full(len(values), np.nan)
    residual = np.full(len(values), np.nan)
    history = []
    for k, value in enumerate(values):
        if not np.isfinite(value):
            history.clear()
            continue
        if resets[k] or (k and t[k] - t[k - 1] > 60):
            history.clear()
        if len(history) >= window:
            previous = np.array(history[-window:]) - value
            residual[k] = -np.mean(previous)
            sigma[k] = np.std(previous)
            if abs(residual[k]) > max(6 * sigma[k], 1):
                flags[k] = True
                history.clear()
        history.append(value)
    return flags, residual, sigma


@pytest.mark.parametrize("window", [2, 3, 20, 37, 100, 301])
def test_code_phase_agrees_with_rolling_mean_including_resets_and_gaps(window):
    rng = np.random.default_rng(748)
    t = np.arange(1800)
    seconds = 2 * t + 120 * (t >= 640)
    resets = t == 1010
    code = 24e6 + 500 * t + 0.08 * t**2 + rng.normal(0, 0.05, len(t))
    phase = (24e6 + 500 * t + 0.08 * t**2) / L2 - 1e8
    phase[312:] += 8
    phase[640:] += 1e9
    phase[1010:] -= 30
    phase[1103] = np.nan
    code[1437] = np.inf
    phase[1798:] -= 8
    result = detect_slips_code_phase(
        phase,
        code,
        time=seconds,
        resets=resets,
        wavelength_m=L2,
        window=window,
        return_diagnostics=True,
    )
    expected, residual, sigma = _code_phase_reference(phase - code / L2, seconds, resets, window)
    assert result.units == "cycles"
    np.testing.assert_equal(result.slips, expected)
    np.testing.assert_allclose(result.residual, residual, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(result.sigma, sigma, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(result.threshold, np.maximum(1, 6 * sigma))


def test_single_frequency_geometry_and_clock_changes_cancel():
    t = np.arange(2500)
    distance = 22e6 + 1500 * t - 0.03 * t**2 + 300 * (t >= 1500)
    code = distance + np.random.default_rng(3).normal(0, 0.15, len(t))
    phase = distance / L1 + 722 + 9 * (t >= 723) - 11 * (t >= 1780)
    np.testing.assert_equal(np.flatnonzero(detect_slips_code_phase(phase, code)), [723, 1780])


def test_code_phase_exact_floor_and_start_new_history_at_slip():
    phase = np.array([0, 0, 0, 1, 1, 5, 5, 5, 3], dtype=float)
    result = detect_slips_code_phase(
        phase, np.zeros_like(phase), window=3, sigma_multiplier=1, return_diagnostics=True
    )
    np.testing.assert_equal(np.flatnonzero(result.slips), [5, 8])
    np.testing.assert_equal(np.flatnonzero(result.tested), [3, 4, 5, 8])
    np.testing.assert_equal(result.threshold[result.tested], 1)
    assert np.isnan(result.sigma[~result.tested]).all()


@pytest.mark.parametrize("n", [0, 1, 100])
def test_short_code_phase_series_have_no_window(n):
    result = detect_slips_code_phase(np.ones(n), np.ones(n), return_diagnostics=True)
    assert not result.tested.any()
    assert not result.slips.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 1},
        {"window": 3.1},
        {"sigma_multiplier": 0},
        {"wavelength_m": np.inf},
        {"minimum_threshold_cycles": -1},
        {"max_gap_s": 0},
        {"resets": [0, 1]},
    ],
)
def test_invalid_code_phase_parameters(kwargs):
    with pytest.raises(ValueError):
        detect_slips_code_phase(np.ones(10), np.ones(10), **kwargs)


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


def _mw_test_series(ambiguity, **kwargs):
    # Isolate the wide-lane term with zero synthetic code.
    zeros = np.zeros(len(ambiguity))
    return detect_slips_mw_adaptive(
        np.asarray(ambiguity), zeros, zeros, zeros, return_diagnostics=True, **kwargs
    )


def test_adaptive_mw_uses_prior_scatter_and_restarts_at_the_slip():
    result = _mw_test_series([10, 10.25, 10.125, 14, 14.5], minimum_threshold_cycles=0)
    assert result.units == "cycles"
    variance2 = (0.5**2 + 0.25**2) / 2
    variance3 = 2 * variance2 / 3
    expected = np.sqrt([np.nan, 0.5**2, variance2, variance3, 0.5**2])
    np.testing.assert_allclose(result.sigma, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(result.threshold, 4 * expected, atol=1e-14, rtol=0)
    np.testing.assert_equal(result.residual, [np.nan, 0.25, 0, 3.875, 0.5])
    np.testing.assert_equal(np.flatnonzero(result.slips), [3])


def test_adaptive_mw_warmup_gap_and_missing_data_do_not_report_false_events():
    t = np.arange(20)
    offsets = 10 * ((t >= 5).astype(int) + (t >= 9) + (t >= 15))
    series = offsets.astype(float)
    series[8] = np.nan
    result = _mw_test_series(series, time=t + 90 * (t >= 5), min_history=3, resets=t == 15)
    assert not result.slips.any()
    np.testing.assert_equal(np.flatnonzero(result.tested), [3, 4, 12, 13, 14, 18, 19])


def test_adaptive_mw_threshold_floor_and_strict_comparison():
    values = np.zeros(6000)
    values[2048] = 0.5
    values[4096:] = 0.75
    result = _mw_test_series(values)
    assert result.threshold[2048] == 0.5
    assert not result.slips[2048]
    np.testing.assert_equal(np.flatnonzero(result.slips), [4096])
    assert result.threshold[4097] == 2


def test_adaptive_mw_suppresses_noise_candidates_but_finds_known_wide_lane_jumps():
    rng = np.random.default_rng(284)
    n = 6000
    t = np.arange(n)
    rho = 22e6 + 80 * t
    ion1 = 4 + np.sin(t / 120)
    ion2 = ion1 * (L2 / L1) ** 2
    phase1 = (rho - ion1) / L1 + 500 + (t >= 1500) * 4
    phase2 = (rho - ion2) / L2 - 100 + (t >= 4500) * 5
    p1 = rho + ion1 + rng.normal(0, 0.3, n)
    p2 = rho + ion2 + rng.normal(0, 0.3, n)
    raw = detect_slips_mw(phase1, phase2, p1, p2)
    adaptive = detect_slips_mw_adaptive(phase1, phase2, p1, p2, min_history=5)
    assert raw.sum() > 500
    assert adaptive[1500] and adaptive[4500]
    assert adaptive.sum() <= 5

    obs = xr.Dataset(
        {
            "L1": ("time", phase1),
            "L2": ("time", phase2),
            "P1": ("time", p1),
            "P2": ("time", p2),
        },
        coords={"sv": "G08", "time": t},
        attrs={"version": 2.11},
    )
    report = detect_slips(obs, adaptive=True, as_mask=True)
    np.testing.assert_equal(report["slips_by_sv"]["<single>"], adaptive)
    assert report["methods_by_sv"]["<single>"] == "mw"
    assert report["checks_by_sv"]["<single>"]["gf"] == 0


def test_adaptive_mw_respects_power_half_cycles_lock_loss_and_time_gaps():
    t = np.arange(70)
    distance = 24e6 + 300 * t
    phase = distance / L1 + 20 * (t >= 14) - 15 * (t >= 32) + 8 * (t >= 48) + 4 * (t >= 58)
    code2 = distance.copy()
    code2[60] = np.nan
    obs = xr.Dataset(
        {
            "L1C": ("time", phase),
            "L2W": ("time", distance / L2),
            "C1C": ("time", distance),
            "C2W": ("time", code2),
            "L1Clli": ("time", 2 * ((t >= 14) & (t < 16)) + (t == 40)),
        },
        coords={
            "time": t + 60 * (t >= 48),
            "epoch_flag": ("time", t == 32),
            "sv": "G20",
        },
    )
    report = detect_slips(obs, adaptive=True)
    assert report["loss_of_lock_by_sv"]["<single>"] == [40]
    assert report["arc_starts_by_sv"]["<single>"] == [0, 16, 32, 40, 48, 58]
    assert report["slips_by_sv"]["<single>"] == [40, 58]
    # No GF tests at the code dropout during recovery from the MW jump.
    assert report["checks_by_sv"]["<single>"]["gf"] == 0


def test_adaptive_code_phase_covers_sparse_single_frequency_observations():
    t = np.arange(420)
    distance = 24e6 + 200 * t + 0.05 * t**2 + 100 * (t >= 105)
    phase = distance / L1 + 10 * (t >= 115) + 30 * (t >= 200) - 7 * (t >= 348)
    obs = xr.Dataset(
        {
            "L1C": ("time", phase),
            "C1C": ("time", distance),
            "L1Clli": ("time", 2 * (t == 160) + (t == 161)),
        },
        coords={"time": 30 * t, "epoch_flag": ("time", t == 200), "sv": "S20"},
    )
    assert detect_slips(obs)["methods_by_sv"]["<single>"] == "none"
    report = detect_slips(obs, adaptive=True)
    assert report["methods_by_sv"]["<single>"] == "code_phase"
    assert report["checks_by_sv"]["<single>"]["code_phase"] == 65
    assert report["slips_by_sv"]["<single>"] == [115, 161, 348]
    assert report["arc_starts_by_sv"]["<single>"] == [0, 115, 161, 200, 348]


def test_adaptive_gf_uses_cadence_threshold_unless_overridden():
    t = np.arange(30)
    obs = xr.Dataset(
        {
            "L1": ("time", 200000 + 0.052 * (t >= 15) / L1),
            "L2": ("time", np.full(len(t), 150000)),
        },
        coords={"time": 30 * t, "sv": "G21"},
    )
    assert detect_slips(obs)["slips_by_sv"]["<single>"] == [15]
    assert detect_slips(obs, adaptive=True)["slips_by_sv"]["<single>"] == []
    fixed = detect_slips(obs, adaptive=True, threshold_m_gf=0.05)
    assert fixed["slips_by_sv"]["<single>"] == [15]
    with pytest.raises(ValueError, match="adaptive"):
        detect_slips(obs, adaptive="false")


@pytest.mark.parametrize("adaptive", [False, True])
def test_optional_gf_step_check_works_during_warmup_and_at_equal_wide_lane_steps(adaptive):
    t = np.arange(45)
    distance = 21e6 + 70 * t
    # The first step occurs during adaptive MW warm-up. The second jump
    # produces no MW change, since both carriers slip by the same cycles.
    first = distance / L1 + 9 * (t >= 3) + 12 * (t >= 17)
    second = distance / L2 + 12 * (t >= 17)
    obs = xr.Dataset(
        {
            "L1C": ("time", first),
            "L2W": ("time", second),
            "C1C": ("time", distance),
            "C2W": ("time", distance),
        },
        coords={"time": 30 * t, "sv": "G03"},
    )
    baseline = detect_slips(obs, adaptive=adaptive)
    assert "gf_jumps_by_sv" not in baseline
    assert 17 not in baseline["slips_by_sv"]["<single>"]
    if adaptive:
        assert 3 not in baseline["slips_by_sv"]["<single>"]

    result = detect_slips(obs, adaptive=adaptive, max_gf_step_m=0.5, as_mask=True)
    np.testing.assert_equal(result["slips_by_sv"]["<single>"], (t == 3) | (t == 17))
    np.testing.assert_equal(result["gf_jumps_by_sv"]["<single>"], (t == 3) | (t == 17))
    np.testing.assert_equal(result["arc_starts_by_sv"]["<single>"], np.isin(t, [0, 3, 17]))
    checks = result["checks_by_sv"]["<single>"]
    assert checks["gf_step"] == len(t) - 1
    assert checks["mw"] == (32 if adaptive else 42)


def test_gf_step_check_never_spans_power_half_cycle_or_loss_of_lock():
    t = np.arange(15)
    first = 150000 + 10 * t
    obs = xr.Dataset(
        {
            "L1C": ("time", first),
            "L2W": ("time", np.full(len(t), 300000)),
            "L2Wlli": ("time", 2 * (t == 5) + (t == 9)),
        },
        coords={
            "time": t + 90 * (t >= 11),
            "sv": "G20",
            "epoch_flag": ("time", t == 2),
        },
    )
    result = detect_slips(obs, adaptive=True, max_gf_step_m=1)
    assert result["gf_jumps_by_sv"]["<single>"] == [1, 3, 4, 7, 8, 10, 12, 13, 14]
    assert result["checks_by_sv"]["<single>"]["gf_step"] == 9
    assert result["methods_by_sv"]["<single>"] == "gf_step"
    assert 9 in result["slips_by_sv"]["<single>"]
    for invalid in [True, -2, 0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="max_gf_step_m"):
            detect_slips(obs, max_gf_step_m=invalid)


@pytest.mark.parametrize("n", [0, 1])
def test_short_mw_series_stay_untested(n):
    result = _mw_test_series(np.ones(n))
    assert not result.tested.any()
    assert not result.slips.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma_multiplier": -1},
        {"initial_sigma_cycles": 0},
        {"minimum_threshold_cycles": np.inf},
        {"min_history": True},
        {"min_history": 0},
        {"resets": [0, 1]},
        {"time": np.nan},
    ],
)
def test_bad_mw_parameters(kwargs):
    with pytest.raises(ValueError):
        _mw_test_series([1, 2, 3], **kwargs)
