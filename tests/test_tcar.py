"""Tests for the triple-carrier ambiguity resolution cascade."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.multifreq import (
    F1,
    F2,
    F5,
    LAMBDA_EWL_15,
    LAMBDA_EWL_25,
    LAMBDA_L1,
    LAMBDA_L2,
    LAMBDA_L5,
    extra_wide_lane_phase,
    melbourne_wubbena_ewl,
    resolve_extra_wide_lane,
    tcar_resolve,
)


def test_ewl_wavelength_is_huge():
    """EWL on GPS L2-L5 has a 5.86 m wavelength."""
    assert pytest.approx(5.86, abs=0.05) == LAMBDA_EWL_25
    # L1-L5 EWL is shorter at ~0.75 m.
    assert 0.7 < LAMBDA_EWL_15 < 0.8


def test_extra_wide_lane_phase_noise_free():
    rng = np.random.default_rng(0)
    n = 6
    truth_n5 = rng.integers(-50, 50, n)
    truth_n2 = rng.integers(-50, 50, n)
    # Synthesize phase on the noise-free range only (no ionosphere here).
    rho = 23_000_000.0 + rng.standard_normal(n) * 100.0
    phi2 = rho / LAMBDA_L2 + truth_n2
    phi5 = rho / LAMBDA_L5 + truth_n5
    ewl_truth = truth_n2 - truth_n5
    # The naive (phi2 - phi5) is NOT a clean integer because the
    # geometric range maps to different cycle counts on the two bands.
    # MW combination removes geometry; phase difference alone doesn't.
    # So just check the difference is consistent with the synthetic.
    out = extra_wide_lane_phase(phi2, phi5)
    # Reconstruct expected = rho/lambda_2 - rho/lambda_5 + (n2 - n5).
    expected = rho / LAMBDA_L2 - rho / LAMBDA_L5 + ewl_truth
    np.testing.assert_allclose(out, expected)


def test_mw_ewl_recovers_integer():
    """MW on (L2, L5) gives a float ambiguity centered on the integer
    N_EWL = N2 - N5; rounding fixes it with high confidence."""
    rng = np.random.default_rng(1)
    n = 20
    rho = 23_000_000.0 + rng.standard_normal(n) * 1000.0
    truth_n2 = rng.integers(-100, 100, n).astype(float)
    truth_n5 = rng.integers(-100, 100, n).astype(float)
    phi2 = rho / LAMBDA_L2 + truth_n2 + rng.normal(0.0, 0.001, n)
    phi5 = rho / LAMBDA_L5 + truth_n5 + rng.normal(0.0, 0.001, n)
    p2 = rho + rng.normal(0.0, 0.3, n)
    p5 = rho + rng.normal(0.0, 0.3, n)
    mw = melbourne_wubbena_ewl(phi2, phi5, p2, p5)
    expected_ewl = truth_n2 - truth_n5
    # Rounded MW should equal truth EWL integer.
    np.testing.assert_array_equal(np.round(mw).astype(int), expected_ewl.astype(int))


def test_resolve_extra_wide_lane_threshold():
    """Float values within threshold accept; outside reject."""
    mw = np.array([3.05, -2.10, 4.50, np.nan, 1.20])
    out = resolve_extra_wide_lane(mw, threshold_cycles=0.25)
    np.testing.assert_array_equal(out["N_EWL"], [3, -2, 4, 0, 1])
    # 4.50 is exactly between two integers, outside the 0.25 threshold.
    # 1.20 has |diff| = 0.20 -> accept.
    # NaN -> reject.
    assert out["fixed_mask"].tolist() == [True, True, False, False, True]


def test_tcar_full_cascade_noise_free():
    """Triple-frequency synthetic data with known integer ambiguities;
    cascade recovers all three integer sets."""
    rng = np.random.default_rng(2)
    n = 8
    rho = 23_000_000.0 + rng.standard_normal(n) * 1000.0
    truth_n1 = rng.integers(-100, 100, n).astype(float)
    truth_n2 = rng.integers(-100, 100, n).astype(float)
    truth_n5 = rng.integers(-100, 100, n).astype(float)
    phi1 = rho / LAMBDA_L1 + truth_n1
    phi2 = rho / LAMBDA_L2 + truth_n2
    phi5 = rho / LAMBDA_L5 + truth_n5
    p1 = rho + 0.0
    p2 = rho + 0.0
    p5 = rho + 0.0
    out = tcar_resolve(phi1, phi2, phi5, p1, p2, p5, min_likelihood_ratio=1)

    # Stage 1: EWL = N2 - N5
    np.testing.assert_array_equal(out["N_EWL"], (truth_n2 - truth_n5).astype(int))
    # Stage 2: WL = N1 - N2
    np.testing.assert_array_equal(out["N_WL"], (truth_n1 - truth_n2).astype(int))
    assert out["fraction_fixed"] == 1.0
    np.testing.assert_array_equal(out["N_L1"], truth_n1)
    np.testing.assert_array_equal(out["N_L2"], truth_n2)
    np.testing.assert_array_equal(out["N_L5"], truth_n5)


def test_tcar_with_phase_noise():
    """Add realistic mm-level phase noise; EWL still fixes."""
    rng = np.random.default_rng(3)
    n = 15
    rho = 23_000_000.0 + rng.standard_normal(n) * 1000.0
    truth_n1 = rng.integers(-100, 100, n).astype(float)
    truth_n2 = rng.integers(-100, 100, n).astype(float)
    truth_n5 = rng.integers(-100, 100, n).astype(float)
    phi1 = rho / LAMBDA_L1 + truth_n1 + rng.normal(0.0, 0.003, n)
    phi2 = rho / LAMBDA_L2 + truth_n2 + rng.normal(0.0, 0.003, n)
    phi5 = rho / LAMBDA_L5 + truth_n5 + rng.normal(0.0, 0.003, n)
    p1 = rho + rng.normal(0.0, 0.3, n)
    p2 = rho + rng.normal(0.0, 0.3, n)
    p5 = rho + rng.normal(0.0, 0.3, n)
    out = tcar_resolve(phi1, phi2, phi5, p1, p2, p5)
    # EWL has a 5.86 m wavelength -> code noise contributes < 0.06 cycles -> all fix.
    assert out["fixed_mask_ewl"].all()


_C = 299_792_458.0


def _three_carrier_arc(freqs, n_epochs, integers=(35, -27, -108)):
    """Range and dispersive delay vary independently across epochs."""
    t = np.arange(n_epochs)[:, None]
    rho = 23e6 + 160 * t + 2 * np.sin(t)
    delay = (4.7 + 0.001 * t) * (freqs[0] / np.asarray(freqs)) ** 2
    phase = (rho - delay) / (_C / np.asarray(freqs)) + integers
    return phase, rho + delay


@pytest.mark.parametrize(
    "freqs",
    [
        (F1, F2, F5),
        (F1, 1207.14e6, F5),  # Galileo E1/E5b/E5a
        (1561.098e6, 1207.14e6, 1268.52e6),  # BeiDou B1I/B2I/B3I
        (F5, F2, F1),  # both differences reversed
    ],
)
def test_absolute_integers_despite_geometry_and_ionosphere(freqs):
    phase, code = _three_carrier_arc(freqs, 17)
    out = tcar_resolve(
        *phase.T,
        *code.T,
        f1=freqs[0],
        f2=freqs[1],
        f5=freqs[2],
        min_likelihood_ratio=1,
    )
    assert out["fixed_mask"].all()
    np.testing.assert_array_equal(out["N_L1"], 35)
    np.testing.assert_array_equal(out["N_L2"], -27)
    np.testing.assert_array_equal(out["N_L5"], -108)
    np.testing.assert_allclose(out["float_N_L1"], 35, rtol=0, atol=2e-5)


def test_correct_lane_differences_can_hide_uncertain_common_integer():
    phase, code = _three_carrier_arc((F1, F2, F5), 3)
    # A common fractional ambiguity survives both MW differences.
    phase[1] += 0.32
    phase[2] += 1.0
    loose = tcar_resolve(*phase.T, *code.T, min_likelihood_ratio=1)
    assert loose["fixed_mask_wl"].all() and loose["fixed_mask_ewl"].all()
    np.testing.assert_array_equal(loose["fixed_mask"], [True, False, True])
    np.testing.assert_array_equal(loose["N_L1"], [35, 0, 36])
    gated = tcar_resolve(*phase.T, *code.T)
    assert not gated["fixed_mask"].any()
    assert not gated["N_L1"].any()
    np.testing.assert_allclose(gated["sigma_N_L1"], 2.670915817, atol=1e-8)
    np.testing.assert_allclose(
        gated["log_likelihood_ratio"],
        np.array([0.5, 0.18, 0.5]) / 2.670915817**2,
        rtol=0,
        atol=1e-6,
    )


def test_arc_averaging_reduces_uncertainty_with_missing_epochs():
    rng = np.random.default_rng(644)
    freqs = np.array([F1, F2, F5])
    phase, code = _three_carrier_arc(freqs, 3600)
    phase += rng.normal(0.0, 0.003, phase.shape) / (_C / freqs)
    code += rng.normal(0.0, 0.3, code.shape)
    phase[::10, 2] = np.nan
    code[1::10, 1] = np.inf
    # A separate satellite has no usable samples.
    inputs = [np.stack((v, np.full_like(v, np.nan))) for v in (*phase.T, *code.T)]
    with np.errstate(all="raise"):
        out = tcar_resolve(*inputs, axis=-1)
    np.testing.assert_array_equal(out["n_samples"], [2880, 0])
    np.testing.assert_array_equal(out["fixed_mask"], [True, False])
    np.testing.assert_array_equal(out["N_L1"], [35, 0])
    np.testing.assert_array_equal(out["N_L2"], [-27, 0])
    np.testing.assert_array_equal(out["N_L5"], [-108, 0])
    assert out["sigma_N_L1"][0] == pytest.approx(2.670915817 / np.sqrt(2880))
    assert np.isnan(out["sigma_N_L1"][1])
    assert np.isnan(out["log_likelihood_ratio"][1])


def test_common_bias_survives_likelihood_gate():
    # A unit slip present before every epoch shifts all integers together.
    # A formal likelihood ratio tests separation, not the bias model.
    phase, code = _three_carrier_arc((F1, F2, F5), 1000)
    out = tcar_resolve(*(phase + 1).T, *code.T, axis=0)
    assert out["fixed_mask"]
    assert out["N_L1"] == 36 and out["N_L2"] == -26 and out["N_L5"] == -107


def test_fit_matches_direct_weighted_solve():
    freqs = np.array([F1, F2, F5])
    phase, code = _three_carrier_arc(freqs, 1)
    code[0, 1] += 0.02
    phase[0, 2] -= 0.002
    out = tcar_resolve(*phase.T, *code.T, sigma_code_m=0.2, sigma_phase_m=0.001)
    # Independently solve the constrained model for range, ionosphere
    # and N1. Keep the phase equations in cycles.
    q, lam = (F1 / freqs) ** 2, _C / freqs
    design = np.vstack(
        (
            np.column_stack((np.ones(3), q, np.zeros(3))),
            np.column_stack((1 / lam, -q / lam, np.ones(3))),
        )
    )
    obs = np.r_[code[0], phase[0] + [0, 62, 143]]
    sigma = np.r_[np.full(3, 0.2), 0.001 / lam]
    x, *_ = np.linalg.lstsq(design / sigma[:, None], obs / sigma, rcond=None)
    cov = np.linalg.inv(design.T @ np.diag(1 / sigma**2) @ design)
    assert out["float_N_L1"][0] == pytest.approx(x[2], abs=1e-5)
    assert out["sigma_N_L1"][0] == pytest.approx(np.sqrt(cov[2, 2]), abs=1e-8)


def test_incomplete_epoch_preserves_available_lane():
    phase, code = _three_carrier_arc((F1, F2, F5), 3)
    phase[0, 0] = np.nan
    phase[1, 2] = np.inf
    phase[2, 1] = np.inf
    with np.errstate(all="raise"):
        out = tcar_resolve(*phase.T, *code.T)
        ewl = resolve_extra_wide_lane(np.array([np.inf, np.nan, -np.inf]))
    np.testing.assert_array_equal(out["fixed_mask_ewl"], [True, False, False])
    np.testing.assert_array_equal(out["fixed_mask_wl"], [False, True, False])
    assert not out["fixed_mask"].any() and not ewl["fixed_mask"].any()


@pytest.mark.parametrize(
    "options",
    [
        {"f5": F1},
        {"f1": np.nan},
        {"sigma_code_m": 0.0},
        {"sigma_phase_m": -0.1},
        {"threshold_wl": -0.2},
        {"min_likelihood_ratio": 0.1},
        {"axis": 2},
    ],
)
def test_bad_model_rejected(options):
    phase, code = _three_carrier_arc((F1, F2, F5), 1)
    with pytest.raises(ValueError):
        tcar_resolve(*phase.T, *code.T, **options)
