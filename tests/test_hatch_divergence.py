"""Divergence-free code smoothing with known dispersive carrier advances."""

import numpy as np
import pytest

from rinexpy import qc

F1, F2 = 1_575_420_000, 1_227_600_000
LIGHT = 299_792_458


@pytest.mark.parametrize("f1,f2", [(F1, F2), (F2, F1), (1_575_420_000, 1_176_450_000)])
def test_smoothing_tracks_code_delay_during_a_linear_ionospheric_ramp(f1, f2):
    t = np.arange(4096)
    range_m = 22e6 + 120 * t + 12e3 * np.sin(0.001 * t)
    rate = 0.002
    delay = 1.2 + rate * t
    code = range_m + delay
    phase1 = range_m - delay + 1200 * LIGHT / f1
    phase2 = range_m - delay * (f1 / f2) ** 2 - 430 * LIGHT / f2
    window = 120
    ordinary = qc.hatch_filter(code, phase1, window=window)
    # A linear drift produces a steady-state lag of twice the change
    # per epoch for each epoch of the filter's mean age.
    assert ordinary[-1] - code[-1] == pytest.approx(-2 * rate * (window - 1), abs=1e-6)
    actual = qc.hatch_filter_divergence_free(code, phase1, phase2, window=window, f1=f1, f2=f2)
    np.testing.assert_allclose(actual, code, atol=5e-7, rtol=0)


@pytest.mark.parametrize("native", [False, True])
def test_reference_smoothed_code_minus_carrier_with_noise_slips_and_gaps(monkeypatch, native):
    if native and not qc._native.have_hatch_filter():
        pytest.skip("native extension unavailable")
    monkeypatch.setattr(qc._native, "have_hatch_filter", lambda: native)
    rng = np.random.default_rng(6819)
    t = np.arange(2810)
    rho = 22e6 + 14_000 * np.sin(0.001 * t)
    delay = 5 + 1.2 * np.cos(0.021 * t)
    code = rho + delay + rng.normal(0, 0.8, t.size)
    first = rho - delay + rng.normal(0, 0.003, t.size)
    second = rho - delay * (F1 / F2) ** 2 + rng.normal(0, 0.005, t.size)
    second[64:] -= 7 * LIGHT / F2
    first[2048:] += 30 * LIGHT / F1
    flags = (t == 64) | (t == 2048)
    first[490], second[1023], code[2497] = np.nan, np.inf, -np.inf
    originals = [a.copy() for a in (code, first, second)]

    # Average the code-minus-carrier combination directly on each arc
    # instead of updating the smoothed code with differenced phase.
    age = 0
    mean = 0.0
    expected = np.full(t.size, np.nan)
    for k in t:
        if not np.isfinite([code[k], first[k], second[k]]).all():
            age = 0
            continue
        age = 1 if flags[k] else min(100, age + 1)
        phase = ((F1**2 + F2**2) * first[k] - 2 * F2**2 * second[k]) / (F1**2 - F2**2)
        mean += (code[k] - phase - mean) / age
        expected[k] = phase + mean
    actual = qc.hatch_filter_divergence_free(code, first, second, slips=flags)
    np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=0)
    starts = [0, 64, 491, 1024, 2048, 2498]
    np.testing.assert_array_equal(actual[starts], code[starts])
    np.testing.assert_array_equal([code, first, second], originals)


def test_series_require_aligned_data_and_valid_frequencies():
    x = np.arange(5)
    smoother = qc.hatch_filter_divergence_free
    with pytest.raises(ValueError, match="match shape"):
        smoother(x, x, x[:-1])
    with pytest.raises(ValueError, match="one-dimensional"):
        smoother(x, x[:, None], x)
    with pytest.raises(ValueError, match="slips"):
        smoother(x, x, x, slips=x)
    with pytest.raises(ValueError, match="window"):
        smoother(x, x, x, window=-1)
    with pytest.raises(ValueError, match="distinct"):
        smoother(x, x, x, f2=F1)
    with pytest.raises(ValueError, match="frequencies"):
        smoother(x, x, x, f1=np.nan)
    assert smoother(x[:0], x[:0], x[:0]).size == 0
