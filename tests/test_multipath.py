"""Tests for the MP1/MP2 multipath metrics."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest
from pytest import approx

from rinexpy.qc import mp1, mp2, multipath_rms

_C = 299_792_458.0
_F_L1 = 1575.42e6
_F_L2 = 1227.60e6
_LAMBDA_L1 = _C / _F_L1
_LAMBDA_L2 = _C / _F_L2


def _make_synthetic(n=200, *, code_rms=0.5, phase_rms=0.005, seed=0):
    """Synthetic dual-freq obs with shared geometry, constant ambiguity, no iono."""
    rng = np.random.default_rng(seed)
    rho = 2.5e7 + np.arange(n) * 100.0
    n1_m = 1000.0 * _LAMBDA_L1
    n2_m = 1500.0 * _LAMBDA_L2
    p1 = rho + rng.normal(0, code_rms, n)
    p2 = rho + rng.normal(0, code_rms, n)
    l1 = rho + n1_m + rng.normal(0, phase_rms, n)
    l2 = rho + n2_m + rng.normal(0, phase_rms, n)
    return p1, p2, l1, l2


def test_mp1_cancels_geometry():
    """Noiseless inputs: MP1 series is a constant (the carrier ambiguity combo)."""
    p1, _, l1, l2 = _make_synthetic(code_rms=0, phase_rms=0)
    series = mp1(p1, l1, l2)
    assert series.std() < 1e-6


def test_mp2_cancels_geometry():
    """Same for MP2."""
    _, p2, l1, l2 = _make_synthetic(code_rms=0, phase_rms=0)
    series = mp2(p2, l1, l2)
    assert series.std() < 1e-6


def test_mp1_picks_up_code_noise():
    """0.5 m code noise => MP1 std picks up roughly the same scale."""
    p1, _, l1, l2 = _make_synthetic(code_rms=0.5, phase_rms=0.005, seed=42)
    s = np.std(mp1(p1, l1, l2))
    assert 0.3 < s < 1.0


def test_multipath_rms_no_slips():
    """No slip mask: RMS equals std around the mean."""
    p1, _, l1, l2 = _make_synthetic(code_rms=0.5, seed=42)
    series = mp1(p1, l1, l2)
    rms = multipath_rms(series)
    expected = float(np.std(series - series.mean()))
    assert rms == approx(expected, rel=1e-6)


def test_multipath_rms_splits_on_slips():
    """With slips, RMS is averaged over per-arc detrended series."""
    n = 300
    p1, _, l1, l2 = _make_synthetic(n=n, code_rms=0.5, seed=7)
    series = mp1(p1, l1, l2)
    slips = np.zeros(n, dtype=bool)
    slips[100] = True
    slips[200] = True
    rms = multipath_rms(series, slips=slips)
    # The per-arc RMS should be close to the full-series RMS for a
    # stationary noise series (no per-arc bias jumps).
    assert 0.3 < rms < 1.0


def test_multipath_rms_handles_nan():
    """NaN epochs are dropped, not propagated."""
    s = np.array([1.0, np.nan, 2.0, 3.0, np.nan])
    rms = multipath_rms(s)
    expected = float(np.std(np.array([1.0, 2.0, 3.0]) - 2.0))
    assert rms == approx(expected, abs=1e-9)


def test_multipath_rms_returns_nan_on_empty():
    """All-NaN input gives NaN."""
    s = np.array([np.nan, np.nan])
    assert np.isnan(multipath_rms(s))


def test_multipath_rms_remaps_boundaries_over_missing_epochs_and_empty_arcs():
    # The two usable arcs have values [1, 3] and [6, 7, 8]. A singleton
    # and all-empty arcs do not contribute to their equal-weight average.
    series = np.array([np.nan, 1, 3, np.nan, np.inf, 55, np.nan, 6, 7, 8, np.nan])
    flags = np.isin(np.arange(len(series)), [0, 3, 4, 6, 10])
    expected = (1 + np.sqrt(2 / 3)) / 2
    assert multipath_rms(series, slips=flags) == approx(expected, abs=1e-12)
    assert np.isnan(multipath_rms(series, slips=np.ones(len(series), dtype=bool)))


def test_multipath_rms_large_offsets_matches_independent_arc_statistics():
    rng = np.random.default_rng(2018)
    flags = rng.random(50_000) < 0.03
    offsets = np.where(flags.cumsum() % 2 == 0, -1e12, 1e12)
    series = offsets + rng.normal(0, 0.005, len(flags))
    series[rng.random(len(flags)) < 0.4] = np.nan
    rms = []
    for arc in np.split(series, np.flatnonzero(flags)):
        values = arc[np.isfinite(arc)]
        if len(values) >= 2:
            rms.append(np.std(values - values[0]))
    np.testing.assert_allclose(multipath_rms(series, flags), np.mean(rms), atol=1e-14, rtol=0)


def test_mp_formulae_match_expected_constants():
    """Spot-check the GPS L1/L2 weight constants vs the textbook values."""
    p1, p2, l1, l2 = _make_synthetic(n=1, code_rms=0, phase_rms=0)
    # Pick concrete inputs and compute mp1 by hand.
    p1[0] = 100.0
    l1[0] = 50.0
    l2[0] = 40.0
    alpha = (_F_L1 / _F_L2) ** 2
    k = 2.0 / (alpha - 1.0)
    expected_mp1 = p1[0] - (1 + k) * l1[0] + k * l2[0]
    assert mp1(p1, l1, l2)[0] == approx(expected_mp1, abs=1e-9)
    k2 = 2.0 * alpha / (alpha - 1.0)
    expected_mp2 = p2[0] - k2 * l1[0] + (k2 - 1) * l2[0]
    assert mp2(p2, l1, l2)[0] == approx(expected_mp2, abs=1e-9)


@pytest.mark.parametrize("f1,f2", [(_F_L1, _F_L2), (1176.45e6, 1191.795e6)])
@pytest.mark.parametrize("method", [mp1, mp2])
def test_multipath_precision_with_shared_range_and_close_carriers(method, f1, f2):
    """Use decimal arithmetic to evaluate the original weighted range formula."""
    code, first, second = 24000001.123, 24000062.952, 24000198.355
    p, l1, l2, a, b = map(Decimal.from_float, (code, first, second, f1, f2))
    alpha = (a / b) ** 2
    if method is mp1:
        k = 2 / (alpha - 1)
        expected = p - (1 + k) * l1 + k * l2
    else:
        k = 2 * alpha / (alpha - 1)
        expected = p - k * l1 + (k - 1) * l2
    actual = method([code], [first], [second], f1=f1, f2=f2)
    assert actual[0] == approx(float(expected), rel=0, abs=5e-12)


def test_multipath_cancels_first_order_ionosphere_in_aligned_multisatellite_arrays():
    distance = (2.2e7 + 100 * np.arange(30)).reshape(10, 3)
    delay1 = np.linspace(1, 10, 30).reshape(distance.shape)
    delay2 = delay1 * (_F_L1 / _F_L2) ** 2
    phase1, phase2 = distance - delay1, distance - delay2
    noise = np.sin(delay1)
    arrays = [distance + delay1 + noise, distance + delay2 - noise, phase1, phase2]
    snapshots = [values.copy() for values in arrays]
    np.testing.assert_allclose(mp1(arrays[0], phase1, phase2), noise, rtol=0, atol=3e-8)
    np.testing.assert_allclose(mp2(arrays[1], phase1, phase2), -noise, rtol=0, atol=3e-8)
    np.testing.assert_equal(arrays, snapshots)


@pytest.mark.parametrize("method", [mp1, mp2])
def test_multipath_rejects_unintended_broadcasting_and_invalid_carriers(method):
    values = np.arange(20)
    with pytest.raises(ValueError, match="shape"):
        method(values[:, None], values, values)
    for f in [np.inf, np.nan, -500, 0, _F_L2, True]:
        with pytest.raises(ValueError, match="frequencies"):
            method(values, values, values, f1=f)
