"""Independent code and carrier jumps, gaps and sparse clock references."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2
from rinexpy.ppp import ppp_solve

from .test_ppp_driver import _synth_session

_C = 299_792_458.0
_CODE = (("C1C", 1.0), ("C2W", 1.0))
_PHASE = (("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2))


def _session(dt=1):
    return _synth_session(n_epochs=120, n_sv=12, sigma_code_m=0, sigma_phase_m=0, dt_s=dt)


def _shift(obs, meters, channels, times=slice(60, None), sv=slice(None)):
    for key, wavelength in channels:
        obs[key].values[times, sv] += meters / wavelength


@pytest.mark.parametrize("wet", [False, True])
@pytest.mark.parametrize("links", [[1], [1, 4], [1, 4, 6]])
def test_sparse_code_and_phase_false_lock(wet, links):
    # G02, G05 and G07 are all above the elevation mask at the bad epoch.
    obs, sp3, clk, _ = _session()
    for key, _ in _CODE:
        obs[key].values[60, np.setdiff1d(np.arange(12), links)] = np.nan
    clean = obs.copy(deep=True)
    _shift(clean, np.nan, _CODE + _PHASE, 60, 1)
    expected = ppp_solve(clean, sp3, clk, estimate_zwd=wet)
    _shift(obs, 38_000_000.0, _CODE + _PHASE, 60, 1)
    result = ppp_solve(obs, sp3, clk, estimate_zwd=wet)
    row = result["trace"][60]
    assert row["code_outliers"] == ["G02"]
    assert row["ambiguity_resets"] == ["G02"]
    assert not row["clock_reset"]
    assert result["position"] == expected["position"]
    assert result["clock_bias_s"] == expected["clock_bias_s"]


@pytest.mark.parametrize("dt", [1, 30])
@pytest.mark.parametrize(
    ("channels", "power", "reset_clock", "reset_phase"),
    [
        (_CODE + _PHASE, False, True, False),
        (_CODE + _PHASE, True, True, True),
        (_CODE, False, True, True),
        (_PHASE, False, False, True),
    ],
)
def test_receiver_clock_jump(dt, channels, power, reset_clock, reset_phase):
    obs, sp3, clk, truth = _session(dt)
    _shift(obs, 0.001 * _C, channels)
    if power:
        obs["epoch_flag"] = ("time", (np.arange(120) == 60).astype(int))
    result = ppp_solve(obs, sp3, clk)
    rows = result["trace"]
    assert sum(row["clock_reset"] for row in rows) == int(reset_clock)
    assert rows[60]["clock_reset"] == reset_clock
    assert not any(row["code_outliers"] for row in rows)
    assert len(rows[60]["ambiguity_resets"]) == (rows[60]["n_used"] if reset_phase else 0)
    np.testing.assert_allclose(
        [r["position"] for r in rows], np.tile(truth, (120, 1)), rtol=0, atol=1e-4
    )
    measured = rows[-1]["clock_bias_s"] - rows[59]["clock_bias_s"]
    assert measured == pytest.approx(0.001 if reset_clock else 0.0, abs=1e-12)


def test_mixed_clock_support_requires_independent_links():
    obs, sp3, clk, truth = _session()
    _shift(obs, -0.001 * _C, _CODE + _PHASE)
    _shift(obs, np.nan, _CODE, 60, np.delete(np.arange(12), 1))
    _shift(obs, np.nan, _PHASE, 60, np.delete(np.arange(12), 4))
    result = ppp_solve(obs, sp3, clk)
    row = result["trace"][60]
    assert row["n_used"] == 2 and row["clock_reset"]
    assert row["code_outliers"] == []
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)

    # The same blunder on both channels of one SV is insufficient evidence.
    obs, sp3, clk, truth = _session()
    _shift(obs, np.nan, _CODE + _PHASE, 60, np.delete(np.arange(12), 1))
    _shift(obs, -0.001 * _C, _CODE + _PHASE, 60, 1)
    result = ppp_solve(obs, sp3, clk)
    assert result["n_epochs"] == 119
    assert not any(row["clock_reset"] for row in result["trace"])
    assert "G02" in result["trace"][60]["ambiguity_resets"]
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)


def test_clock_without_code_and_discontinuous_phase():
    obs, sp3, clk, truth = _session()
    _shift(obs, 0.001 * _C, _CODE + _PHASE)
    _shift(obs, np.nan, _CODE, 60)
    _shift(obs, 45_000.0, _PHASE, sv=1)
    fixed = ppp_solve(obs, sp3, clk)
    row = fixed["trace"][60]
    assert row["clock_reset"]
    assert row["ambiguity_resets"] == ["G02"]
    np.testing.assert_allclose(fixed["position"], truth, atol=1e-4, rtol=0)


def test_persistent_phase_step_after_product_outage_is_a_new_arc():
    obs, sp3, clk, truth = _session(30)
    _shift(obs, -200_000.0, _PHASE)
    clk["bias"].loc[{"time": obs.time.values[59]}] = np.nan
    result = ppp_solve(obs, sp3, clk)
    assert result["n_epochs"] == 119
    row = result["trace"][59]
    assert len(row["ambiguity_resets"]) == row["n_used"]
    assert not row["clock_reset"]
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)


def test_gross_screen_can_be_disabled_for_comparison():
    obs, sp3, clk, truth = _session(30)
    _shift(obs, 2000.0, _CODE)
    checked = ppp_solve(obs, sp3, clk)
    unchecked = ppp_solve(obs, sp3, clk, max_code_residual_m=None)
    assert checked["trace"][60]["clock_reset"]
    assert not unchecked["trace"][60]["clock_reset"]
    assert np.linalg.norm(checked["position"] - truth) < 1e-4
    assert np.linalg.norm(unchecked["position"] - truth) > 0.01


def test_startup_with_conflicting_codes_waits_for_a_reference():
    obs, sp3, clk, truth = _session()
    _shift(obs, np.nan, _CODE, 0, np.setdiff1d(np.arange(12), [1, 4]))
    _shift(obs, 38_000_000.0, _CODE + _PHASE, 0, 1)
    result = ppp_solve(obs, sp3, clk)
    assert result["n_epochs"] == 119
    assert np.datetime64(result["trace"][0]["epoch"]) == obs.time.values[1]
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)


@pytest.mark.parametrize("dt", [1, 30])
@pytest.mark.parametrize("key", ["L1C", "L2W"])
def test_unflagged_cycle_jump_restarts_only_its_carrier(dt, key):
    obs, sp3, clk, truth = _session(dt)
    obs[key].values[60:, 1] += 1  # one cycle on one carrier, no LLI
    original = obs.copy(deep=True)
    result = ppp_solve(obs, sp3, clk)
    assert obs.identical(original)
    row = result["trace"][60]
    assert row["phase_outliers"] == row["ambiguity_resets"] == ["G02"]
    assert not row["code_outliers"] and not row["clock_reset"]
    assert sum(len(row["phase_outliers"]) for row in result["trace"]) == 1
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)
    unchecked = ppp_solve(obs, sp3, clk, max_phase_residual_m=None)
    assert not unchecked["trace"][60]["ambiguity_resets"]
    assert np.linalg.norm(unchecked["position"] - truth) > 0.5


@pytest.mark.parametrize("wet", [False, True])
def test_phase_restart_matches_explicit_slip_during_code_outage(wet):
    obs, sp3, clk, _ = _session()
    _shift(obs, np.nan, _CODE, 60)
    _shift(obs, 1.0, _PHASE, sv=1)
    masks = {"G02": np.arange(120) == 60}
    implicit = ppp_solve(obs, sp3, clk, estimate_zwd=wet)
    explicit = ppp_solve(obs, sp3, clk, estimate_zwd=wet, slip_masks=masks)
    assert implicit["trace"][60]["phase_outliers"] == ["G02"]
    assert explicit["trace"][60]["phase_outliers"] == []
    assert implicit["position"] == explicit["position"]
    assert implicit["clock_bias_s"] == explicit["clock_bias_s"]


def test_disagreement_between_two_phases_restarts_both():
    obs, sp3, clk, truth = _session()
    _shift(obs, np.nan, _PHASE, 60, np.setdiff1d(np.arange(12), [1, 4]))
    _shift(obs, 1.0, _PHASE, sv=1)
    result = ppp_solve(obs, sp3, clk)
    row = result["trace"][60]
    assert row["phase_outliers"] == ["G02", "G05"]
    assert row["n_used"] == result["trace"][59]["n_used"]
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)


def test_common_clock_drift_does_not_trigger_phase_residuals():
    obs, sp3, clk, _ = _session()
    _shift(obs, np.arange(120)[:, None] * 30.0, _CODE + _PHASE, slice(None))
    result = ppp_solve(obs, sp3, clk)
    assert not any(row["phase_outliers"] for row in result["trace"])


def test_temporary_phase_corruption_restarts_at_both_boundaries():
    obs, sp3, clk, truth = _session()
    _shift(obs, 0.4, _PHASE, 60, 1)
    result = ppp_solve(obs, sp3, clk)
    assert [k for k, row in enumerate(result["trace"]) if row["phase_outliers"]] == [60, 61]
    np.testing.assert_allclose(result["position"], truth, atol=1e-4, rtol=0)
    for opts in ({"max_code_residual_m": None}, {"max_phase_residual_m": 0.6}):
        unchecked = ppp_solve(obs, sp3, clk, **opts)
        assert not any(row["phase_outliers"] for row in unchecked["trace"])


@pytest.mark.parametrize("limit", [-1.0, 0.0, np.nan, np.inf])
def test_reject_invalid_phase_threshold(limit):
    obs, sp3, clk, _ = _session()
    with pytest.raises(ValueError, match="max_phase_residual_m"):
        ppp_solve(obs, sp3, clk, max_phase_residual_m=limit)
