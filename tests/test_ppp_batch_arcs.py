"""Tracking interruptions in static carrier-phase least squares."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.positioning import ppp_solve_static_batch

_C = 299_792_458.0
_RX = np.array([4_846_664.918, -370_195.2, 4_116_929.526])
_START = _RX + np.array([-8.0, 5.0, 11.0])


def _tracks():
    rng = np.random.default_rng(51)
    xyz = rng.normal(size=(16, 6, 3))
    xyz *= 26_560_000.0 / np.linalg.norm(xyz, axis=2, keepdims=True)
    sat = rng.normal(0.0, 1e-4, xyz.shape[:2])
    clk = np.linspace(4e-6, 6e-6, len(sat))
    code = np.linalg.norm(xyz - _RX, axis=2) + _C * (clk[:, None] - sat)
    phase = code + np.arange(code.shape[1]) * 20.0
    return code, phase, xyz, sat, clk


def test_overlapping_arcs_and_slips_during_gaps():
    pr, ph, sv, sat, clk = _tracks()
    slips = np.zeros(pr.shape, dtype=bool)
    slips[[0, 3, 10], 1] = True
    slips[[6, 7], 2] = True
    slips[8, 3:5] = True
    ph += np.cumsum(slips, axis=0) * 75.0
    ph[:, 0] = np.nan
    ph[4:9, 2] = np.nan
    sat[12, 5] = np.nan
    ph[13:, 5] += 250.0
    pr[4, 1] = np.nan
    sol = ppp_solve_static_batch(
        pr, ph, sv, sat, initial_position=_START, slip_mask=slips, split_on_gaps=True
    )
    np.testing.assert_allclose(sol["position"], _RX, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sol["clock_per_epoch"], clk, rtol=0, atol=1e-14)
    np.testing.assert_allclose(sol["code_residuals"], 0.0, atol=1e-6)
    np.testing.assert_allclose(sol["phase_residuals"], 0.0, atol=1e-6)
    np.testing.assert_array_equal(sol["arc_sv_index"], [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    np.testing.assert_array_equal(sol["arc_start_index"], [0, 3, 10, 0, 9, 0, 8, 0, 8, 0, 13])
    np.testing.assert_array_equal(sol["arc_stop_index"], [3, 10, 16, 4, 16, 8, 16, 8, 16, 12, 16])
    expected = [95, 170, 245, 40, 190, 60, 135, 80, 155, 100, 350]
    np.testing.assert_allclose(sol["arc_ambiguities_m"], expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(sol["ambiguities_m"], [np.nan, 245, 190, 135, 155, 350])
    ids = sol["arc_id"]
    assert np.all(ids[:, 0] == -1)
    np.testing.assert_array_equal(ids[:, 2], [3] * 4 + [-1] * 5 + [4] * 7)


def test_sparse_arc_elimination_matches_dense_independent_satellite_slots():
    pr, ph, sv, sat, _ = _tracks()
    rng = np.random.default_rng(471)
    slips = rng.random(ph.shape) < 0.3
    ph += np.cumsum(slips * rng.normal(0, 25, ph.shape), axis=0)
    ph += rng.normal(0.0, 0.005, ph.shape)
    pr += rng.normal(0.0, 1.0, pr.shape)
    pr[::3, 2] = np.nan
    ph[::2, 4] = np.nan
    result = ppp_solve_static_batch(pr, ph, sv, sat, initial_position=_START, slip_mask=slips)

    # An independent code-only column per SV and a separate phase-only
    # column per arc yield an equivalent, deliberately larger system.
    t, n = pr.shape
    columns = np.r_[np.arange(n), result["arc_sv_index"]]
    code = np.full((t, len(columns)), np.nan)
    phase = np.full_like(code, np.nan)
    code[:, :n] = pr
    k, j = np.nonzero(np.isfinite(ph))
    phase[k, n + result["arc_id"][k, j]] = ph[k, j]
    ref = ppp_solve_static_batch(
        code, phase, sv[:, columns], sat[:, columns], initial_position=_START
    )
    np.testing.assert_allclose(result["position"], ref["position"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(result["clock_per_epoch"], ref["clock_per_epoch"], atol=1e-14)
    np.testing.assert_allclose(result["arc_ambiguities_m"], ref["ambiguities_m"][n:], atol=1e-6)
    np.testing.assert_allclose(result["phase_residuals"], ref["phase_residuals"], atol=1e-6)


def test_one_phase_sample_per_arc_leaves_only_code_information():
    pr, ph, sv, sat, _ = _tracks()
    pr += np.random.default_rng(75).normal(0, 1, pr.shape)
    ph[::2] = np.nan
    segmented = ppp_solve_static_batch(pr, ph, sv, sat, initial_position=_START, split_on_gaps=True)
    assert len(segmented["arc_sv_index"]) == (ph.size // 2)
    code = ppp_solve_static_batch(
        pr, ph * np.nan, sv, sat, initial_position=_START, split_on_gaps=True
    )
    assert code["arc_ambiguities_m"].size == 0
    assert np.all(code["arc_id"] == -1)
    np.testing.assert_allclose(segmented["position"], code["position"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(segmented["phase_residuals"], 0.0, atol=1e-6)


def test_floating_phase_island_has_no_independent_clock_reference():
    pr, ph, sv, sat, _ = _tracks()
    pr[7:] = np.nan
    flags = np.zeros_like(ph, dtype=bool)
    flags[7] = True
    with pytest.raises(RuntimeError, match="rank deficient"):
        ppp_solve_static_batch(pr, ph, sv, sat, initial_position=_START, slip_mask=flags)


def test_one_sample_arcs_cannot_rescue_singular_geometry():
    _, _, xyz, sat, _ = _tracks()
    # Six columns but only three distinct directions, unchanged over time.
    for j in range(3):
        xyz[:, j::3] = xyz[0, j]
    pr = np.linalg.norm(xyz - _RX, axis=2) - _C * sat
    with pytest.raises(RuntimeError, match="rank deficient"):
        ppp_solve_static_batch(
            pr, pr + 15.0, xyz, sat, initial_position=_RX, slip_mask=np.ones_like(pr, dtype=bool)
        )


def test_mask_alignment_and_validation():
    pr, ph, sv, sat, _ = _tracks()
    labels = xr.DataArray(
        pr,
        dims=("time", "sv"),
        coords={
            "time": np.arange(pr.shape[0]),
            "sv": np.arange(pr.shape[1]),
            "time_residual_ps": ("time", np.arange(pr.shape[0])),
        },
    )
    mask = xr.zeros_like(labels, dtype=bool)
    result = ppp_solve_static_batch(labels, ph, sv, sat, initial_position=_START, slip_mask=mask)
    np.testing.assert_allclose(result["arc_ambiguities_m"], result["ambiguities_m"])
    for invalid in (
        mask.T,
        mask.isel(sv=slice(None, None, -1)),
        mask.isel(time=slice(None, None, -1)),
        mask.drop_vars("time_residual_ps"),
        mask.values[:, 0],
        mask.values.astype(int),
    ):
        with pytest.raises(ValueError, match="slip_mask"):
            ppp_solve_static_batch(labels, ph, sv, sat, initial_position=_START, slip_mask=invalid)
    with pytest.raises(ValueError, match="split_on_gaps"):
        ppp_solve_static_batch(pr, ph, sv, sat, initial_position=_START, split_on_gaps="yes")
