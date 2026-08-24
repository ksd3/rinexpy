"""Independent network covariance checks with a shared noisy rover."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.multifreq import LAMBDA_L1 as L1
from rinexpy.network_dd import network_dd_solve, network_dd_solve_ar
from rinexpy.rtk import rtk_fix


def _network(subsets):
    rng = np.random.default_rng(321)
    rover = np.array([6_378_100.0, 12.0, -8.5])
    sv = rng.normal(size=(11, 3)) * 2e7
    code_error = rng.normal(0, 0.3, len(sv))
    phase_error = rng.normal(0, 0.005, len(sv))
    blocks = []
    for index, subset in enumerate(subsets):
        base = rover + rng.normal(0, 80, 3)
        coords = sv[subset].copy()
        rr = np.linalg.norm(coords - rover, axis=1)
        rb = np.linalg.norm(coords - base, axis=1)
        blocks.append(
            {
                "base_position": base,
                "sv_positions": coords,
                "sv_ids": subset,
                "rover_pr": rr + code_error[subset] + 1.8e5,
                "base_pr": rb + rng.normal(0, 0.3, len(subset)) - index * 1e4,
                "rover_phase": rr / L1 + phase_error[subset] + 1.8e5 / L1,
                "base_phase": rb / L1 + rng.normal(0, 0.005, len(subset)) - index * 1e4 / L1,
                "reference_sv_index": index,
            }
        )
    return blocks


def _dense_reference(blocks, fitted):
    """Build all DD noise covariances before solving the code equations."""
    size = sum(len(b["sv_positions"]) for b in blocks)
    design = np.empty((size, 3))
    residual = np.empty(size)
    dd = np.zeros((size - len(blocks), size))
    channels = np.zeros((size, 11))
    start = 0
    for i, block in enumerate(blocks):
        sv = block["sv_positions"]
        rr = np.linalg.norm(fitted - sv, axis=1)
        rb = np.linalg.norm(block["base_position"] - sv, axis=1)
        rows = np.arange(start, start + len(sv))
        residual[rows] = block["rover_pr"] - block["base_pr"] - (rr - rb)
        design[rows] = (fitted - sv) / rr[:, None]
        channels[rows, block["sv_ids"]] = 1
        ref = block["reference_sv_index"]
        targets = rows[:-1] - i
        dd[targets, np.delete(rows, ref)] = 1
        dd[targets, rows[ref]] = -1
        start += len(sv)
    R = 0.3**2 * (np.eye(size) + channels @ channels.T)
    precision = np.linalg.inv(dd @ R @ dd.T)
    A = dd @ design
    covariance = np.linalg.inv(A.T @ precision @ A)
    return covariance, covariance @ A.T @ precision @ (dd @ residual), dd @ residual


def test_mixed_satellite_sets_match_dense_gls():
    blocks = _network([[1, 3, 2, 5, 0, 7], [4, 0, 1, 2, 6, 8, 9], [10, 1, 8, 7, 5, 0]])
    # Same physical satellites, independently processed orbit coordinates.
    blocks[1]["sv_positions"] += 0.02
    result = network_dd_solve(blocks, wavelength=L1, sigma_pr_m=0.3)
    rover = np.array(result["rover_position"])
    covariance, update, residuals = _dense_reference(blocks, rover)
    np.testing.assert_allclose(result["position_covariance"], covariance, rtol=1e-8)
    np.testing.assert_allclose(update, 0, atol=1e-8)
    np.testing.assert_allclose(result["residuals"], residuals, atol=1e-8)
    for index, block in enumerate(blocks):
        sv = block["sv_positions"]
        rb = np.linalg.norm(block["base_position"] - sv, axis=1)
        rr = np.linalg.norm(rover - sv, axis=1)
        offsets = block["rover_phase"] - block["base_phase"] - (rr - rb) / L1
        expected = np.delete(offsets - offsets[index], index)
        np.testing.assert_allclose(result["ambiguities"][index], expected, atol=1e-7)


def test_repeated_rover_measurements_set_a_covariance_floor():
    blocks = _network([list(range(11))] * 4)
    single = network_dd_solve(blocks[:1], wavelength=L1)
    shared = network_dd_solve(blocks, wavelength=L1)
    independent = network_dd_solve(blocks, wavelength=L1, shared_rover=False)
    for block in blocks:
        del block["sv_ids"]
    aligned = network_dd_solve(blocks, wavelength=L1)
    # A single SD noise variance is 2 sigma^2. Averaging four independent
    # bases leaves the entire rover variance and one fourth of a base's.
    Q = single["position_covariance"]
    np.testing.assert_allclose(shared["position_covariance"], Q * 0.625, rtol=1e-6)
    np.testing.assert_allclose(independent["position_covariance"], Q / 4, rtol=1e-6)
    for field in ("position_covariance", "rover_position", "residuals"):
        np.testing.assert_allclose(shared[field], aligned[field], rtol=0, atol=5e-8)


def test_likelihood_gate_shared_by_single_and_network_solvers():
    block = _network([list(range(11))])[0]
    # Equal single differences give a high ratio even with weak weights.
    block["rover_pr"] = block["base_pr"]
    block["rover_phase"] = block["base_phase"]
    options = {"wavelength": L1, "min_likelihood_ratio": 10_000}
    network = network_dd_solve_ar(
        [block], initial_rover=block["base_position"], sigma_phase_cycles=1, **options
    )
    single = rtk_fix(
        block["rover_pr"],
        block["base_pr"],
        block["rover_phase"],
        block["base_phase"],
        block["sv_positions"],
        block["base_position"],
        sigma_phase=L1,
        reference_sv_index=0,
        **options,
    )
    assert not network["all_fixed"] and not single["fixed_accepted"]
    assert network["ratios"][0] > 3 and single["lambda"]["ratio"] > 3
    assert network["log_likelihood_ratios"][0] == pytest.approx(
        single["lambda"]["log_likelihood_ratio"]
    )


@pytest.mark.parametrize("solve", [network_dd_solve, network_dd_solve_ar])
def test_bad_alignment_and_rank_rejected(solve):
    blocks = _network([list(range(11))] * 2)
    del blocks[1]["sv_ids"]
    with pytest.raises(ValueError, match="sv_ids"):
        solve(blocks, wavelength=L1)
    blocks[1]["sv_ids"] = list(range(11))
    for block in blocks:
        block["sv_positions"][:] = block["sv_positions"][0]
    with pytest.raises(RuntimeError, match="rank deficient"):
        solve(blocks, wavelength=L1)
