"""Network double differences for one rover and several surveyed bases.

Each baseline has its own unknown receiver-clock difference. Each free
double-difference ambiguity absorbs one phase row. Eliminate both sets of
nuisance parameters analytically and fit three rover coordinates. Repeated
measurements of a satellite at the rover induce covariance across baselines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ._rtk import Epoch, Fit, _geometry, _Group, fit, groups, positive, prepare_epoch, solution
from .lambda_ar import lambda_resolve


@dataclass(slots=True)
class _Shared:
    """Whiten common rover errors and remove the clock column of each baseline."""

    channel: np.ndarray
    factor: np.ndarray
    clocks: np.ndarray

    def whiten(self, matrix: np.ndarray) -> np.ndarray:
        # A satellite tracked on k baselines has single-difference
        # covariance sigma^2 (I + 11^T). Its constant direction scales
        # by 1/sqrt(k+1) while all orthogonal directions stay unchanged.
        sums = np.column_stack([np.bincount(self.channel, weights=column) for column in matrix.T])
        return matrix - (self.factor * sums)[self.channel]


@dataclass(slots=True)
class _JointGroup(_Group):
    shared: _Shared

    def rows(self, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        design, rho_r = _geometry(self.sv, position)
        residual = self.observed - (rho_r - self.rho_b)
        matrix = self.shared.whiten(np.column_stack((design, residual)))
        clocks = self.shared.clocks
        matrix -= clocks @ (clocks.T @ matrix)
        matrix *= self.scale
        return matrix[:, :3], matrix[:, 3]


_Sharing = _Shared | Literal["aligned"] | None


def _sharing(baselines: list[dict[str, Any]], epochs: list[Epoch]) -> _Sharing:
    """Identify common rover observations by label or identical satellite XYZ."""
    supplied = ["sv_ids" in block for block in baselines]
    if any(supplied) and not all(supplied):
        raise ValueError("supply sv_ids on every baseline or omit them all")
    if not any(supplied):
        if len(epochs) == 1:
            return None
        if all(np.array_equal(e.sv, epochs[0].sv) for e in epochs[1:]):
            return "aligned"
    lookup: dict[Any, int] = {}
    channel: list[int] = []
    for baseline, epoch in zip(baselines, epochs, strict=True):
        if "sv_ids" in baseline:
            labels = list(baseline["sv_ids"])
            if len(labels) != len(baseline["sv_positions"]) or len(labels) != len(set(labels)):
                raise ValueError("sv_ids must contain one unique identifier per satellite")
            keys = [labels[i] for i in epoch.source]
        else:
            keys = list(map(tuple, epoch.sv))
        channel.extend(lookup.setdefault(key, len(lookup)) for key in keys)
    if len(lookup) == len(channel) or len(epochs) == 1:
        return None

    indices = np.asarray(channel)
    counts = np.bincount(indices)
    factor = ((1 - 1 / np.sqrt(counts + 1)) / counts)[:, None]
    clocks = np.zeros((len(indices), len(epochs)))
    block_ids = np.repeat(np.arange(len(epochs)), [len(e.sv) for e in epochs])
    clocks[np.arange(len(indices)), block_ids] = 1
    shared = _Shared(indices, factor, clocks)
    shared.clocks = np.linalg.qr(shared.whiten(clocks), mode="reduced")[0]
    return shared


def _fit_network(
    epochs: list[Epoch],
    shared: _Sharing,
    initial_rover,
    sigma_pr: float,
    sigma_phase: float,
    max_iter: int,
    tol: float,
    fixed: list[np.ndarray] | None = None,
) -> Fit:
    blocks = []
    for i, epoch in enumerate(epochs):
        integers = None
        if fixed is not None:
            integers = np.zeros(len(epoch.sv), dtype=np.int64)
            integers[epoch.others] = fixed[i]
        blocks.extend(groups(epoch, sigma_pr, sigma_phase, integers))
    if shared == "aligned":
        # Identical rover geometry on all baselines. Averaging after
        # correcting for base ranges leaves one rover error plus the
        # mean base error, with variance sigma^2 (1 + 1 / n_bases).
        first = blocks[0]
        target = first.observed.copy()
        for block in blocks[1:]:
            target += block.observed + (block.rho_b - first.rho_b)
        target /= len(blocks)
        scale = first.scale * math.sqrt(2.0 / (1 + 1 / len(blocks)))
        blocks = [_Group(first.sv, first.rho_b, target, scale)]
    elif shared is not None:
        # Each block has the same one-way sigma. The shared transformation
        # already includes the factor of sqrt(2) from differencing.
        blocks = [
            _JointGroup(
                np.vstack([block.sv for block in blocks]),
                np.concatenate([block.rho_b for block in blocks]),
                np.concatenate([block.observed for block in blocks]),
                blocks[0].scale * math.sqrt(2.0),
                shared,
            )
        ]
    return fit(blocks, initial_rover, max_iter, tol)


def _float(
    baselines: list[dict[str, Any]],
    wavelength: float,
    initial_rover,
    sigma_pr_m: float,
    sigma_phase_cycles: float,
    max_iter: int,
    tol: float,
    shared_rover: bool,
) -> tuple[list[Epoch], _Sharing, Fit, list[dict]]:
    if not baselines:
        raise ValueError("network DD needs >= 1 baseline")
    epochs = [
        prepare_epoch(
            block["rover_pr"],
            block["base_pr"],
            block["rover_phase"],
            block["base_phase"],
            block["sv_positions"],
            block["base_position"],
            wavelength,
            block.get("reference_sv_index"),
        )
        for block in baselines
    ]
    shared = _sharing(baselines, epochs) if shared_rover else None
    sigma_phase = positive(sigma_phase_cycles, "sigma_phase_cycles") * wavelength
    result = _fit_network(epochs, shared, initial_rover, sigma_pr_m, sigma_phase, max_iter, tol)
    solutions = [solution(epoch, result, sigma_phase) for epoch in epochs]
    return epochs, shared, result, solutions


def network_dd_solve(
    baselines: list[dict[str, Any]],
    *,
    wavelength: float,
    initial_rover: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 12,
    tol: float = 1e-3,
    sigma_pr_m: float = 1.0,
    sigma_phase_cycles: float = 0.005,
    shared_rover: bool = True,
) -> dict[str, Any]:
    """Fit one rover position and a set of float ambiguities per base.

    Each baseline dictionary supplies `base_position`, `sv_positions`,
    `rover_pr`, `base_pr`, `rover_phase` and `base_phase`. Use ECEF
    coordinates and pseudoranges in metres, phase in cycles and a common
    `wavelength` in metres. Rows are in the same satellite order within
    each baseline. At least five rows per baseline must be finite.
    An optional `reference_sv_index` identifies an input row.

    By default the same satellite at multiple bases shares its rover
    observation. Supply `sv_ids` on every baseline to identify these
    repeated observations, especially if the coordinates differ. Without
    labels, exactly matching satellite coordinates identify shared rows.
    Use `shared_rover=False` for independently measured baseline errors.

    `sigma_pr_m` and `sigma_phase_cycles` describe one-way independent
    receiver noise. `initial_rover`, `max_iter` and `tol` specify a rover
    starting position, iteration limit and update tolerance in metres.
    Failure to converge or rank-deficient geometry raises `RuntimeError`.

    Returns the ECEF rover position and covariance, iteration count, stacked
    post-fit code residuals in metres, and per-baseline lists of ambiguities,
    marginal covariances in cycles squared, reference and other row indices.
    """
    _, _, fitted, solutions = _float(
        baselines,
        wavelength,
        initial_rover,
        sigma_pr_m,
        sigma_phase_cycles,
        max_iter,
        tol,
        shared_rover,
    )
    return {
        "rover_position": tuple(fitted.position.tolist()),
        "position_covariance": fitted.covariance,
        "n_iter": fitted.n_iter,
        "residuals": np.concatenate([s["residuals"] for s in solutions]),
        "ambiguities": [s["ambiguities"] for s in solutions],
        "ambiguity_covariances": [s["ambiguity_covariance"] for s in solutions],
        "reference_sv": [s["reference_sv_index"] for s in solutions],
        "other_sv_indices": [s["other_sv_indices"] for s in solutions],
    }


def network_dd_solve_ar(
    baselines: list[dict[str, Any]],
    *,
    wavelength: float,
    sigma_pr_m: float = 1.0,
    sigma_phase_cycles: float = 0.005,
    ratio_threshold: float = 3.0,
    min_likelihood_ratio: float = 1.0,
    initial_rover: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 12,
    tol: float = 1e-3,
    shared_rover: bool = True,
    max_nodes: int = 100_000,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """Resolve network ambiguities per baseline, then jointly refit the rover.

    Inputs follow :func:`network_dd_solve`. The phase standard deviation is
    in cycles. Each LAMBDA search uses a baseline's marginal ambiguity
    covariance, `ratio_threshold`, `min_likelihood_ratio` and its own
    `max_nodes` and `max_seconds` budget. Baseline tests can be correlated.
    Their acceptance does not
    guarantee a correct network fix.

    `float_rover_position` is always returned on convergence. A joint
    `fixed_rover_position` and its conditional covariance are returned
    only if `all_fixed` is true. `integer_ambiguities` contains candidate
    integers even for rejected baselines. Check `accepted` and `aborted`.
    `n_iter` and `n_iter_fixed` count float and fixed iterations separately.
    """
    epochs, shared, floating, solutions = _float(
        baselines,
        wavelength,
        initial_rover,
        sigma_pr_m,
        sigma_phase_cycles,
        max_iter,
        tol,
        shared_rover,
    )
    searches = [
        lambda_resolve(
            item["ambiguities"],
            item["ambiguity_covariance"],
            ratio_threshold=ratio_threshold,
            min_likelihood_ratio=min_likelihood_ratio,
            max_nodes=max_nodes,
            max_seconds=max_seconds,
        )
        for item in solutions
    ]
    integers = [item["a_int"] for item in searches]
    fixed = None
    if all(item["accepted"] for item in searches):
        fixed = _fit_network(
            epochs,
            shared,
            floating.position,
            sigma_pr_m,
            sigma_phase_cycles * wavelength,
            max_iter,
            tol,
            integers,
        )
    return {
        "float_rover_position": tuple(floating.position.tolist()),
        "fixed_rover_position": None if fixed is None else tuple(fixed.position.tolist()),
        "float_position_covariance": floating.covariance,
        "fixed_position_covariance": None if fixed is None else fixed.covariance,
        "float_ambiguities": [s["ambiguities"] for s in solutions],
        "ambiguity_covariances": [s["ambiguity_covariance"] for s in solutions],
        "integer_ambiguities": integers,
        "ratios": [item["ratio"] for item in searches],
        "log_likelihood_ratios": [item["log_likelihood_ratio"] for item in searches],
        "accepted": [item["accepted"] for item in searches],
        "aborted": [item["aborted"] for item in searches],
        "all_fixed": fixed is not None,
        "reference_sv": [s["reference_sv_index"] for s in solutions],
        "other_sv_indices": [s["other_sv_indices"] for s in solutions],
        "n_iter": floating.n_iter,
        "n_iter_fixed": 0 if fixed is None else fixed.n_iter,
    }


__all__ = ["network_dd_solve", "network_dd_solve_ar"]
