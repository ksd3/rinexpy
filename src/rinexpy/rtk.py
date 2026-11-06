"""Single-frequency short-baseline RTK with float or fixed ambiguities.

Code and carrier observations must use the same satellite order at the
two receivers. Double differences remove receiver and satellite clock
offsets. Differential atmospheric delays and hardware biases must be
negligible or already corrected.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from operator import index

import numpy as np

from ._rtk import _xyz, fit, groups, positive, prepare_epoch, solution
from .lambda_ar import lambda_resolve


def double_difference_solve(
    rover_pr: np.ndarray,
    base_pr: np.ndarray,
    rover_phase: np.ndarray,
    base_phase: np.ndarray,
    sv_positions_ecef: np.ndarray,
    base_position_ecef: tuple[float, float, float],
    *,
    wavelength: float,
    initial_baseline: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 8,
    tol: float = 1e-3,
    sigma_pr: float = 1.0,
    sigma_phase: float = 0.005,
    reference_sv_index: int | None = None,
) -> dict:
    """Fit a rover position and float carrier ambiguities for a single epoch.

    Supply paired pseudoranges in metres and phase in cycles as `(n_sv,)`
    arrays. Satellite positions at transmission are `(n_sv, 3)` ECEF metres.
    The base and starting rover-minus-base baseline are ECEF metre vectors.
    At least five rows with finite paired observations and positions are
    required. The default reference is the closest satellite to the base.
    `reference_sv_index` can select a specific input row.

    Each unconstrained phase ambiguity absorbs one phase observation.
    Code determines the float position, then phase minus fitted geometry
    gives the double-difference ambiguities. The fit accounts for the
    correlated noise from the common reference. `sigma_pr` and `sigma_phase`
    are per-receiver standard deviations in metres for the covariance.
    `max_iter` bounds iterations and `tol` is the position tolerance in metres.

    Returns ECEF `baseline` and `rover_position`, `position_covariance`
    in square metres, `ambiguities` in cycles, `ambiguity_covariance`
    in cycles squared, `n_iter`, `dd_pseudorange` and post-fit code
    `residuals` in metres. Rows follow `other_sv_indices` relative to
    `reference_sv_index`. Both refer to original input rows. Rank-deficient
    geometry or failure to converge raises `RuntimeError`.
    """
    epoch = prepare_epoch(
        rover_pr,
        base_pr,
        rover_phase,
        base_phase,
        sv_positions_ecef,
        base_position_ecef,
        wavelength,
        reference_sv_index,
    )
    start = epoch.base + _xyz(initial_baseline, "initial_baseline")
    fitted = fit(groups(epoch, sigma_pr, sigma_phase), start, max_iter, tol)
    return solution(epoch, fitted, sigma_phase)


def rtk_fix(
    rover_pr: np.ndarray,
    base_pr: np.ndarray,
    rover_phase: np.ndarray,
    base_phase: np.ndarray,
    sv_positions_ecef: np.ndarray,
    base_position_ecef: tuple[float, float, float],
    *,
    wavelength: float,
    sigma_pr: float = 1.0,
    sigma_phase: float = 0.005,
    ratio_threshold: float = 3.0,
    min_likelihood_ratio: float = 1.0,
    initial_baseline: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 8,
    tol: float = 1e-3,
    reference_sv_index: int | None = None,
    max_nodes: int = 100_000,
    max_seconds: float | None = None,
) -> dict:
    """Resolve short-baseline double-difference ambiguities with LAMBDA.

    Inputs and noise units follow :func:`double_difference_solve`.
    `ratio_threshold` is the minimum second-best to best squared residual
    ratio. `min_likelihood_ratio` is the optional Gaussian likelihood gate
    from :func:`rinexpy.lambda_resolve`. Passing both triggers a position fit
    using code and integer-corrected carrier phase. `max_nodes` and
    `max_seconds` bound the integer search. An incomplete search leaves
    the solution float.

    Returns `float` and `fixed` solutions, `lambda` search diagnostics,
    `fixed_accepted` and the original `reference_sv_index`. `fixed` is
    None on rejection. Its covariance assumes the integers are correct.
    The ratio test alone cannot protect against unmodelled biases.
    """
    epoch = prepare_epoch(
        rover_pr,
        base_pr,
        rover_phase,
        base_phase,
        sv_positions_ecef,
        base_position_ecef,
        wavelength,
        reference_sv_index,
    )
    start = epoch.base + _xyz(initial_baseline, "initial_baseline")
    fitted = fit(groups(epoch, sigma_pr, sigma_phase), start, max_iter, tol)
    floating = solution(epoch, fitted, sigma_phase)
    ambiguity = lambda_resolve(
        floating["ambiguities"],
        floating["ambiguity_covariance"],
        ratio_threshold=ratio_threshold,
        min_likelihood_ratio=min_likelihood_ratio,
        max_nodes=max_nodes,
        max_seconds=max_seconds,
    )
    fixed = None
    if ambiguity["accepted"]:
        integers = np.zeros(len(epoch.code), dtype=np.int64)
        integers[epoch.others] = ambiguity["a_int"]
        equations = groups(epoch, sigma_pr, sigma_phase, integers)
        constrained = fit(equations, fitted.position, max_iter, tol)
        fixed = solution(epoch, constrained, sigma_phase, integers)
    return {
        "float": floating,
        "fixed": fixed,
        "lambda": ambiguity,
        "fixed_accepted": fixed is not None,
        "reference_sv_index": floating["reference_sv_index"],
    }


@dataclass(slots=True)
class _Arc:
    """Float single differences with an arbitrary shared phase offset."""

    rows: dict
    mean: np.ndarray
    covariance: np.ndarray

    def differences(self, ids: list) -> tuple[np.ndarray, np.ndarray]:
        """Change reference by differencing all retained rows against the first."""
        indices = [self.rows[sv] for sv in ids]
        values = self.mean[indices]
        cov = self.covariance[np.ix_(indices, indices)]
        return values[1:] - values[0], cov[1:, 1:] - cov[1:, 0, None] - cov[0, 1:] + cov[0, 0]

    @classmethod
    def from_differences(cls, ids: list, mean: np.ndarray, covariance: np.ndarray) -> _Arc:
        # Give the reference an exact zero merely to set the datum. It can
        # be dropped on the next epoch without losing the remaining pairs.
        full = np.zeros((len(ids), len(ids)))
        full[1:, 1:] = covariance
        return cls({sv: i for i, sv in enumerate(ids)}, np.r_[0.0, mean], full)


def _merge(
    mean: np.ndarray,
    covariance: np.ndarray,
    prior: np.ndarray,
    prior_covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse the prior on the shared leading ambiguities with this epoch."""
    k = len(prior)
    gain = np.linalg.solve(covariance[:k, :k] + prior_covariance, covariance[:k]).T
    updated = mean + gain @ (prior - mean[:k])
    updated_cov = covariance - gain @ covariance[:k]
    return updated, (updated_cov + updated_cov.T) * 0.5


def _condition(
    mean: np.ndarray,
    covariance: np.ndarray,
    fixed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Condition the remaining float ambiguities on retained integers."""
    held = np.isfinite(fixed)
    if not held.any():
        return mean, covariance
    gain = np.linalg.solve(covariance[np.ix_(held, held)], covariance[held]).T
    conditional = mean + gain @ (fixed[held] - mean[held])
    conditional_cov = covariance - gain @ covariance[held]
    conditional[held] = fixed[held]
    conditional_cov[held] = 0.0
    conditional_cov[:, held] = 0.0
    return conditional, (conditional_cov + conditional_cov.T) * 0.5


class SequentialRTK:
    """Track double-difference ambiguities across a moving rover trajectory.

    The receiver position may change freely at each epoch. The filter
    combines independent float ambiguity estimates for continuously
    tracked satellite pairs. Accepted integers constrain later positions
    until lock loss, a detected slip or a failed consistency check. Use
    :meth:`reset` after an observation gap.

    With `partial_history=True`, partially fixed positions also use the
    accumulated float information on the remaining satellites. This
    conditions the joint position and ambiguity estimate at the current
    code linearization. The default refits a partial solution using just
    the current measurements and held integers. Use history only for
    continuous arcs with negligible time-varying differential delays.

    `base_position_ecef` is in metres, `wavelength` in metres per cycle
    and `sigma_pr`, `sigma_phase` are per-receiver standard deviations
    in metres. `min_lock_to_fix` counts consecutive valid epochs including
    this one. Its default of two leaves the first epoch float. A fresh fix
    needs the specified `ratio_threshold`. For weak geometry, set
    `min_likelihood_ratio` above 1 to require additional separation of
    the two best candidates under the supplied Gaussian noise model.
    For example, 1000 requires a squared cost difference of 2 ln(1000).
    A higher threshold can delay a fix and leave more epochs float.
    The calculation assumes independent, unbiased Gaussian errors with
    correctly calibrated standard deviations. Understated noise, multipath
    or correlated errors can make a wrong candidate look decisive. Neither
    test guarantees a correct fix. A trimmed subset also needs a likelihood
    ratio of at least 100 to limit false fixes when trying multiple subsets.

    The slip detector tests each satellite's innovation against the
    covariance of the new and accumulated ambiguities. It requires both
    `slip_threshold_cycles` and `slip_sigma` standard deviations, with at
    least five continuously tracked satellites. Pass receiver flags through
    `cycle_slips` when available. With weak geometry or multiple simultaneous
    slips, the statistical detector alone may not identify every affected SV.
    """

    def __init__(
        self,
        base_position_ecef: tuple[float, float, float],
        *,
        wavelength: float,
        ratio_threshold: float = 3.0,
        slip_threshold_cycles: float = 0.5,
        sigma_pr: float = 1.0,
        sigma_phase: float = 0.005,
        min_lock_to_fix: int = 2,
        slip_sigma: float = 5.0,
        partial: bool = True,
        partial_history: bool = False,
        min_likelihood_ratio: float = 1.0,
    ) -> None:
        self.base_position_ecef = tuple(_xyz(base_position_ecef, "base_position_ecef").tolist())
        self.wavelength = positive(wavelength, "wavelength")
        self.ratio_threshold = positive(ratio_threshold, "ratio_threshold")
        self.slip_threshold_cycles = positive(slip_threshold_cycles, "slip_threshold_cycles")
        self.slip_sigma = positive(slip_sigma, "slip_sigma")
        self.sigma_pr = positive(sigma_pr, "sigma_pr")
        self.sigma_phase = positive(sigma_phase, "sigma_phase")
        self.min_lock_to_fix = index(min_lock_to_fix)
        if self.min_lock_to_fix < 1:
            raise ValueError("min_lock_to_fix must be positive")
        if not math.isfinite(min_likelihood_ratio) or min_likelihood_ratio < 1:
            raise ValueError("min_likelihood_ratio must be finite and at least 1")
        self.min_likelihood_ratio = min_likelihood_ratio
        self.partial = partial
        self.partial_history = partial_history
        self.reset()

    def reset(self) -> None:
        """Discard the previous trajectory, locks and ambiguity estimates."""
        self._integer_amb: dict = {}
        self._lock: dict = {}
        self._prior: _Arc | None = None
        self._last_epoch_baseline: tuple[float, float, float] | None = None

    def _detect_slips(self, current: _Arc, common: list) -> set:
        """Identify a significant single-satellite jump, then retest the rest."""
        slipped: set = set()
        if self._prior is None:
            return slipped
        while len(common) >= 5:
            before, previous_cov = self._prior.differences(common)
            now, current_cov = current.differences(common)
            # For a unit jump at satellite j the DD signature is e_j,
            # or -ones for the reference. Generalized least squares gives
            # the jump and its variance from a single precision matrix.
            precision = np.linalg.inv(current_cov + previous_cov)
            weighted = precision @ (now - before)
            numerator = np.r_[-weighted.sum(), weighted]
            information = np.r_[precision.sum(), precision.diagonal()]
            jump = np.abs(numerator) / information
            score = np.abs(numerator) / np.sqrt(information)
            score[jump < self.slip_threshold_cycles] = 0
            suspect = int(score.argmax())
            if score[suspect] < self.slip_sigma:
                break
            slipped.add(common.pop(suspect))
        return slipped

    def _carry(self, ids: list, common: list, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Express retained ambiguities using the current reference."""
        fixed = np.full(len(ids) - 1, np.nan)
        if ids[0] not in self._integer_amb:
            return fixed
        anchor = self._integer_amb[ids[0]]
        for i, sv in enumerate(common[1:]):
            if sv in self._integer_amb:
                fixed[i] = self._integer_amb[sv] - anchor
        held = np.isfinite(fixed)
        if held.any():
            from .positioning import _chi2_threshold

            delta = fixed[held] - mean[held]
            cost = delta @ np.linalg.solve(cov[np.ix_(held, held)], delta)
            if cost > _chi2_threshold(1e-5, len(delta)):
                fixed[:] = np.nan
        return fixed

    def _resolve(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        fixed: np.ndarray,
        eligible: np.ndarray,
    ) -> tuple[float, float | None, bool]:
        """Attempt full or partial fixing conditional on the held set."""
        free = np.flatnonzero(eligible & ~np.isfinite(fixed))
        if not len(free):
            return 0.0, None, False
        conditional, cov = _condition(mean, covariance, fixed)
        priority = free[np.argsort(cov.diagonal()[free], kind="stable")]
        ratio = 0.0
        log_likelihood = None
        for count in range(len(free), 0, -1):
            if count < len(free) and (not self.partial or count < 2):
                break
            chosen = priority[:count]
            required = self.min_likelihood_ratio
            if count < len(free):
                required = max(required, 100)
            result = lambda_resolve(
                conditional[chosen],
                cov[np.ix_(chosen, chosen)],
                ratio_threshold=self.ratio_threshold,
                min_likelihood_ratio=required,
            )
            if count == len(free):
                ratio = result["ratio"]
                log_likelihood = result["log_likelihood_ratio"]
            if result["aborted"]:
                return ratio, log_likelihood, True
            if not result["accepted"]:
                continue
            fixed[chosen] = result["a_int"]
            return result["ratio"], result["log_likelihood_ratio"], False
        return ratio, log_likelihood, False

    def update(
        self,
        sv_ids,
        rover_pr: np.ndarray,
        base_pr: np.ndarray,
        rover_phase: np.ndarray,
        base_phase: np.ndarray,
        sv_positions_ecef: np.ndarray,
        *,
        initial_baseline: tuple[float, float, float] | None = None,
        cycle_slips: Iterable = (),
    ) -> dict:
        """Process one synchronized epoch, with satellite IDs in input order.

        `cycle_slips` lists IDs with known loss of lock at either receiver.
        Missing or non-finite rows lose their locks. The output `n_fixed`
        counts constrained double differences, including `carry_over_count`
        retained from earlier epochs. `fixed_accepted` means every valid
        difference is fixed and `partial_fixed` means a subset is held.
        `ratio` is zero when no fresh integer search ran. The natural
        `log_likelihood_ratio` is None without two confirmed candidates.
        Ambiguity arrays
        follow `other_svs` relative to `reference_sv`. Unheld entries in
        `integer_ambiguities` are NaN.
        """
        supplied = list(sv_ids)
        epoch = prepare_epoch(
            rover_pr,
            base_pr,
            rover_phase,
            base_phase,
            sv_positions_ecef,
            self.base_position_ecef,
            self.wavelength,
        )
        if len(supplied) != len(rover_pr) or len(set(supplied)) != len(supplied):
            raise ValueError("sv_ids must contain one unique identifier per input row")
        valid = [supplied[i] for i in epoch.source]
        rows = {sv: i for i, sv in enumerate(valid)}
        if initial_baseline is None:
            initial_baseline = self._last_epoch_baseline or (0.0, 0.0, 0.0)
        start = epoch.base + _xyz(initial_baseline, "initial_baseline")
        floating = fit(groups(epoch, self.sigma_pr, self.sigma_phase), start)
        design, range_sd = epoch.geometry(floating.position)
        covariance = design @ floating.covariance @ design.T
        covariance.flat[:: len(valid) + 1] += 2 * self.sigma_phase**2
        current = _Arc(
            rows, (epoch.phase - range_sd) / self.wavelength, covariance / self.wavelength**2
        )

        slipped = set(cycle_slips).intersection(rows)
        common = [sv for sv in valid if sv in self._lock and sv not in slipped]
        slipped |= self._detect_slips(current, common)
        uninterrupted = set(common)
        lock = {sv: self._lock[sv] + 1 if sv in uninterrupted else 1 for sv in valid}
        # Choose an already fixed reference where possible. A satellite
        # change or permutation must preserve unaffected pair differences.
        if common:
            reference = min(
                common,
                key=lambda sv: (sv not in self._integer_amb, -lock[sv], epoch.rho_b[rows[sv]]),
            )
            common.remove(reference)
            common.insert(0, reference)
        ids = common + [sv for sv in valid if sv not in uninterrupted]
        if not common:
            ids.insert(0, ids.pop(epoch.ref))
        measured, measured_cov = current.differences(ids)
        mean, cov = measured, measured_cov
        if self._prior is not None and len(common) > 1:
            old, old_cov = self._prior.differences(common)
            mean, cov = _merge(mean, cov, old, old_cov)

        fixed = self._carry(ids, common, mean, cov)
        carried = int(np.isfinite(fixed).sum())
        eligible = np.array([lock[sv] >= self.min_lock_to_fix for sv in ids[1:]])
        eligible &= lock[ids[0]] >= self.min_lock_to_fix
        ratio, log_likelihood, aborted = self._resolve(mean, cov, fixed, eligible)
        n_fixed = int(np.isfinite(fixed).sum())
        integer_amb = {}
        if n_fixed:
            integers = np.full(len(ids), np.nan)
            integers[rows[ids[0]]] = 0.0
            integer_amb[ids[0]] = 0
            for sv, value in zip(ids[1:], fixed, strict=True):
                if np.isfinite(value):
                    integers[rows[sv]] = value
                    integer_amb[sv] = int(value)
        if n_fixed and (not self.partial_history or n_fixed == len(valid) - 1 or len(common) <= 1):
            constrained = fit(
                groups(epoch, self.sigma_pr, self.sigma_phase, integers), floating.position
            )
            position, position_cov = constrained.position, constrained.covariance
        elif len(common) > 1:
            # Retain the accumulated information from other satellites
            # when only some ambiguities are fixed. The unconditioned
            # float state remains available if a held integer is released.
            posterior, posterior_cov = _condition(mean, cov, fixed) if n_fixed else (mean, cov)
            # The prior constrains this epoch only via ambiguities. The
            # position remains free to move between observations.
            jacobian = design[[rows[sv] for sv in ids[1:]]] - design[rows[ids[0]]]
            cross = -floating.covariance @ jacobian.T / self.wavelength
            gain = np.linalg.solve(measured_cov, cross.T).T
            position = floating.position + gain @ (posterior - measured)
            position_cov = floating.covariance + gain @ (posterior_cov - measured_cov) @ gain.T
            position_cov = 0.5 * (position_cov + position_cov.T)
        else:
            position, position_cov = floating.position, floating.covariance

        baseline = tuple((position - epoch.base).tolist())
        self._prior = _Arc.from_differences(ids, mean, cov)
        self._integer_amb = integer_amb
        self._lock = lock
        self._last_epoch_baseline = baseline
        return {
            "baseline": baseline,
            "rover_position": tuple(position.tolist()),
            "position_covariance": position_cov,
            "n_total": len(valid),
            "n_fixed": n_fixed,
            "fixed_accepted": n_fixed == len(valid) - 1,
            "partial_fixed": 0 < n_fixed < len(valid) - 1,
            "ratio": ratio,
            "log_likelihood_ratio": log_likelihood,
            "aborted": aborted,
            "carry_over_count": carried,
            "slipped_svs": slipped,
            "reference_sv": ids[0],
            "other_svs": ids[1:],
            "ambiguities": mean,
            "ambiguity_covariance": cov,
            "integer_ambiguities": fixed,
        }


__all__ = ["SequentialRTK", "double_difference_solve", "rtk_fix"]
