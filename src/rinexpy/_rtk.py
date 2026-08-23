"""Double differences with shared-reference noise and a three-column fit.

For independent equal-variance receiver errors, a single difference has
variance 2 sigma^2. Double differences introduce the shared reference
covariance 2 sigma^2 (I + 11^T). Centering the single differences removes
the clock and gives the same weighted fit without a dense inverse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import index

import numpy as np


def positive(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _xyz(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite ECEF 3-vector")
    return result


def _geometry(sv: np.ndarray, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the range Jacobian and distances at the current rover."""
    delta = position - sv
    ranges = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    if ranges.min() <= 0:
        raise ValueError("satellite and receiver positions must differ")
    delta /= ranges[:, None]
    return delta, ranges


@dataclass(slots=True)
class Epoch:
    """Common finite satellite rows in input order and single differences in metres."""

    sv: np.ndarray
    base: np.ndarray
    rho_b: np.ndarray
    code: np.ndarray
    phase: np.ndarray
    wavelength: float
    source: np.ndarray
    ref: int
    others: np.ndarray

    def dd(self, values: np.ndarray) -> np.ndarray:
        return values[self.others] - values[self.ref]

    def geometry(self, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        jacobian, rho_r = _geometry(self.sv, position)
        return jacobian, rho_r - self.rho_b


def prepare_epoch(
    rover_pr,
    base_pr,
    rover_phase,
    base_phase,
    sv_positions_ecef,
    base_position_ecef,
    wavelength: float,
    reference_sv_index: int | None = None,
) -> Epoch:
    """Validate and align finite paired code, phase and satellite positions."""
    wavelength = positive(wavelength, "wavelength")
    sv = np.asarray(sv_positions_ecef, dtype=float)
    base = _xyz(base_position_ecef, "base_position_ecef")
    if sv.ndim != 2 or sv.shape[1] != 3:
        raise ValueError("sv_positions_ecef must have shape (n_sv, 3)")
    n = len(sv)
    observations = [
        np.asarray(a, dtype=float) for a in (rover_pr, base_pr, rover_phase, base_phase)
    ]
    if any(a.shape != (n,) for a in observations):
        raise ValueError("code and phase observations must have shape (n_sv,)")
    valid = np.isfinite(sv).all(axis=1)
    for values in observations:
        valid &= np.isfinite(values)
    source = np.flatnonzero(valid)
    if source.size < 5:
        raise ValueError("RTK needs >= 5 common satellites with finite observations")
    if source.size != n:
        sv = sv[valid]
        observations = [a[valid] for a in observations]
    pr_r, pr_b, ph_r, ph_b = observations
    rho_b = np.linalg.norm(sv - base, axis=1)
    if rho_b.min() <= 0:
        raise ValueError("satellite and base positions must differ")
    if reference_sv_index is None:
        ref = int(np.argmin(rho_b))
    else:
        requested = index(reference_sv_index)
        if requested < 0 or requested >= n or not valid[requested]:
            raise ValueError("reference_sv_index must identify a usable satellite")
        ref = int(np.searchsorted(source, requested))
    others = np.flatnonzero(source != source[ref])
    return Epoch(
        sv, base, rho_b, pr_r - pr_b, (ph_r - ph_b) * wavelength, wavelength, source, ref, others
    )


@dataclass(slots=True)
class _Group:
    """Single differences sharing one unknown common offset."""

    sv: np.ndarray
    rho_b: np.ndarray
    observed: np.ndarray
    scale: float

    def rows(self, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        design, rho_r = _geometry(self.sv, position)
        residual = self.observed - (rho_r - self.rho_b)
        design -= design.sum(axis=0) / len(design)
        residual -= residual.sum() / len(residual)
        design *= self.scale
        residual *= self.scale
        return design, residual


def groups(
    epoch: Epoch,
    sigma_pr: float,
    sigma_phase: float,
    integers: np.ndarray | None = None,
) -> list[_Group]:
    """Eliminate free phase ambiguities and combine fully constrained observations.

    An integer vector supplies relative single-difference ambiguities for all
    satellites, with NaN for each satellite whose ambiguity remains free.
    """
    positive(sigma_pr, "sigma_pr")
    positive(sigma_phase, "sigma_phase")
    sd = math.sqrt(2.0)
    if integers is not None and np.isfinite(integers).all():
        # For the same geometry the two independent groups collapse to
        # their inverse-variance mean, each offset absorbed by centering.
        norm = math.hypot(sigma_pr, sigma_phase)
        code_weight = (sigma_phase / norm) ** 2
        observed = epoch.phase - epoch.wavelength * integers
        observed += code_weight * (epoch.code - observed)
        sigma = (sigma_pr / norm) * sigma_phase
        return [_Group(epoch.sv, epoch.rho_b, observed, 1 / (sd * sigma))]
    result = [_Group(epoch.sv, epoch.rho_b, epoch.code, 1 / (sd * sigma_pr))]
    if integers is not None:
        keep = np.isfinite(integers)
        if keep.sum() > 1:
            observed = epoch.phase[keep] - epoch.wavelength * integers[keep]
            result.append(
                _Group(epoch.sv[keep], epoch.rho_b[keep], observed, 1 / (sd * sigma_phase))
            )
    return result


@dataclass(slots=True)
class Fit:
    position: np.ndarray
    covariance: np.ndarray
    n_iter: int


def fit(
    equations: list[_Group],
    initial_position,
    max_iter: int = 8,
    tol: float = 1e-3,
) -> Fit:
    """Solve only the three rover coordinates and retain their covariance."""
    position = _xyz(initial_position, "initial position").copy()
    positive(tol, "tol")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    # Removing receiver clocks can annihilate the entire Jacobian. QR
    # roundoff may then look well conditioned relative to its own scale.
    original_scale = max(group.scale for group in equations)
    for iteration in range(1, max_iter + 1):
        if len(equations) == 1:
            design, residual = equations[0].rows(position)
        else:
            rows, rhs = zip(*(group.rows(position) for group in equations), strict=True)
            design, residual = np.vstack(rows), np.concatenate(rhs)
        try:
            u, singular, vt = np.linalg.svd(design, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("RTK geometry decomposition failed") from exc
        if singular[-1] <= 1e-10 * max(singular[0], original_scale):
            raise RuntimeError("RTK geometry is rank deficient")
        update = vt.T @ ((u.T @ residual) / singular)
        position += update
        if update @ update < tol * tol:
            scaled = vt.T / singular
            return Fit(position, scaled @ scaled.T, iteration)
    raise RuntimeError(f"RTK did not converge in {max_iter} iterations")


def ambiguity_covariance(
    design: np.ndarray,
    covariance: np.ndarray,
    sigma_phase: float,
    wavelength: float,
    n_reference: int = 1,
) -> np.ndarray:
    """Marginal covariance of free ambiguities about a shared phase reference.

    The phase errors are independent of the fitted code position. With
    held integers the mean phase of the held set supplies the reference.
    Its noise is independent of the centered phases in the position fit.
    """
    phase_var = 2 * sigma_phase**2
    result = design @ covariance @ design.T
    result += phase_var / n_reference
    result.flat[:: len(result) + 1] += phase_var
    result /= wavelength**2
    return result


def solution(
    epoch: Epoch,
    fitted: Fit,
    sigma_phase: float,
    integers: np.ndarray | None = None,
) -> dict:
    """Compute double differences at the final position, in original row order."""
    design, predicted = epoch.geometry(fitted.position)
    phase = epoch.dd(epoch.phase - predicted)
    result = {
        "baseline": tuple((fitted.position - epoch.base).tolist()),
        "rover_position": tuple(fitted.position.tolist()),
        "position_covariance": fitted.covariance,
        "n_iter": fitted.n_iter,
        "reference_sv_index": int(epoch.source[epoch.ref]),
        "other_sv_indices": epoch.source[epoch.others],
        "residuals": epoch.dd(epoch.code - predicted),
        "dd_pseudorange": epoch.dd(epoch.code),
    }
    if integers is None:
        result["ambiguities"] = phase / epoch.wavelength
        result["ambiguity_covariance"] = ambiguity_covariance(
            epoch.dd(design), fitted.covariance, sigma_phase, epoch.wavelength
        )
    else:
        result["ambiguities"] = epoch.dd(integers)
        result["phase_residuals"] = phase - epoch.wavelength * result["ambiguities"]
    return result
