"""Shared input checks for the three sequential PPP filters."""

from __future__ import annotations

from math import isfinite

import numpy as np

from . import _native

_NO_DELAY = np.empty(0, dtype=np.float64)
_NO_ISB = np.empty(0, dtype=np.int32)


def check_initial_state(
    n_sv: int,
    position: tuple[float, float, float],
    *,
    initial_zwd_m: float = 0.0,
    **sigmas: float,
) -> None:
    """Reject invalid parameters before allocating the state and covariance."""
    if isinstance(n_sv, bool) or not isinstance(n_sv, (int, np.integer)) or n_sv < 0:
        raise ValueError("n_sv must be a non-negative integer")
    xyz = np.asarray(position, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("initial_position must have three finite ECEF coordinates")
    if not isfinite(initial_zwd_m):
        raise ValueError("initial_zwd_m must be finite")
    for name, sigma in sigmas.items():
        if sigma < 0 or not isfinite(sigma) or not isfinite(float(sigma) * float(sigma)):
            raise ValueError(f"{name} must be >= 0 with finite variance")


def check_index(index: int, n_sv: int) -> int:
    """Normalize a valid satellite index, rejecting negative state offsets."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < n_sv:
        raise ValueError(f"sv_index must be an integer in [0, {n_sv})")
    return int(index)


def check_step(dt: float) -> None:
    """Validate elapsed seconds before any random walk increments are added."""
    if dt < 0 or not isfinite(dt):
        raise ValueError(f"dt must be finite and >= 0, got {dt}")


def corrected_observations(
    n_sv: int,
    sv_ecef: np.ndarray,
    sat_clock_s: np.ndarray,
    pr_if: np.ndarray,
    phase_if: np.ndarray,
    tropo: np.ndarray | None,
    wet: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate one epoch and mask undetermined geometry in both observables.

    Each satellite needs a full ECEF position, a clock and the applicable
    atmospheric model. Code and carrier measurements may independently be
    missing. Never edit the input arrays or change the satellite ordering.
    """
    sv = np.asarray(sv_ecef, dtype=float)
    clock = np.asarray(sat_clock_s, dtype=float)
    code = np.asarray(pr_if, dtype=float)
    phase = np.asarray(phase_if, dtype=float)
    shape = (n_sv,)
    if sv.shape != (n_sv, 3):
        raise ValueError(f"sv_ecef shape mismatch: expected ({n_sv}, 3), got {sv.shape}")
    if clock.shape != shape or code.shape != shape or phase.shape != shape:
        raise ValueError(f"shape mismatch: clock, code and phase must each have shape {shape}")
    if wet is not None and wet.shape != shape:
        raise ValueError(f"wet_mapping shape mismatch: expected {shape}")
    if tropo is not None:
        tropo = np.asarray(tropo, dtype=float)
        if tropo.shape != shape:
            raise ValueError(f"tropospheric delay shape mismatch: expected {shape}")

    if (
        _native.kalman_correct_observations is not None
        and sv.flags.aligned
        and clock.flags.aligned
        and code.flags.aligned
        and phase.flags.aligned
        and (wet is None or wet.flags.aligned)
        and (tropo is None or tropo.flags.aligned)
    ):
        rows = _native.kalman_correct_observations(
            sv,
            clock,
            code,
            phase,
            _NO_DELAY if tropo is None else tropo,
            _NO_DELAY if wet is None else wet,
        )
        return sv, rows[0], rows[1]

    invalid = ~np.isfinite(sv).all(axis=1)
    if wet is not None:
        invalid |= ~np.isfinite(wet)
    with np.errstate(invalid="ignore", over="ignore"):
        correction = 299_792_458.0 * clock
        correction[invalid] = np.nan
        code = code + correction
        phase = phase + correction
        if tropo is not None:
            code -= tropo
            phase -= tropo
    return sv, code, phase


def try_epoch_update(
    x: np.ndarray,
    covariance: np.ndarray,
    initialized: np.ndarray,
    sv: np.ndarray,
    code: np.ndarray,
    phase: np.ndarray,
    sigma_code: float,
    sigma_phase: float,
    wet: np.ndarray = _NO_DELAY,
    isb: np.ndarray = _NO_ISB,
) -> bool:
    """Use one native call when the state can be updated without a copy."""
    if not _native.have_kalman_epoch_update():
        return False
    if (
        not x.flags.c_contiguous
        or not covariance.flags.c_contiguous
        or not sv.flags.aligned
        or not wet.flags.aligned
        or x.dtype != np.float64
        or covariance.dtype != np.float64
    ):
        return False
    _native.kalman_epoch_update(
        x, covariance, initialized, sv, code, phase, wet, isb, sigma_code**2, sigma_phase**2
    )
    return True
