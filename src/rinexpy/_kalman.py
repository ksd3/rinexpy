"""Shared input checks for the three sequential PPP filters."""

from __future__ import annotations

from math import isfinite

import numpy as np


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
