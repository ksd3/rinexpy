"""GLONASS FDMA broadcast motion in rotating PZ-90 coordinates.

The GLONASS L1/L2 ICD 5.1 (2008), Appendix A.3.1.2 gives the model,
constants, and ±15 minute integration interval. The Y Coriolis term
and Z quadrupole term use the corrections in RTKLIB manual 2.4.2,
Appendix E, consistent with the gradient of the J2 potential.
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_378_136.0
MAX_AGE_S = 900.0
_GM = 3.9860044e14
_J2 = 1.0826257e-3
_OMEGA = 7.292115e-5
_QUADRUPOLE = 1.5 * _J2 * _GM * EARTH_RADIUS_M**2
_STEP_S = 60.0


def _derivative(state: np.ndarray, external: np.ndarray) -> np.ndarray:
    """Time derivative of six ECEF components in SI units, one state per column."""
    x, y, z, vx, vy, _ = state
    z2 = z * z
    r2 = x * x + y * y + z2
    r3 = r2 * np.sqrt(r2)
    j = _QUADRUPOLE / (r2 * r3)
    radial = -_GM / r3 + j * (5.0 * z2 / r2 - 1.0)
    horizontal = radial + _OMEGA**2

    derivative = np.empty_like(state)
    derivative[:3] = state[3:]
    derivative[3] = horizontal * x + (2 * _OMEGA) * vy + external[0]
    derivative[4] = horizontal * y - (2 * _OMEGA) * vx + external[1]
    derivative[5] = (radial - 2 * j) * z + external[2]
    return derivative


def _step(state: np.ndarray, external: np.ndarray, dt: np.ndarray) -> None:
    """Advance a batch by signed time steps using classical fourth-order Runge-Kutta."""
    half = 0.5 * dt
    k1 = _derivative(state, external)
    k2 = _derivative(state + half * k1, external)
    k3 = _derivative(state + half * k2, external)
    k4 = _derivative(state + dt * k3, external)
    state += (dt / 6.0) * (k1 + k4 + 2.0 * (k2 + k3))


def propagate(state: np.ndarray, external: np.ndarray, dt: np.ndarray) -> None:
    """Integrate in place, holding the broadcast lunar/solar acceleration constant."""
    remaining = dt
    while np.any(remaining):
        step = np.clip(remaining, -_STEP_S, _STEP_S)
        _step(state, external, step)
        remaining = remaining - step
