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


_MINUTES = int(MAX_AGE_S // _STEP_S)
# A 6 x 31 x 4096 table of float64 checkpoints occupies just under 6 MiB.
_TABLE_ROWS = 4096
# Keep RK4 derivative temporaries bounded even at 1 Hz across a whole day.
_QUERY_ROWS = 8192


def _checkpoints(initial: np.ndarray, external: np.ndarray) -> np.ndarray:
    """Integrate each broadcast in both directions once at whole minutes."""
    n = initial.shape[1]
    table = np.empty((6, 2 * _MINUTES + 1, n))
    table[:, _MINUTES] = initial
    # Advancing both directions together halves the number of RK4 calls.
    state = np.tile(initial, (1, 2))
    acceleration = np.tile(external, (1, 2))
    steps = np.repeat([-_STEP_S, _STEP_S], n)
    for minute in range(1, _MINUTES + 1):
        _step(state, acceleration, steps)
        table[:, _MINUTES - minute] = state[:, :n]
        table[:, _MINUTES + minute] = state[:, n:]
    return table.reshape(6, -1)


def _advance(state: np.ndarray, external: np.ndarray, rows: np.ndarray, dt: np.ndarray) -> None:
    """Advance in place using at most 60 s per step, in cache-sized blocks."""
    for start in range(0, dt.size, _QUERY_ROWS):
        block = slice(start, start + _QUERY_ROWS)
        remaining = dt[block]
        longest = np.abs(remaining).max()
        if not longest:
            continue
        current = state[:, block]
        acc = external.take(rows[block], axis=1)
        if longest <= _STEP_S:
            _step(current, acc, remaining)
            continue
        for _ in range(int(np.ceil(longest / _STEP_S))):
            step = np.clip(remaining, -_STEP_S, _STEP_S)
            _step(current, acc, step)
            remaining = remaining - step


def _from_checkpoints(
    table: np.ndarray, external: np.ndarray, local: np.ndarray, dt: np.ndarray
) -> np.ndarray:
    """Take the last full step toward each query, then one fractional step."""
    minutes = (dt / _STEP_S).astype(np.intp)  # truncate toward zero, including negative dt
    keys = (minutes + _MINUTES) * external.shape[1] + local
    state = table.take(keys, axis=1)
    _advance(state, external, local, dt - minutes * _STEP_S)
    return state


class FdmaOrbit:
    """Reuse whole-minute states on dense grids and repeated solver calls."""

    def __init__(self, initial: np.ndarray, external: np.ndarray) -> None:
        self._initial = initial
        self._external = external
        self._previous = np.empty(0, dtype=np.intp)
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def evaluate(self, rows: np.ndarray, dt: np.ndarray) -> np.ndarray:
        """Return six ECEF components, each row referring to one source broadcast."""
        longest = np.abs(dt).max()
        if longest == 0:
            return self._initial.take(rows, axis=1)
        if longest >= _STEP_S:
            unique, local = np.unique(rows, return_inverse=True)
            cache = self._cache
            if cache is not None and np.array_equal(unique, cache[0]):
                return _from_checkpoints(cache[1], cache[2], local, dt)

            # Both signed paths need 30 steps per source row. For short
            # requests integrate directly until the same records are reused.
            dense = rows.size >= 3 * unique.size
            if unique.size <= _TABLE_ROWS:
                repeated = np.array_equal(unique, self._previous)
                self._previous = unique
                if dense or repeated:
                    acc = self._external.take(unique, axis=1)
                    table = _checkpoints(self._initial.take(unique, axis=1), acc)
                    self._cache = unique, table, acc
                    return _from_checkpoints(table, acc, local, dt)
            elif dense:
                return self._blocked(unique, local, dt)

        state = self._initial.take(rows, axis=1)
        _advance(state, self._external, rows, dt)
        return state

    def _blocked(self, unique: np.ndarray, local: np.ndarray, dt: np.ndarray) -> np.ndarray:
        """Bound checkpoint storage on multi-day archives, preserving query order."""
        state = np.empty((6, dt.size))
        order = np.argsort(local, kind="stable")
        starts = np.arange(0, unique.size, _TABLE_ROWS)
        stops = np.searchsorted(local[order], starts + _TABLE_ROWS)
        left = 0
        for start, right in zip(starts, stops, strict=True):
            rows = unique[start : start + _TABLE_ROWS]
            indices = order[left:right]
            acc = self._external.take(rows, axis=1)
            table = _checkpoints(self._initial.take(rows, axis=1), acc)
            state[:, indices] = _from_checkpoints(table, acc, local[indices] - start, dt[indices])
            left = right
        return state
