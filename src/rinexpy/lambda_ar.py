"""LAMBDA integer ambiguity resolution for correlated carrier phases.

A unit lower triangular factor `L` satisfies `Q = L D L^T`. The search
accumulates the squared components of `solve(L, integer - float)` divided
by the conditional variances `D`, starting with the first coordinate.
Integer Gauss transformations and variance permutations shorten the search.
See Chang, Yang & Zhou (2005), doi:10.1007/s00190-005-0004-x.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from operator import index
from time import monotonic

import numpy as np

from . import _native


def ldl(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit lower triangular `L` and diagonal `D` for `Q = L D L^T`.

    The input must be a finite symmetric positive definite covariance.
    Average tiny asymmetries from numerical inversion before factoring.
    """
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or not Q.shape[0] or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a nonempty square covariance")
    if not np.isfinite(Q).all():
        raise ValueError("Q must contain finite values")
    delta = Q.T - Q
    if np.max(np.abs(delta)) > 1e-8 * np.max(np.abs(Q.diagonal())):
        raise ValueError("Q must be symmetric")
    chol = np.linalg.cholesky(Q + 0.5 * delta)
    diagonal = chol.diagonal().copy()
    chol /= diagonal
    return chol, diagonal * diagonal


def bootstrap(L: np.ndarray, a_float: np.ndarray) -> np.ndarray:
    """Conditionally round ambiguities using the lower factor of :func:`ldl`.

    Given earlier integer choices, the conditional mean of component i
    is `a_float[i] + L[i, :i] @ residual[:i]`. Each new residual is
    the chosen integer minus its conditional mean.
    """
    L = np.asarray(L, dtype=float)
    a = np.asarray(a_float, dtype=float)
    if a.ndim != 1 or not a.size or L.shape != (a.size, a.size):
        raise ValueError("L and a_float must have shapes (n, n) and (n,)")
    if not np.isfinite(L).all() or not np.isfinite(a).all():
        raise ValueError("L and a_float must contain finite values")
    result = np.empty(a.size, dtype=np.int64)
    residual = np.empty(a.size)
    for i, value in enumerate(a):
        center = value + L[i, :i] @ residual[:i]
        result[i] = round(center)
        residual[i] = result[i] - center
    return result


class ILSAborted(RuntimeError):
    """Integer search exhausted its budget.

    `candidates` and `sq_errors` carry the best partial solutions found.
    The search has not proved they are the closest integer vectors.
    """

    def __init__(
        self,
        message: str,
        candidates: np.ndarray,
        sq_errors: np.ndarray,
    ):
        super().__init__(message)
        self.candidates = candidates
        self.sq_errors = sq_errors


# (row, previous row, integer multiplier, offset). A zero multiplier
# denotes a swap. Replaying operations in reverse keeps the inverse exact
# without building or inverting a dense floating-point transformation.
_Operation = tuple[int, int, int, int]


def _reduce(
    z: list[float],
    lower: list[list[float]],
    variance: list[float],
    deadline: float | None,
) -> list[_Operation]:
    """Decorrelate the integer lattice in place, tightest dimensions first."""
    history: list[_Operation] = []
    n = len(z)
    j = 1
    while j < n:
        if deadline is not None and monotonic() >= deadline:
            break
        row = lower[j]
        for i in range(j - 1, -1, -1):
            if abs(row[i]) <= 0.5:
                continue
            mu = round(row[i])
            for k in range(i + 1):
                row[k] -= mu * lower[i][k]
            # Recentering protects fractional cycles even for large
            # ambiguities. Both the shear and translation preserve Z^n.
            value = z[j] - mu * z[i]
            offset = round(value)
            z[j] = value - offset
            history.append((j, i, mu, offset))

        i = j - 1
        coupling = row[i]
        marginal = variance[j] + coupling * coupling * variance[i]
        if marginal >= variance[i] * (1.0 - 1e-12):
            j += 1
            continue

        # Swap adjacent variables and refactor only their two columns.
        # The permutation tightens the bound earlier in the search tree.
        eta = variance[j] / marginal
        gain = coupling * (variance[i] / marginal)
        variance[i], variance[j] = marginal, variance[i] * eta
        lower[i][:i], row[:i] = row[:i], lower[i][:i]
        row[i] = gain
        for k in range(j + 1, n):
            tail = lower[k]
            left, right = tail[i], tail[j]
            tail[i] = gain * left + eta * right
            tail[j] = left - coupling * right
        z[i], z[j] = z[j], z[i]
        history.append((j, i, 0, 0))
        j = max(1, i)
    return history


def _search(
    a: np.ndarray,
    Q: np.ndarray,
    count: int,
    max_nodes: int,
    max_seconds: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    deadline = None if max_seconds is None else monotonic() + max_seconds
    if not np.isfinite(a).all() or np.max(np.abs(a)) >= 2**53:
        raise ValueError("a_float must contain finite ambiguities below 2**53 cycles")
    L, D = ldl(Q)
    origin = np.rint(a).astype(np.int64)
    z = (a - origin).tolist()
    lower, variance = L.tolist(), D.tolist()
    history = _reduce(z, lower, variance, deadline)
    n = len(z)
    centers = [0.0] * n
    current = [0] * n
    step = [0] * n
    residual = [0.0] * n
    cost = [0.0] * (n + 1)
    candidates: list[list[int]] = []
    errors: list[float] = []
    bound = math.inf
    nodes = aborted = i = 0
    descend = True
    while True:
        if nodes == max_nodes:
            aborted = 1
            break
        if deadline is not None and monotonic() >= deadline:
            aborted = 2
            break
        nodes += 1
        if descend:
            # Forward substitution in the reduced lower triangular factor.
            center = z[i]
            row = lower[i]
            for k in range(i):
                center += row[k] * residual[k]
            centers[i] = center
            current[i] = round(center)
            step[i] = 1 if center >= current[i] else -1
        else:
            # Enumerate nearest first. Beyond the first pruned sibling
            # all remaining siblings necessarily exceed the bound too.
            current[i] += step[i]
            step[i] = -step[i] + (-1 if step[i] > 0 else 1)
        diff = current[i] - centers[i]
        score = cost[i] + diff * diff / variance[i]
        descend = False
        if score >= bound:
            if i == 0:
                break
            i -= 1
        elif i + 1 < n:
            residual[i] = diff
            i += 1
            cost[i] = score
            descend = True
        else:
            pos = bisect_right(errors, score)
            errors.insert(pos, score)
            candidates.insert(pos, current.copy())
            if len(errors) > count:
                errors.pop()
                candidates.pop()
            if len(errors) == count:
                bound = errors[-1]

    if not candidates:
        if not aborted:
            raise np.linalg.LinAlgError("non-finite integer search cost")
        best = bootstrap(L, a - origin)
        whitened = np.linalg.solve(L, best - (a - origin))
        error = whitened @ (whitened / D)
        return (best + origin)[None, :], np.array([error]), L, nodes, aborted

    for candidate in candidates:
        for j, i, mu, offset in reversed(history):
            if mu:
                candidate[j] += mu * candidate[i] + offset
            else:
                candidate[j], candidate[i] = candidate[i], candidate[j]
    result = np.asarray(candidates, dtype=np.int64)
    if np.any((result >= 2**53) | (result <= -(2**53))):
        raise OverflowError("integer solution exceeds exact floating-point range")
    return result + origin, np.asarray(errors), L, nodes, aborted


def integer_least_squares(
    a_float: np.ndarray,
    Q: np.ndarray,
    *,
    n_cands: int = 2,
    max_nodes: int = 100_000,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the closest integer vectors under the inverse covariance metric.

    `a_float` is an n-vector in cycles and `Q` its positive definite
    covariance in cycles squared. Returns `(candidates, sq_errors, L)`.
    Candidate rows are in the original coordinates, ordered by increasing
    `(integer - a_float).T @ solve(Q, integer - a_float)`. The unit lower
    triangular factor `L` also refers to the original covariance.

    Both implementations use integer Gauss transformations and adjacent
    permutations followed by a nearest-first branch-and-bound search.
    `max_nodes` limits the number of partial integers examined. An optional
    wall-clock budget `max_seconds` covers reduction and search. Exhausting
    either raises :class:`ILSAborted` with partial candidates, including a
    bootstrap estimate if the search never reached a complete integer.
    """
    a = np.asarray(a_float, dtype=float, order="C")
    Q = np.asarray(Q, dtype=float, order="C")
    if a.ndim != 1 or not a.size or Q.shape != (a.size, a.size):
        raise ValueError("a_float and Q must have shapes (n,) and (n, n) with n > 0")
    n_cands, max_nodes = index(n_cands), index(max_nodes)
    if n_cands <= 0 or max_nodes < 0:
        raise ValueError("n_cands must be positive and max_nodes nonnegative")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds < 0):
        raise ValueError("max_seconds must be finite and nonnegative")
    if _native.have_lambda_ils():
        try:
            result = _native.lambda_ils(a, Q, n_cands, max_nodes, max_seconds)
        except RuntimeError as exc:
            raise np.linalg.LinAlgError(str(exc)) from exc
    else:
        result = _search(a, Q, n_cands, max_nodes, max_seconds)
    candidates, sq, L, nodes, aborted = result
    if aborted:
        limit = f"max_nodes={max_nodes}" if aborted == 1 else f"max_seconds={max_seconds}"
        raise ILSAborted(
            f"integer_least_squares: {limit} exceeded after {nodes} nodes", candidates, sq
        )
    return candidates, sq, L


def lambda_resolve(
    a_float: np.ndarray,
    Q: np.ndarray,
    *,
    ratio_threshold: float = 3.0,
    min_likelihood_ratio: float = 1.0,
    max_nodes: int = 100_000,
    max_seconds: float | None = None,
) -> dict:
    """Resolve carrier ambiguities and apply a second-best to best ratio test.

    `a_float` and `Q` are the float ambiguity vector and covariance.
    `ratio_threshold` is the minimum acceptable squared error ratio.
    `min_likelihood_ratio` optionally requires additional separation of
    the two nearest integer hypotheses. Under an unbiased Gaussian error
    model with correct covariance, the natural log likelihood ratio is
    half their squared cost difference. Increasing the threshold above
    one can reject high-ratio candidates with large absolute uncertainty.
    The test does not bound false fixes under miscalibrated noise or bias.
    `max_nodes` and `max_seconds` bound :func:`integer_least_squares`.
    An incomplete search returns partial candidates with `aborted=True`
    and `accepted=False`. A single partial candidate has no ratio and
    is reported with ratio zero. `log_likelihood_ratio` is None when
    the search is incomplete.
    """
    if not math.isfinite(min_likelihood_ratio) or min_likelihood_ratio < 1:
        raise ValueError("min_likelihood_ratio must be finite and at least 1")
    aborted = False
    try:
        candidates, sq, _ = integer_least_squares(
            a_float, Q, n_cands=2, max_nodes=max_nodes, max_seconds=max_seconds
        )
    except ILSAborted as exc:
        candidates, sq = exc.candidates, exc.sq_errors
        aborted = True
    ratio = 0.0
    if sq.size > 1:
        ratio = float(sq[1]) / float(sq[0]) if sq[0] > 0 else math.inf
    separation = None if aborted else float((sq[1] - sq[0]) * 0.5)
    return {
        "a_int": candidates[0],
        "ratio": ratio,
        "log_likelihood_ratio": separation,
        "accepted": bool(
            separation is not None
            and ratio >= ratio_threshold
            and separation >= math.log(min_likelihood_ratio)
        ),
        "candidates": candidates,
        "sq_errors": sq,
        "aborted": aborted,
    }


__all__ = [
    "ILSAborted",
    "bootstrap",
    "integer_least_squares",
    "lambda_resolve",
    "ldl",
]
