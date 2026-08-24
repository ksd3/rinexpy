"""Independent integer-grid checks for correlated ambiguity resolution."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.lambda_ar import ILSAborted, bootstrap, integer_least_squares, lambda_resolve, ldl


@pytest.fixture(autouse=True, params=["python", "native"])
def implementation(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(_native, "_lambda_ils", None)
    elif not _native.have_lambda_ils():
        pytest.skip("Reduced native LAMBDA unavailable")


def _scores(points, a, Q):
    delta = points - a
    return np.einsum("ij,ij->i", delta, np.linalg.solve(Q, delta.T).T)


def test_correlated_wrong_fix_rejected():
    """The old triangular orientation confidently accepted [0, 1]."""
    a = np.array([0.37, 0.83])
    Q = np.array([[1.0, 1.2], [1.2, 1.8]])
    sol = lambda_resolve(a, Q)
    np.testing.assert_array_equal(sol["candidates"], [[0, 0], [1, 2]])
    np.testing.assert_allclose(sol["sq_errors"], _scores(sol["candidates"], a, Q))
    assert sol["ratio"] == pytest.approx(1.5850312689126493)
    assert not sol["accepted"]


def test_likelihood_threshold_distinguishes_same_ratio_at_different_noise():
    noisy = lambda_resolve([0.05], [[1.0]], min_likelihood_ratio=2)
    quiet = lambda_resolve([0.05], [[0.01]], min_likelihood_ratio=2)
    assert noisy["ratio"] == pytest.approx(quiet["ratio"])
    assert noisy["log_likelihood_ratio"] == pytest.approx(0.45)
    assert quiet["log_likelihood_ratio"] == pytest.approx(45)
    assert not noisy["accepted"] and quiet["accepted"]
    assert lambda_resolve([0.05], [[1.0]])["accepted"]
    assert lambda_resolve([0.05], [[1.0]], max_nodes=1)["log_likelihood_ratio"] is None
    with pytest.raises(ValueError, match="min_likelihood_ratio"):
        lambda_resolve([0.05], [[1.0]], min_likelihood_ratio=0)


@pytest.mark.parametrize("n", [2, 3])
def test_best_five_against_exhaustive_grid(n):
    """Prove grid coverage using the largest eigenvalue of the covariance."""
    rng = np.random.default_rng(426 + n)
    grid = np.array(list(product(range(-6, 7), repeat=n)))
    for _ in range(40):
        a = rng.uniform(-0.5, 0.5, n)
        basis = rng.normal(size=(n, n))
        Q = basis @ basis.T + 0.5 * np.eye(n)
        scores = _scores(grid, a, Q)
        order = np.argsort(scores)[:5]
        assert scores[order[-1]] < 6.5**2 / np.linalg.eigvalsh(Q)[-1]
        candidates, errors, L = integer_least_squares(a, Q, n_cands=5)
        np.testing.assert_array_equal(candidates, grid[order])
        np.testing.assert_allclose(errors, scores[order], rtol=2e-12)
        np.testing.assert_allclose(L, ldl(Q)[0], atol=2e-14)


def test_reduction_far_integer_and_large_origin():
    """A long shear puts both closest integers outside the old 39-cycle cap."""
    Q = np.array([[1.0, 100.0], [100.0, 10000.1]])
    origin = np.array([200_000_000, -100_000_000])
    a = origin + [0.49, 0.6]
    expected = origin + np.array([[0, -48], [1, 52]])
    for order in ([0, 1], [1, 0]):
        candidates, errors, _ = integer_least_squares(
            a[order], Q[np.ix_(order, order)], max_nodes=20
        )
        np.testing.assert_array_equal(candidates, expected[:, order])
        np.testing.assert_allclose(errors, _scores(expected, a, Q), rtol=1e-9)


def test_no_hidden_candidate_cap():
    cand, errors, _ = integer_least_squares([0.125], [[1.0]], n_cands=120)
    grid = np.arange(-60, 61)
    order = np.argsort(np.abs(grid - 0.125))[:120]
    np.testing.assert_array_equal(cand[:, 0], grid[order])
    np.testing.assert_allclose(errors, (grid[order] - 0.125) ** 2)


def test_bootstrap_and_budget_scores_follow_conditional_means():
    a = np.array([0.49, 0.6])
    Q = np.array([[1.0, 0.9], [0.9, 1.0]])
    # Component 2 conditioned on the first integer is 0.6 - 0.9 * 0.49.
    np.testing.assert_array_equal(bootstrap(ldl(Q)[0], a), [0, 0])
    for key in ("max_nodes", "max_seconds"):
        with pytest.raises(ILSAborted, match=key) as exc:
            integer_least_squares(a, Q, **{key: 0})
        np.testing.assert_array_equal(exc.value.candidates, [[0, 0]])
        np.testing.assert_allclose(exc.value.sq_errors, _scores([[0, 0]], a, Q))
        partial = lambda_resolve(a, Q, **{key: 0})
        assert partial["aborted"] and not partial["accepted"]
        assert partial["ratio"] == 0


def test_invalid_inputs_fail_before_fix():
    a = np.array([0.1, 0.2])
    for bad in ([0.2], [0.2, np.nan], np.empty((1, 2)), [np.inf, 1.0]):
        with pytest.raises(ValueError):
            integer_least_squares(bad, np.eye(2))
    for bad_q in (np.ones(2), [[1, np.nan], [0, 1]], [[1, 0.1], [0, 1]]):
        with pytest.raises(ValueError):
            integer_least_squares(a, bad_q)
    for singular in (np.ones((2, 2)), np.array([[1, 1.1], [1.1, 1]])):
        with pytest.raises(np.linalg.LinAlgError):
            integer_least_squares(a, singular)
    for limits in ({"n_cands": 0}, {"max_nodes": -1}, {"max_seconds": np.nan}):
        with pytest.raises(ValueError):
            integer_least_squares(a, np.eye(2), **limits)
