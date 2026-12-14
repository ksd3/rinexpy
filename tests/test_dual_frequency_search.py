"""Compare joint dual-frequency fixes with a small exhaustive search."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from rinexpy.multifreq import F1, F5, lambda_dual_freq

_C = 299_792_458.0


def _enumerate(a, covariance):
    lattice = np.rint(a) + np.array(list(product(range(-4, 5), repeat=len(a))))
    delta = lattice - a
    scores = np.sum(delta.T * np.linalg.solve(covariance, delta.T), axis=0)
    best = np.argsort(scores)[:2]
    return lattice[best], scores[best]


def test_joint_search_uses_covariance_and_original_satellite_indices():
    # Independent L1 and wide-lane rounding would pick -27 for the first L2.
    a1 = np.array([35.24, np.nan, -70.0])
    a2 = np.array([-27.0, 0.0, 3.0])
    m = np.array([0, 2, 3, 5])
    covariance = np.full((6, 6), np.nan)
    subset = np.array(
        [
            [0.05, 0, 0.18, 0],
            [0, 0.001, 0, 0],
            [0.18, 0, 0.80, 0],
            [0, 0, 0, 0.001],
        ]
    )
    covariance[np.ix_(m, m)] = subset
    expected, scores = _enumerate(np.r_[a1, a2][m], subset)
    result = lambda_dual_freq(a1, a2, covariance)
    np.testing.assert_array_equal(result["sv_indices"], [0, 2])
    np.testing.assert_array_equal(result["lambda"]["candidates"], expected)
    np.testing.assert_allclose(result["lambda"]["sq_errors"], scores)
    assert result["lambda"]["ratio"] == pytest.approx(scores[1] / scores[0])
    np.testing.assert_array_equal(result["fixed_mask"], [True, False, True])
    np.testing.assert_array_equal(result["N_L1"], [35, 0, -70])
    np.testing.assert_array_equal(result["N_L2"], [-28, 0, 3])
    np.testing.assert_array_equal(result["N_WL"], [63, 0, -73])


@pytest.mark.parametrize(
    "options", [{"ratio_threshold": 5}, {"min_likelihood_ratio": 20}, {"max_nodes": 0}]
)
def test_joint_rejection_leaves_no_claimed_integers(options):
    covariance = np.array([[0.05, 0.18], [0.18, 0.8]])
    result = lambda_dual_freq(np.array([35.24]), np.array([-27.0]), covariance, **options)
    assert result["lambda"]["aborted"] == ("max_nodes" in options)
    assert not result["lambda"]["accepted"]
    assert not result["fixed_mask"].any()
    for key in ("N_L1", "N_L2", "N_WL"):
        assert not result[key].any()


@pytest.mark.parametrize("covariance", [None, 0.02 * np.eye(4)])
def test_raw_mw_check_requires_matching_lane(covariance):
    rho = np.array([23e6, 20e6])
    i1 = np.array([4.7, 3.5])
    i5 = i1 * (F1 / F5) ** 2
    n1, n5 = np.array([35, -3]), np.array([-27, 11])
    p1, p5 = rho + i1, rho + i5
    l1, l5 = (rho - i1) * F1 / _C + n1, (rho - i5) * F5 / _C + n5
    l1[1] += 1  # unmatched cycle slip
    out = lambda_dual_freq(
        n1,
        n5,
        covariance,
        phi1_cycles=l1,
        phi2_cycles=l5,
        p1_m=p1,
        p2_m=p5,
        f1=F1,
        f2=F5,
    )
    np.testing.assert_array_equal(out["fixed_mask"], [True, False])
    np.testing.assert_array_equal(out["N_L2"], [-27, 0])
    np.testing.assert_array_equal(out["N_WL"], [62, 0])
    with pytest.warns(UserWarning, match="raw"):
        out = lambda_dual_freq(n1, n5, covariance, p1_m=p1, p2_m=p5)
    np.testing.assert_array_equal(out["N_L2"], n5)
    assert out["fraction_fixed"] == 1.0


@pytest.mark.parametrize("covariance", [None, np.eye(6)])
def test_missing_pairs_are_unfixed_without_invalid_cast(covariance):
    with np.errstate(all="raise"):
        out = lambda_dual_freq(
            np.array([np.nan, np.inf, 5.0]), np.array([5.0, np.inf, -np.inf]), covariance
        )
    assert out["fraction_fixed"] == 0
    assert out["lambda"] is None
    assert not out["N_L1"].any()


def test_reject_partial_or_inconsistent_inputs():
    a = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="cov_block"):
        lambda_dual_freq(a, a, np.eye(2))
    with pytest.raises(ValueError, match="cov_block"):
        lambda_dual_freq(a, a, min_likelihood_ratio=20)
    with pytest.raises(ValueError, match="both pseudoranges"):
        lambda_dual_freq(a, a, p1_m=a)
    with pytest.raises(ValueError, match="both raw phases"):
        lambda_dual_freq(a, a, p1_m=a, p2_m=a, phi1_cycles=a)
    with pytest.raises(ValueError, match="same shape"):
        lambda_dual_freq(a, a, p1_m=a[:1], p2_m=a[:1])
