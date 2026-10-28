"""Cross-check epoch updates, including interleaved system biases and dropouts."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.kalman import StaticPPPFilter
from rinexpy.kalman_multignss import StaticPPPFilterMultiGNSS
from rinexpy.kalman_ztd import StaticPPPFilterZTD

pytestmark = pytest.mark.skipif(
    not _native.have_kalman_epoch_update(), reason="native epoch filter unavailable"
)


@pytest.mark.parametrize("systems", ["", "wet", "GGGGGGGG", "GERECGRG"])
def test_replay_matches_every_numpy_update(monkeypatch, systems):
    rng = np.random.default_rng(196)
    truth = np.array([4.1e6, -5e5, 4.4e6])
    prior = tuple(truth + [5.0, -8.0, 10.0])
    n = 8
    if not systems:
        native = StaticPPPFilter(n, prior)
    elif systems == "wet":
        native = StaticPPPFilterZTD(n, prior)
    else:
        native = StaticPPPFilterMultiGNSS(n, systems, prior)
    reference = deepcopy(native)
    for k in range(96):
        # Non-contiguous input and missing data in different channels.
        sv = rng.normal(size=(3, n)).T * 1.6e7
        ranges = np.linalg.norm(sv - truth, axis=1) + 70.0
        code = ranges + rng.normal(size=n)
        phase = ranges + np.arange(n) + rng.normal(size=n) * 0.005
        sv[k % n] = np.nan
        phase[(k + 1) % n] = np.nan
        code[(k + 2) % n] = np.nan
        clocks = rng.uniform(-1e-9, 1e-9, n)
        args = [sv, clocks, code, phase]
        if systems:
            args.append(rng.uniform(1.0, 3.0, n))
        for state in (native, reference):
            if k % 11 == 0:
                state.reset_ambiguity(2)
            state.predict(30.0)
        native.update(*args)
        with monkeypatch.context() as patch:
            patch.setattr(_native, "have_kalman_scalar_update", lambda: False)
            patch.setattr(_native, "kalman_correct_observations", None)
            reference.update(*args)
        np.testing.assert_array_equal(native._ambig_initialised, reference._ambig_initialised)
        np.testing.assert_allclose(native.x, reference.x, atol=2e-6, rtol=0)
        np.testing.assert_allclose(native.P, reference.P, atol=1e-8, rtol=1e-9)


def test_only_uncorrelated_unseen_ambiguities_stay_unchanged():
    n = 32
    receiver = np.array([4.1e6, -5e5, 4.4e6])
    state = StaticPPPFilterZTD(n, tuple(receiver))
    # Link 17 was tracked earlier and retains a clock correlation.
    # Although absent now, it must move during the code update on link 0.
    slot = 5 + 17
    state._ambig_initialised[17] = True
    state.P[slot, 3] = state.P[3, slot] = 300
    before = state.P.copy()
    position = np.full((n, 3), np.nan)
    position[0] = receiver + np.array([20e6, 0, 0])
    code = np.full(n, np.nan)
    code[0] = 20e6 + 1.0
    phase = np.full(n, np.nan)
    wet = np.full(n, 1.5)
    # Independent full Joseph update. H has only x, clock and delay terms.
    h = np.zeros(5 + n)
    h[[0, 3, 4]] = [-1, 1, wet[0]]
    variance = state.sigma_code**2
    gain = before @ h / (h @ before @ h + variance)
    transform = np.eye(h.size) - np.outer(gain, h)
    expected = transform @ before @ transform.T + variance * np.outer(gain, gain)
    state.update(position, np.zeros(n), code, phase, wet)
    np.testing.assert_allclose(state.P, expected, atol=1e-10, rtol=1e-14)
    assert state.x[slot] != 0.0
    assert state.P[slot, 3] != before[slot, 3]
    rest = np.arange(5, 5 + n) != slot
    np.testing.assert_array_equal(state.P[5:][rest], before[5:][rest])
    state.reset_ambiguity(17)
    state.update(position, np.zeros(n), code, phase, wet)
    np.testing.assert_array_equal(state.P[5:], np.diag(np.diag(before))[5:])


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 11, 31, 32, 33, 37, 96])
def test_joseph_rows_match_dense_updates_across_vector_tails(n):
    rng = np.random.default_rng(765 + n)
    # Vary both the row stride and the starting address modulo 32.
    backing = np.full(n * n + 2, np.nan)
    covariance = backing[1:-1].reshape(n, n)
    factor = rng.normal(size=(n, n))
    covariance[:] = factor @ factor.T + np.eye(n)
    x = rng.normal(size=n)
    indices = np.array([0, 2, 3] if n == 4 else [0, 2, 3, n - 1], dtype=np.int32)
    coefficients = rng.normal(size=indices.size)
    h = np.zeros(n)
    h[indices] = coefficients
    variance = 2.5e-5
    innovation = -1.25
    gain = covariance @ h / (h @ covariance @ h + variance)
    transform = np.eye(n) - np.outer(gain, h)
    expected = transform @ covariance @ transform.T + variance * np.outer(gain, gain)
    expected_x = x + gain * innovation
    _native.kalman_scalar_update_sparse(x, covariance, indices, coefficients, innovation, variance)
    assert np.isnan(backing[[0, -1]]).all()
    np.testing.assert_allclose(x, expected_x, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(covariance, expected, atol=1e-12, rtol=1e-14)


def _args():
    return [
        np.zeros(8),
        np.eye(8),
        np.zeros(2, dtype=bool),
        np.ones((2, 3)),
        np.ones(2),
        np.ones(2),
        np.ones(2),
        np.array([-1, 5], dtype=np.int32),
        1.0,
        0.000025,
    ]


@pytest.mark.parametrize(
    ("i", "invalid"),
    [
        (1, np.eye(7)),
        (2, np.zeros(3, dtype=bool)),
        (3, np.ones((2, 2))),
        (4, np.ones(3)),
        (5, np.ones(1)),
        (6, np.empty(0)),
        (7, np.array([-1, 6], dtype=np.int32)),
        (7, np.array([-2, 5], dtype=np.int32)),
        (8, np.nan),
        (9, -1.0),
    ],
)
def test_reject_inconsistent_native_inputs_before_mutation(i, invalid):
    args = _args()
    args[i] = invalid
    with pytest.raises(ValueError):
        _native.kalman_epoch_update(*args)
    assert not np.any(args[0]) and not np.any(args[2])


@pytest.mark.parametrize("i", [0, 1, 2])
def test_never_accept_a_temporary_for_output_arrays(i):
    args = _args()
    args[i] = args[i].astype(np.float32)
    with pytest.raises(TypeError):
        _native.kalman_epoch_update(*args)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        (0, np.zeros(8, dtype=np.float32), TypeError),
        (1, np.eye(8).T, TypeError),
        (2, np.array([1 << 32], dtype=np.int64), TypeError),
        (3, np.array([np.nan]), ValueError),
        (4, np.inf, ValueError),
        (5, -1.0, ValueError),
    ],
)
def test_scalar_update_never_silently_modifies_a_copy_or_invalid_state(field, value, error):
    args = [np.zeros(8), np.eye(8), np.array([0], dtype=np.int32), np.ones(1), 5.0, 1.0]
    args[field] = value
    with pytest.raises(error):
        _native.kalman_scalar_update_sparse(*args)
    assert not np.any(args[0])
    np.testing.assert_array_equal(args[1], np.eye(8))
