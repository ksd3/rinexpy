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
