"""Check geometry masking and delay corrections in the native PPP filters."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy._kalman import corrected_observations

pytestmark = pytest.mark.skipif(
    _native.kalman_correct_observations is None, reason="native Kalman corrections unavailable"
)


@pytest.mark.parametrize("n", [0, 1, 12, 24, 96])
@pytest.mark.parametrize("with_tropo", [True, False])
@pytest.mark.parametrize("with_wet", [True, False])
def test_matches_numpy_with_strided_and_missing_measurements(monkeypatch, n, with_tropo, with_wet):
    rng = np.random.default_rng(25 + n)
    sv = rng.normal(0, 2e7, size=(3, n)).T
    clock = rng.normal(0, 0.0001, 2 * n)[::2]
    code = rng.normal(2.4e7, 1e6, n)[::-1]
    phase = code + rng.normal(0, 250, n)
    wet = rng.uniform(1, 7, n)
    tropo = rng.uniform(1, 20, n)
    sv[1::7, 2] = np.nan
    clock[2::11] = np.nan
    code[3::13] = np.nan
    phase[4::17] = np.nan
    wet[5::19] = np.inf
    tropo[6::23] = np.nan
    args = [sv, clock, code, phase, tropo if with_tropo else None, wet if with_wet else None]
    before = [a.copy() if a is not None else None for a in args]
    for a in args:
        if a is not None:
            a.flags.writeable = False
    actual = corrected_observations(n, *args)
    monkeypatch.setattr(_native, "kalman_correct_observations", None)
    expected = corrected_observations(n, *args)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
    for a, b in zip(args, before, strict=True):
        if a is not None:
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("index", range(6))
def test_reject_unmatched_observation_lengths(index):
    arrays = [np.zeros((4, 3)), *(np.ones(4) for _ in range(5))]
    arrays[index] = arrays[index][:-1]
    with pytest.raises(ValueError, match="per satellite"):
        _native.kalman_correct_observations(*arrays)


def test_unaligned_satellite_data_uses_numpy():
    n = 4
    sv = np.ndarray((n, 3), dtype=float, buffer=bytearray(24 * n + 1), offset=1)
    sv.fill(2.4e7)
    clock = np.full(n, -0.000125)
    code = np.full(n, 2e7)
    phase = np.full(n, np.nan)
    with pytest.raises(ValueError, match="aligned"):
        _native.kalman_correct_observations(sv, clock, code, phase, np.empty(0), np.empty(0))
    _, pr, ph = corrected_observations(n, sv, clock, code, phase, None)
    np.testing.assert_array_equal(pr, code + 299792458 * clock)
    assert np.isnan(ph).all()
