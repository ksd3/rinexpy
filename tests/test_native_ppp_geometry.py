"""Differential tests for the emission-time correction."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.ppp import _transmit_positions

pytestmark = pytest.mark.skipif(
    _native.ppp_transmit_positions is None, reason="native flight time kernel unavailable"
)


@pytest.mark.parametrize("size", [0, 1, 3, 16, 31, 32, 40, 51])
@pytest.mark.parametrize("clock_s", [0, -0.000395, 0.001])
def test_flight_clock_and_earth_rotation_agree_with_numpy(monkeypatch, size, clock_s):
    rng = np.random.default_rng(717 + size)
    receiver = np.array([4578883.0, 4001303.0, 2129011.0])
    position = rng.normal(size=(size, 3)) * 15e6
    velocity = rng.normal(size=position.shape) * 3000
    acceleration = rng.normal(size=position.shape) * 0.7
    position[4::13] = np.nan
    delay = np.linalg.norm(position - receiver, axis=1) / 299792458 + clock_s
    delay[2::11] = np.nan
    delay[7::12] = 1000
    for measured in (delay, None, np.full_like(delay, np.nan)):
        options = {"measured_delay_s": measured, "receiver_clock_s": -0.0001}
        inputs = (receiver, position, velocity, acceleration)
        originals = [a.copy() for a in inputs]
        actual = _transmit_positions(*inputs, **options)
        with monkeypatch.context() as patch:
            patch.setattr(_native, "ppp_transmit_positions", None)
            expected = _transmit_positions(*inputs, **options)
        np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=3e-8)
        np.testing.assert_allclose(actual[1], expected[1], rtol=1e-13, atol=2e-21)
        for source, snapshot in zip(inputs, originals, strict=True):
            np.testing.assert_array_equal(source, snapshot)


@pytest.mark.parametrize("bad_index", range(5))
def test_native_flight_requires_aligned_rows(bad_index):
    inputs = [np.ones(3), np.ones((5, 3)), np.ones((5, 3)), np.ones((5, 3)), np.ones(5)]
    inputs[bad_index] = inputs[bad_index][:-1]
    with pytest.raises(ValueError, match="aligned"):
        _native.ppp_transmit_positions(*inputs, 0.0)
