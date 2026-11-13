"""Earth rotation with fixed and moving receivers."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.spp import _receive_frame


def _iterated(transmit, track):
    """Converge the implicit geometric flight time independently for each link."""
    receive = transmit.copy()
    for _ in range(5):
        seconds = np.linalg.norm(receive - track, axis=1) / 299792458.0
        theta = 7.2921151467e-5 * seconds
        c, s = np.cos(theta), np.sin(theta)
        receive[:, 0] = c * transmit[:, 0] + s * transmit[:, 1]
        receive[:, 1] = -s * transmit[:, 0] + c * transmit[:, 1]
    return receive


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("count", [0, 1, 2, 35, 5000])
def test_iterated_flight_time(moving, count):
    rng = np.random.default_rng(7531)
    transmit = rng.normal(size=(count, 3))
    transmit *= 26.56e6 / np.linalg.norm(transmit, axis=1)[:, None]
    track = rng.normal(size=(count, 3))
    track *= 6.37e6 / np.linalg.norm(track, axis=1)[:, None]
    receiver = track[::-1] if moving else np.array([4e6, 0.0, -5e6])
    transmit.flags.writeable = False
    receiver.flags.writeable = False
    actual = _receive_frame(transmit, receiver)
    assert actual.shape == (count, 3)
    np.testing.assert_array_equal(actual[:, 2], transmit[:, 2])
    np.testing.assert_allclose(actual, _iterated(transmit, receiver), rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    ("sv", "rx"),
    [((3,), (3,)), ((2, 3), (3, 3)), ((3, 2), (3,)), ((3, 3), (2,))],
)
def test_invalid_link_shapes(sv, rx):
    with pytest.raises(ValueError, match="receiver"):
        _receive_frame(np.zeros(sv), np.zeros(rx))


def test_backend_parity_for_strides_and_missing_positions(monkeypatch):
    rng = np.random.default_rng(205)
    sv = rng.normal(size=(3, 3000)).T * 2e7
    sv[51] = np.nan
    track = rng.normal(size=(3000, 3))[::-1] * 6e6
    early = _receive_frame(sv, track)
    monkeypatch.setattr(_native, "receive_frame", None)
    expected = _receive_frame(sv, track)
    assert np.isnan(early[51]).all()
    np.testing.assert_allclose(early, expected, rtol=0, atol=1e-8)


def test_unaligned_input_uses_portable_rotation():
    data = np.frombuffer(bytearray(121), offset=1, dtype=float).reshape(-1, 3)
    data[:] = [1.5e7, 1.5e7, -1.5e7]
    receiver = np.array([4.0e6, 1.0e6, 5.0e6])
    actual = _receive_frame(data, receiver)
    np.testing.assert_allclose(actual, _iterated(data, receiver), rtol=0, atol=1e-8)


@pytest.mark.skipif(_native.receive_frame is None, reason="optional native kernel")
def test_native_rejects_mismatched_track_and_aliases_no_input():
    sat = np.ones((2, 3))
    with pytest.raises(ValueError, match="receiver"):
        _native.receive_frame(sat, np.zeros((4, 3)))
    with pytest.raises(ValueError, match="receiver"):
        _native.receive_frame(sat, np.zeros(4))
    with pytest.raises(ValueError, match="receiver"):
        _native.receive_frame(np.ones((2, 1)), np.zeros(3))
    out = _native.receive_frame(sat, np.zeros(3))
    out[:] = 0
    assert np.all(sat == 1)
