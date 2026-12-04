"""Optional ENU rotation backend and NumPy layout parity."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.geodesy import ecef_to_enu, enu_to_ecef

from .test_enu_tracks import _receivers


@pytest.mark.parametrize("operation", [ecef_to_enu, enu_to_ecef])
@pytest.mark.parametrize("kind", ["fixed", "paired", "grid", "unaligned"])
def test_enu_backend_parity(monkeypatch, operation, kind):
    frames = 1301
    rx, _ = _receivers(frames)
    shape = (frames, 17, 3) if kind == "grid" else (frames, 3)
    if kind == "grid":
        rx = rx[:, None, :]
    elif kind in ("fixed", "unaligned"):
        rx = rx[0]
    values = np.random.default_rng(18).normal(scale=1.5e7, size=shape)
    values[2::300] = np.nan
    if kind == "unaligned":
        memory = bytearray(values.nbytes + 1)
        raw = np.ndarray(values.shape, dtype=np.float64, buffer=memory, offset=1)
        raw[:] = values
        values = raw
    values.flags.writeable = False
    rx.flags.writeable = False
    before = values.copy()
    actual = operation(values, rx)
    monkeypatch.setattr(_native, "rotate_enu", None)
    expected = operation(values, rx)
    np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=0)
    np.testing.assert_array_equal(values, before)


@pytest.mark.skipif(_native.rotate_enu is None, reason="native ENU unavailable")
@pytest.mark.parametrize("index", [0, 1, 2])
def test_native_enu_shape_validation(index):
    args = [np.zeros((2, 17, 3)), np.zeros((2, 3)), np.zeros((2, 3, 3))]
    original = args[index]
    for bad in (original[:1], original[..., :2]):
        args[index] = bad
        with pytest.raises(ValueError, match="matching XYZ"):
            _native.rotate_enu(*args, True)


@pytest.mark.skipif(_native.rotate_enu is None, reason="native ENU unavailable")
@pytest.mark.parametrize(("frames", "width"), [(0, 2), (2, 0)])
def test_native_enu_empty_shapes(frames, width):
    shape = (frames, width, 3)
    actual = _native.rotate_enu(
        np.empty(shape), np.empty((frames, 3)), np.empty((frames, 3, 3)), False
    )
    assert actual.shape == shape
