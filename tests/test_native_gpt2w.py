"""Cross-check GPT2w acceleration, including manually supplied grids."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from rinexpy import _native, gpt2w


def _grid(legacy):
    # All harmonics vary spatially, including nonzero semiannual sine.
    rng = np.random.default_rng(5132)
    data = rng.normal(size=(4, 5, 42))
    data[:, :, [0, 5, 10, 15]] += [99000.0, 280.0, 7.0, -6.0]
    data[:, :, 20] *= 50
    data[:, :, 21] *= 400
    data[:, :, 22:42] *= 0.01
    data[:, :, [22, 27, 32, 37]] += [1.2, 0.5, 2.4, 270]
    if legacy:
        data = np.concatenate(
            (
                data[:, :, 20:22],
                data[:, :, :5] / 100,
                data[:, :, 5:10],
                data[:, :, 10:20] / 1000,
                data[:, :, 37:42],
                data[:, :, 32:37],
                data[:, :, 22:32] / 1000,
            ),
            axis=-1,
        )
    return {"lat": np.arange(48, 44, -1), "lon": np.arange(12, 17), "data": data}


needs_native = pytest.mark.skipif(_native.gpt2w_surface is None, reason="needs GPT2w kernel")


@needs_native
@pytest.mark.parametrize("seasonal", [True, False])
def test_gpt2w_agrees_with_numpy(monkeypatch, seasonal):
    official, legacy = _grid(False), _grid(True)
    official["data"].setflags(write=False)
    rng = np.random.default_rng(541)

    def evaluate(grid, lat, lon, height):
        return gpt2w(grid, lat, lon, datetime(2018, 7, 19, 12), height, seasonal=seasonal)

    points = rng.uniform([45, 12, -250], [48, 16, 4300], size=(100, 3))
    accelerated = [evaluate(official, *point) for point in points]
    custom = [evaluate(legacy, *point) for point in points]
    monkeypatch.setattr(_native, "gpt2w_surface", None)
    for point, a, b in zip(points, accelerated, custom, strict=True):
        expected = evaluate(official, *point)
        assert a == pytest.approx(expected, rel=1e-13, abs=1e-15)
        assert b == pytest.approx(expected, rel=1e-13, abs=1e-15)


def test_noncontiguous_single_precision_and_unaligned_grids():
    grid = _grid(False)
    data = grid["data"]
    expected = gpt2w(grid, 46.75, 12.65, 365.75, 140)
    unaligned = np.ndarray(data.shape, buffer=bytearray(data.nbytes + 1), offset=1)
    unaligned[...] = data
    for array in (np.asfortranarray(data), data.astype("f4"), unaligned):
        grid["data"] = array
        assert gpt2w(grid, 46.75, 12.65, 365.75, 140) == pytest.approx(expected, rel=1e-6)


@needs_native
def test_padded_geoid_first_buffer_compatibility():
    grid = _grid(True)
    corners = np.pad(grid["data"][:2, :2], ((0, 0), (0, 0), (0, 2)))
    actual = _native.gpt2w_eval_cell(corners.ravel(), 0.25, 0.6, 123.5, 560)
    expected = gpt2w(grid, 47.75, 12.6, 123.5, 560)
    assert actual == pytest.approx(list(expected.values())[:7])


@needs_native
def test_kernel_validates_dimensions_weights_and_alignment():
    kernel = _native.gpt2w_surface
    args = (0, 1, 0, 1, 0.5, 0.5, 105.0, 150.0, True)
    for shape in ((0, 2, 42), (2, 0, 42), (1, 2, 42), (2, 2, 41), (2, 2, 0)):
        with pytest.raises(ValueError):
            kernel(np.zeros(shape), *args)
    data = np.zeros((2, 2, 42))
    for i, value in [(1, 2), (3, 2), (4, -0.2), (5, np.nan), (6, np.inf), (7, np.nan)]:
        wrong = list(args)
        wrong[i] = value
        with pytest.raises(ValueError):
            kernel(data, *wrong)
    with pytest.raises(ValueError):
        kernel(np.ndarray(data.shape, buffer=bytearray(data.nbytes + 1), offset=1), *args)
