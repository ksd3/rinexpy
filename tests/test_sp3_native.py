"""Parity of SP3 fixed-field decoding with and without the optional wheel."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import _native
from rinexpy.sp3 import load_sp3

from .conftest import fixture

needs_kernel = pytest.mark.skipif(
    _native.decode_sp3_fields is None, reason="wheel lacks the SP3 field decoder"
)


@needs_kernel
def test_native_orbit_numbers_are_exact_for_unaligned_read_only_rows():
    rng = np.random.default_rng(41)
    numbers = rng.integers(-999_999_999_999, 9_999_999_999_999, size=4096 * 4) / 1e6
    numbers[:8] = [-0.0, 0.0, -0.000001, 999999.999999, 1.002499, -8712.665001, -1.0, 0.5]
    fields = np.asarray([f"{value:14.6f}" for value in numbers], dtype="S14").reshape(-1, 4)
    backing = bytearray(3 + 61 * len(fields))
    raw = np.ndarray((len(fields), 56), "u1", buffer=backing, offset=3, strides=(61, 1))
    raw[:] = fields.view("u1")
    raw.setflags(write=False)
    decoded = _native.decode_sp3_fields(raw)
    expected = fields.astype(float)
    assert decoded.dtype == np.float64
    np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(np.signbit(decoded), np.signbit(expected))


@needs_kernel
def test_native_sparse_markers_and_empty_products():
    fields = np.array([b" " * 14, b"nan", b"", b"     +0.000000"], dtype="S14").view("u1")
    values = _native.decode_sp3_fields(fields.reshape(1, -1))
    np.testing.assert_array_equal(values, [[np.nan, np.nan, np.nan, 0]])
    assert _native.decode_sp3_fields(np.empty((0, 56), "u1")).shape == (0, 4)


@needs_kernel
def test_native_orbit_rejects_bad_shapes_and_strides():
    raw = np.zeros((8, 56), "u1")
    for value in [raw[:, :-1], raw[::-1], raw[:, ::-1], np.broadcast_to(raw[0], raw.shape)]:
        with pytest.raises(ValueError, match="56 contiguous bytes"):
            _native.decode_sp3_fields(value)
    for value in [raw.astype("i2"), raw.ravel()]:
        with pytest.raises(TypeError):
            _native.decode_sp3_fields(value)


@needs_kernel
@pytest.mark.parametrize("offset", [0, 6, 7, 8, 13, 14, 27, 42, 55])
def test_native_orbit_rejects_malformed_cells(offset):
    data = np.frombuffer(b"   1234.123456" * 4, dtype="u1").copy()
    data[offset] = ord("!")
    with pytest.raises(ValueError, match=r"F14\.6"):
        _native.decode_sp3_fields(data.reshape(1, -1))


@pytest.mark.parametrize("sample", ["example2.sp3a", "igs19362.sp3c", "minimal.sp3d"])
def test_sp3_old_wheel_fallback_has_identical_orbits_and_flags(sample, monkeypatch):
    path = fixture(sample)
    options = {"include_flags": True, "mask_missing": True, "include_accuracy": True}
    actual = load_sp3(path, **options)
    monkeypatch.setattr(_native, "decode_sp3_fields", None)
    xr.testing.assert_identical(actual, load_sp3(path, **options))


def test_orbit_decoder_fallback_accepts_legal_numbers_and_reports_damage(monkeypatch):
    calls = []

    def decline(fields):
        calls.append(fields.shape)
        raise ValueError("unsupported numeric format")

    monkeypatch.setattr(_native, "decode_sp3_fields", decline)
    text = fixture("minimal.sp3c").read_text()
    row = next(line for line in text.splitlines() if line.startswith("PG01"))
    replaced = text.replace(row, row[:4] + f"{9950.75:14.6e}" + row[18:])
    assert load_sp3(StringIO(replaced)).position[0, 0, 0].item() == 9950.75
    assert calls == [(32, 56)]
    with pytest.raises(ValueError, match="float"):
        load_sp3(StringIO(text.replace(row, row[:4] + "!" + row[5:])))
