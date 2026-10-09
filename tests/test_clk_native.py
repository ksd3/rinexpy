"""Clock field parity with current, missing and older native wheels."""

import numpy as np
import pytest
import xarray as xr

from rinexpy import _native, clk

from .test_clk_records import _product, _row

needs_kernel = pytest.mark.skipif(
    _native.decode_clk_fields is None, reason="wheel lacks the CLK field decoder"
)


def _clock_fields(exponents):
    rng = np.random.default_rng(42)
    values = rng.integers(-9_999_999_999_999, 10_000_000_000_000, size=len(exponents)) / 1e12
    values[:4] = [-0.0, 0.0, -9.999999999999, 1.000000000001]
    return np.asarray(
        [
            f"{v:15.12f}{'EeDd'[i % 4]}{e:+03d}"
            for i, (v, e) in enumerate(zip(values, exponents, strict=True))
        ],
        dtype="S19",
    )


@needs_kernel
def test_native_clock_fields_use_exact_scaling_on_unaligned_strided_rows():
    fields = _clock_fields(np.tile(np.arange(-10, 35), 512))
    raw = np.ndarray(
        (len(fields), 19), "u1", buffer=bytearray(23 * len(fields)), offset=3, strides=(23, 1)
    )
    raw[:] = fields.view("u1").reshape(-1, 19)
    raw[1, 0] = ord("+")
    raw.setflags(write=False)
    result = _native.decode_clk_fields(raw)
    expected = np.array([float(v.upper().replace(b"D", b"E")) for v in fields])
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(np.signbit(result), np.signbit(expected))


@needs_kernel
def test_uncommon_exponents_and_formats_retry_only_affected_values(monkeypatch):
    exponents = np.arange(-99, 100)
    fields = _clock_fields(exponents)
    raw = fields.view("u1").reshape(-1, 19)
    values = _native.decode_clk_fields(raw)
    outside = (exponents < -10) | (exponents > 34)
    np.testing.assert_array_equal(np.isnan(values), outside)
    fields[100] = b"1.5d-10"
    retry = []
    portable = clk._portable_clock_numbers

    def capture(data):
        retry.append(data.size)
        return portable(data)

    monkeypatch.setattr(clk, "_portable_clock_numbers", capture)
    actual = clk._clock_numbers(fields)
    assert retry == [np.count_nonzero(outside) + 1]
    expected = portable(fields)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


@needs_kernel
def test_damaged_clock_fields_are_never_parsed_as_prefixes():
    raw = np.frombuffer(b"-0.412300190027E-03" * 19, "u1").copy().reshape(19, 19)
    np.fill_diagonal(raw, ord("!"))
    assert np.isnan(_native.decode_clk_fields(raw)).all()
    with pytest.raises(ValueError):
        clk._clock_numbers(raw.view("S19").ravel())


@needs_kernel
def test_native_clock_rejects_wrong_types_and_strides():
    raw = np.zeros((7, 19), dtype="u1")
    for value in [raw[:, 1:], raw[:, ::-1], raw[::-1], np.broadcast_to(raw[0], raw.shape)]:
        with pytest.raises(ValueError, match="19 contiguous bytes"):
            _native.decode_clk_fields(value)
    for value in [raw.astype("f8"), raw.ravel()]:
        with pytest.raises(TypeError):
            _native.decode_clk_fields(value)
    assert _native.decode_clk_fields(raw[:0]).shape == (0,)


@pytest.mark.parametrize("legacy", [False, True])
def test_clock_products_remain_identical_with_an_older_wheel(monkeypatch, legacy):
    body = "".join(
        _row(
            f"G{i:02d}",
            second,
            i * -2.451213672108e-7,
            legacy=legacy,
            exponent="D" if i % 3 else "e",
            sigma=i * 1.1e-14,
        )
        for second in (0, 10, 20)
        for i in range(1, 33)
    )
    body += _row("ABMF", 0, -1.5e-9, kind="AR", legacy=legacy)
    body += _row("G01", 20, -0.0, legacy=legacy)
    actual = clk.load_clk(_product(body), include_auxiliary=True)
    monkeypatch.setattr(_native, "decode_clk_fields", None)
    fallback = clk.load_clk(_product(body), include_auxiliary=True)
    xr.testing.assert_identical(actual, fallback)
    assert np.signbit(actual.bias.sel(sv="G01").values[-1])
