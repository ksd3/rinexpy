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
    monkeypatch.setattr(_native, "scan_clk_rows", None)
    fallback = clk.load_clk(_product(body), include_auxiliary=True)
    xr.testing.assert_identical(actual, fallback)
    assert np.signbit(actual.bias.sel(sv="G01").values[-1])


needs_scan = pytest.mark.skipif(
    _native.scan_clk_rows is None, reason="wheel lacks the CLK row validator"
)


@needs_scan
@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("short", [True, False])
def test_native_clock_primary_rows_work_with_padding_and_unaligned_views(legacy, short):
    text = [
        _row("G01", 0, -1e-4, legacy=legacy),
        _row("ABCD", 0, 1e-6, legacy=legacy, kind="AR"),
        _row("ABCD", 0, 1e-6, legacy=legacy, kind="DR"),
        _row("ABCD", 0, -1e-6, legacy=legacy, kind="CR"),
        _row("E02", 5, 1e-4, legacy=legacy),
    ]
    if short:
        text = [line.rstrip() + "\n" for line in text]
    data = np.frombuffer("".join(text).encode(), "u1").reshape(len(text), -1)
    stride = data.shape[1] + 3
    raw = np.ndarray(data.shape, "u1", buffer=bytearray(5 * stride), offset=1, strides=(stride, 1))
    raw[:] = data
    raw.setflags(write=False)
    start = 8 if legacy else 13
    mask = _native.scan_clk_rows(raw, start)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [True, False, False, False, True])
    assert _native.scan_clk_rows(raw[:0], start).shape == (0,)


@needs_scan
def test_native_clock_primary_rows_validate_width_and_strides():
    raw = np.frombuffer((_row("G01", 0, 1e-4) * 3).encode(), "u1").reshape(3, -1)
    for array in [raw[:, :-40], raw[::-1], raw[:, ::-1], np.broadcast_to(raw[0], raw.shape)]:
        with pytest.raises(ValueError):
            _native.scan_clk_rows(array, 13)
    for start in [0, 9, 40, 2**63]:
        with pytest.raises((ValueError, TypeError)):
            _native.scan_clk_rows(raw, start)
    for array in [raw.astype("i4"), raw.ravel()]:
        with pytest.raises(TypeError):
            _native.scan_clk_rows(array, 13)


@needs_scan
def test_native_clock_primary_rows_reject_misalignment_and_shifted_fields():
    raw = np.frombuffer((_row("G01", 0, 1e-4) * 3).encode(), "u1").reshape(3, -1)
    for offset, byte in {
        0: "X",
        1: "X",
        2: "!",
        3: " ",
        4: " ",
        5: " ",
        6: "A",
        12: "A",
        39: "1",
        40: "1",
        41: "3",
        44: "1",
        64: "1",
        72: "\n",
        -1: " ",
    }.items():
        bad = raw.copy()
        bad[1, offset] = ord(byte)
        with pytest.raises(ValueError, match="irregular CLK"):
            _native.scan_clk_rows(bad, 13)


def test_clock_row_validator_fallback_ignores_unrelated_bad_records(monkeypatch):
    body = _row("G03", 0, 1e-4) + _row("ABMF", 5, 4e-8, kind="AR")
    body += _row("BRUX", 5, 3e-7, kind="DR")
    body += _row("G12", 5, -2e-4)
    expected = clk.load_clk(_product(body), use="G")
    assert expected.attrs["stations"] == ["ABMF"]
    stations = clk.load_receiver_clocks(_product(body))
    assert stations.attrs["stations"] == ["ABMF", "BRUX"]
    calls = []

    def decline(raw, start):
        calls.append((raw.shape, start))
        raise ValueError("irregular CLK rows")

    monkeypatch.setattr(_native, "scan_clk_rows", decline)
    xr.testing.assert_identical(expected, clk.load_clk(_product(body), use="G"))
    xr.testing.assert_identical(stations, clk.load_receiver_clocks(_product(body)))
    assert calls == [((4, 96), 13)] * 2
