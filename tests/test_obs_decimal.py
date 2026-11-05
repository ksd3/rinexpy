"""Independently exercise both NumPy paths for fixed-width observation cells."""

from __future__ import annotations

import re

import numpy as np
import pytest

from rinexpy import _native, _obs, _obs_decimal


def _reference(field: bytes) -> float:
    if re.fullmatch(rb"[ \t]*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[ \t]*", field):
        return float(field)
    return np.nan


def _compare(records: list[bytes], columns: int = 1) -> None:
    assert all(len(r) == 16 for r in records)
    # Include an odd byte offset for the integer-pair view.
    flat = np.frombuffer(b"x" + b"".join(records), dtype=np.uint8, offset=1)
    cells = flat.view(_obs._CELL).reshape(-1, columns)
    expected = np.array([_reference(r[:14]) for r in records]).reshape(cells.shape)
    actual = _obs_decimal.numbers(cells)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
    if _native._decode_obs_values is not None:
        compiled = _native.decode_obs_values(flat, *cells.shape)
        np.testing.assert_array_equal(actual, compiled)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(compiled))


@pytest.mark.parametrize("repeat", [1, 64])
def test_irregular_precision_blanks_and_non_decimal_damage(repeat):
    cases = [
        b"",
        b"\t",
        b"00000000000000",
        b"99999999999999",
        b"9999999999.999",
        b"-999999999.999",
        b"+.000",
        b"-.000",
        b"-0.000",
        b"-.000000000001",
        b"\t+1234.5678 ",
        b"123.",
        b"+.",
        b"--.000",
        b"-  0.000",
        b"1234 5.678",
        b"1_000.000",
        b"1e3",
        b"-inf",
        b"1\x00",
        b"9.01\x00  ",
        b"1\x0b",
        b"\x0c+9",
        b"\xff000.123",
    ]
    _compare([field.rjust(14) + b"05" for field in cases] * repeat, columns=6)


def test_mutating_each_byte_including_indicator_positions():
    records = []
    for template in (b"      -123.45607", b"0123456789.01234", b" " * 16):
        for position in range(16):
            for byte in range(256):
                records.append(template[:position] + bytes([byte]) + template[position + 1 :])
    _compare(records, columns=16)


def test_each_prefix_width_and_random_indicator_bytes():
    rng = np.random.default_rng(1216)
    records = []
    for width in range(11):
        for _ in range(100):
            digits = str(rng.integers(0, 10**width)).zfill(width) if width else ""
            fraction = rng.integers(0, 1000)
            for sign in ("-", "+", "") if width < 10 else ("",):
                number = f"{sign}{digits}.{fraction:03d}".rjust(14)
                records.append(number.encode() + rng.bytes(2))
    _compare(records, columns=10)


def test_only_irregular_cells_are_retried_in_a_large_batch(monkeypatch):
    raw = b"      -123.45609" * 4096 + b"            42  " + b" " * 16
    cells = np.frombuffer(raw, dtype=_obs._CELL).reshape(2, -1)
    decimal = _obs_decimal._decimal_fields
    retried = []

    def trace(fields):
        retried.extend(fields)
        return decimal(fields)

    monkeypatch.setattr(_obs_decimal, "_decimal_fields", trace)
    result = _obs_decimal.numbers(cells[:, ::-1])
    assert retried == [b"            42"]
    assert np.isnan(result[1, 0])
    assert result[1, 1] == 42
    np.testing.assert_array_equal(result[:, 2:], -123.456)
