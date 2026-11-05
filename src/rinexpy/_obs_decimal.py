"""Portable fixed-width F14.3 conversion for RINEX 2, 3 and 4 observations."""

from __future__ import annotations

from functools import cache

import numpy as np

_DECIMAL = b"0123456789+-. \t"
_BLANK = b" " * 14


def _decimal_fields(fields: np.ndarray) -> np.ndarray:
    """Handle short batches, unusual precision, integers and damaged fields."""
    text = fields.tobytes()
    # NumPy and float also accept exponents, underscores and infinities.
    # Restrict both to the same decimal alphabet as the native/JIT readers.
    if not text.translate(None, _DECIMAL):
        values = fields.copy()
        values[values == _BLANK] = b"nan"
        try:
            return values.astype(np.float64)
        except ValueError:
            pass
    out = np.full(fields.size, np.nan)
    for i in range(fields.size):
        field = text[14 * i : 14 * (i + 1)]
        if field != _BLANK and not field.translate(None, _DECIMAL):
            try:
                out[i] = float(field)
            except ValueError:
                pass
    return out.reshape(fields.shape)


# Add seven contributions, one per byte pair. This fits in one uint64
# per measurement even if all five integer pairs contain a sign.
#   bits  0..43  magnitude in thousandths (at most 10**13 - 1)
#        44..48  nonblank integer pairs 0..4
#        49..52  pairs 1..4 beginning with a digit
#        53..55  minus sign count
#        56..58  recognized pairs, including blanks
#        59..60  recognized fractional pairs ".d" and "dd"
_NONBLANK = 1 << 44
_DIGITS = 1 << 49
_MINUS = 1 << 53
_VALID = 1 << 56
_FRACTION = 1 << 59


def _code(pair: str) -> int:
    return int.from_bytes(pair.encode("ascii"), "little")


@cache
def _pairs() -> np.ndarray:
    """Build only on the first substantial portable text batch."""
    table = np.zeros((7, 1 << 16), dtype=np.uint64)
    table[:, _code("  ")] = _VALID
    for col in range(5):
        weight = 10 ** (11 - 2 * col)
        active = _VALID + (_NONBLANK << col)
        digits = (_DIGITS << (col - 1)) if col else 0
        for i in range(100):
            table[col, _code(f"{i:02d}")] = active + digits + weight * i
        for prefix in (" ", "+", "-"):
            signed = active + (_MINUS if prefix == "-" else 0)
            if prefix != " ":
                table[col, _code(" " + prefix)] = signed
            for i in range(10):
                table[col, _code(prefix + str(i))] = signed + weight * i
    for i in range(10):
        table[5, _code(f".{i}")] = _VALID + _FRACTION + 100 * i
    for i in range(100):
        table[6, _code(f"{i:02d}")] = _VALID + _FRACTION + i
    return table


def numbers(cells: np.ndarray) -> np.ndarray:
    """Decode the first 14 bytes of each 16-byte observation cell."""
    if cells.size < 256:
        # Setting up the vector operations costs more than a few short lines.
        return _decimal_fields(cells["value"])

    pairs = np.ascontiguousarray(cells).view("<u2").reshape(-1, 8)
    table = _pairs()
    packed = table[0, pairs[:, 0]]
    for i in range(1, 7):  # pair 7 holds the two signal indicators
        packed += table[i, pairs[:, i]]

    # Once a nonblank integer pair occurs, its successor must start with
    # a digit. Align the four boundaries to catch internal spaces and signs.
    bad_prefix = (packed & ~(packed >> 5) & (0b1111 * _NONBLANK)) != 0
    standard = (packed >> 56) == ((7 * _VALID + 2 * _FRACTION) >> 56)
    blank = packed == 7 * _VALID
    # Exact integer arithmetic until this division also preserves -0.000.
    out = (packed & (_NONBLANK - 1)) / np.where(packed & _MINUS, -1000.0, 1000.0)
    out[blank] = np.nan
    other = (bad_prefix | ~standard) & ~blank
    if other.any():
        # One damaged measurement should only slow down its own conversion.
        out[other] = _decimal_fields(cells["value"].reshape(-1)[other])
    return out.reshape(cells.shape)
