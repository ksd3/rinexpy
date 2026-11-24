"""Shared, bounds-checked extraction of packed GNSS navigation fields."""

from __future__ import annotations

from . import _native


class TruncatedField(IndexError):
    """A declared navigation field crosses the end of its payload."""


def read_bits(buf: bytes, start_bit: int, n_bits: int, *, signed: bool = False) -> int:
    """Read ``n_bits`` from ``buf`` starting at bit ``start_bit`` (MSB-first).

    Read only the affected bytes, including a possible ninth byte for an
    unaligned 64-bit field. A truncated field must not turn into a valid zero.
    """
    end = start_bit + n_bits
    if start_bit < 0 or n_bits < 1 or end > len(buf) * 8:
        raise TruncatedField("navigation bit field outside payload")
    if n_bits == 1 and not signed:
        return (buf[start_bit >> 3] >> (7 - (start_bit & 7))) & 1
    if _native.have_read_bits() and n_bits <= 64:
        return _native.read_bits(bytes(buf), start_bit, n_bits, signed)
    first, stop = start_bit >> 3, (end + 7) >> 3
    raw = buf[first] if stop == first + 1 else int.from_bytes(buf[first:stop], "big")
    value = (raw >> (-end & 7)) & ((1 << n_bits) - 1)
    if signed and value & (1 << (n_bits - 1)):
        value -= 1 << n_bits
    return value
