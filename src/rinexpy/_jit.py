"""Optional numba-jitted hot-path replacements.

The fixed-width observation decoders operate on batches from both
RINEX 2 and RINEX 3/4. Importing this module works without numba.

The fast path is **off by default**. Opt in either by passing
``rinexobs3(..., use_jit=True)`` or by setting the environment variable
``RINEXPY_USE_JIT=1``.
"""

from __future__ import annotations

import os

import numpy as np

try:
    from numba import njit

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    njit = None  # type: ignore[assignment]


def is_available() -> bool:
    """Return ``True`` if numba is importable in this Python."""
    return _HAVE_NUMBA


def is_enabled() -> bool:
    """Return ``True`` if the JIT path should be used.

    Looks at the ``RINEXPY_USE_JIT`` env var: ``"1"``, ``"true"``, ``"yes"``
    enable, anything else disables. Defaults to disabled.
    """
    if not _HAVE_NUMBA:
        return False
    return os.environ.get("RINEXPY_USE_JIT", "").lower() in {"1", "true", "yes"}


if _HAVE_NUMBA:

    @njit(cache=True)
    def _decimal(buf: np.ndarray, start: int) -> float:
        """Tolerate trailing spaces, integers and fields of unusual precision."""
        i = start
        end = start + 14
        while i < end and buf[i] in (32, 9):
            i += 1
        if i == end:
            return np.nan
        negative = buf[i] == 45
        if negative or buf[i] == 43:
            i += 1
        magnitude = 0
        scale = 1
        point = False
        digit = False
        while i < end:
            c = buf[i]
            if 48 <= c <= 57:
                digit = True
                magnitude = magnitude * 10 + (c - 48)
                if point:
                    scale *= 10
            elif c == 46 and not point:
                point = True
            else:
                break
            i += 1
        while i < end and buf[i] in (32, 9):
            i += 1
        if i < end or not digit:
            return np.nan
        value = magnitude / scale
        return -value if negative else value

    @njit(cache=True)
    def _value(buf: np.ndarray, start: int) -> float:
        """Parse a standard F14.3 observation exactly until the final division."""
        if buf[start + 10] != 46:
            for k in range(14):
                if buf[start + k] != 32:
                    return _decimal(buf, start)
            return np.nan
        i = start
        while buf[i] == 32:
            i += 1
        negative = buf[i] == 45
        if negative or buf[i] == 43:
            i += 1
        magnitude = 0
        while i < start + 10:
            c = buf[i]
            if not 48 <= c <= 57:
                return _decimal(buf, start)
            magnitude = magnitude * 10 + (c - 48)
            i += 1
        for k in range(11, 14):
            c = buf[start + k]
            if not 48 <= c <= 57:
                return _decimal(buf, start)
            magnitude = magnitude * 10 + (c - 48)
        value = magnitude / 1000.0
        return -value if negative else value

    @njit(cache=True)
    def _decode_one_cell(buf: np.ndarray, start: int, out: np.ndarray, row: int, col: int) -> None:
        """Write one value and both indicators, leaving no uninitialized cells."""
        out[row, col * 3] = _value(buf, start)
        lli = buf[start + 14]
        ssi = buf[start + 15]
        out[row, col * 3 + 1] = lli - 48 if 48 <= lli <= 57 else np.nan
        out[row, col * 3 + 2] = ssi - 48 if 48 <= ssi <= 57 else np.nan

    @njit(cache=True)
    def decode_obs_block(bufs: list[np.ndarray], n_obs: int, n_sv: int) -> np.ndarray:
        """Decode an SV's worth of fixed-width cells into a (n_sv, n_obs*3) array.

        Parameters
        ----------
        bufs:
            One ``np.uint8`` buffer per SV, each padded to ``n_obs * 16``
            bytes long.
        n_obs:
            Number of measurement types per SV (the OBS3 ``Fmax``).
        n_sv:
            Number of SVs in this epoch (== ``len(bufs)``).

        Returns
        -------
        np.ndarray
            ``(n_sv, n_obs * 3)`` float64 array; NaN for blank cells. The
            three columns per measurement are (value, LLI, SSI).
        """
        if n_obs < 0 or n_sv < 0 or len(bufs) != n_sv:
            raise ValueError("inconsistent observation dimensions")
        for buf in bufs:
            if n_obs > buf.size // 16:
                raise ValueError("observation buffer too small")
        out = np.empty((n_sv, n_obs * 3), dtype=np.float64)
        for s in range(n_sv):
            buf = bufs[s]
            for k in range(n_obs):
                _decode_one_cell(buf, k * 16, out, s, k)
        return out

    @njit(cache=True)
    def _check_buffer(size: int, n_lines: int, n_obs: int) -> None:
        if n_obs < 0 or n_lines < 0 or (n_lines and n_obs > size // 16 // n_lines):
            raise ValueError("observation buffer too small")

    @njit(cache=True, nogil=True)
    def decode_obs_batch(flat: np.ndarray, n_lines: int, n_obs: int) -> np.ndarray:
        """Decode N concatenated rows to (n_lines, n_obs * 3) value/LLI/SSI triples."""
        _check_buffer(flat.size, n_lines, n_obs)
        out = np.empty((n_lines, n_obs * 3), dtype=np.float64)
        for s in range(n_lines):
            base = s * n_obs * 16
            for k in range(n_obs):
                _decode_one_cell(flat, base + k * 16, out, s, k)
        return out

    @njit(cache=True, nogil=True)
    def decode_obs_values(flat: np.ndarray, n_lines: int, n_obs: int) -> np.ndarray:
        """Decode N concatenated rows to (n_lines, n_obs) observation values."""
        _check_buffer(flat.size, n_lines, n_obs)
        out = np.empty((n_lines, n_obs), dtype=np.float64)
        for s in range(n_lines):
            base = s * n_obs * 16
            for k in range(n_obs):
                out[s, k] = _value(flat, base + k * 16)
        return out
else:  # pragma: no cover

    def decode_obs_block(*args, **kwargs):
        raise ImportError("numba is not installed; install with `uv add 'rinexpy[jit]'`")

    def decode_obs_batch(*args, **kwargs):
        raise ImportError("numba is not installed; install with `uv add 'rinexpy[jit]'`")

    decode_obs_values = decode_obs_batch


__all__ = [
    "decode_obs_batch",
    "decode_obs_block",
    "decode_obs_values",
    "is_available",
    "is_enabled",
]
