"""Optional numba-jitted hot-path replacements.

The fixed-width observation decoders operate on batches from both
RINEX 2 and RINEX 3/4. Importing this module works without numba.

The fast path is **off by default**. Opt in either by passing
``rinexobs3(..., use_jit=True)`` or by setting the environment variable
``RINEXPY_USE_JIT=1``.
"""

from __future__ import annotations

import os
from functools import cache
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._jit_kernels import decode_obs_batch, decode_obs_block, decode_obs_values


@cache
def _kernels() -> ModuleType | None:
    # Importing numba also initializes LLVM. Keep both out of ordinary
    # reads, including reads that explicitly select the native decoder.
    try:
        from . import _jit_kernels
    except ImportError:
        return None
    return _jit_kernels


def is_available() -> bool:
    """Return true if the optional JIT decoders can be loaded."""
    return _kernels() is not None


def is_enabled() -> bool:
    """Return true when RINEXPY_USE_JIT opts in and numba is available."""
    requested = os.environ.get("RINEXPY_USE_JIT", "").lower() in {"1", "true", "yes"}
    return requested and is_available()


def _unavailable(*args, **kwargs):
    raise ImportError("numba is not installed. Install with `uv add 'rinexpy[jit]'`")


def __getattr__(name: str):
    """Expose the original compiled dispatchers, preserving their signatures."""
    if name not in {"decode_obs_batch", "decode_obs_block", "decode_obs_values"}:
        raise AttributeError(name)
    function = getattr(_kernels(), name, _unavailable)
    globals()[name] = function
    return function


__all__ = [
    "decode_obs_batch",
    "decode_obs_block",
    "decode_obs_values",
    "is_available",
    "is_enabled",
]
