"""Tests for the optional numba-jitted decoder path.

The JIT path is opt-in (``rinexobs3(..., use_jit=True)`` or
``RINEXPY_USE_JIT=1``). These tests verify that:

1. The output is bit-identical to the pure-Python decoder.
2. The opt-in is respected (env var, kwarg).
3. ``is_available()`` returns the actual import status.
"""

from __future__ import annotations

import pytest

from rinexpy import _jit
from rinexpy.obs3 import rinexobs3

from .conftest import fixture

pytest.importorskip("numba")


def test_jit_is_available():
    assert _jit.is_available() is True


def test_jit_env_var_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RINEXPY_USE_JIT", raising=False)
    assert _jit.is_enabled() is False


def test_jit_env_var_enables(monkeypatch):
    monkeypatch.setenv("RINEXPY_USE_JIT", "1")
    assert _jit.is_enabled() is True


def test_jit_output_matches_python_small():
    """JIT and Python decoders agree on a small mixed-system file."""
    truth = rinexobs3(fixture("obs3.01gage.10o"), use_jit=False)
    jit = rinexobs3(fixture("obs3.01gage.10o"), use_jit=True)
    assert truth.equals(jit)


def test_jit_output_matches_python_zip():
    """Same agreement on a real-world zip-compressed multi-system file."""
    truth = rinexobs3(fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip"), use_jit=False)
    jit = rinexobs3(fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip"), use_jit=True)
    assert truth.equals(jit)


def test_jit_with_indicators_matches():
    """LLI/SSI indicator columns match between JIT and Python paths."""
    truth = rinexobs3(fixture("obs3.01gage.10o"), use_jit=False, useindicators=True)
    jit = rinexobs3(fixture("obs3.01gage.10o"), use_jit=True, useindicators=True)
    assert truth.equals(jit)


def test_jit_explicit_kwarg_overrides_env(monkeypatch):
    """``use_jit=False`` wins over ``RINEXPY_USE_JIT=1``."""
    monkeypatch.setenv("RINEXPY_USE_JIT", "1")
    obs = rinexobs3(fixture("obs3.01gage.10o"), use_jit=False)
    assert obs.attrs["rinextype"] == "obs"


def test_jit_blank_and_malformed_cells_are_not_partially_parsed():
    import numpy as np

    fields = [
        "1234567890.987",
        "        -0.000",
        "          .001",
        "       +.12345",
        "      1a23.456",
        "      1 23.456",
        "        12..34",
        "              ",
    ]
    flat = np.frombuffer("".join(value + "09" for value in fields).encode(), np.uint8)
    expected = np.array([[1234567890.987, -0.0, 0.001, 0.12345], [np.nan, np.nan, np.nan, np.nan]])
    values = _jit.decode_obs_values(flat, 2, 4)
    np.testing.assert_array_equal(values, expected)
    assert np.signbit(values[0, 1])
    triples = _jit.decode_obs_batch(flat, 2, 4)
    np.testing.assert_array_equal(triples[:, ::3], expected)
    np.testing.assert_array_equal(triples[:, 1::3], 0)
    np.testing.assert_array_equal(triples[:, 2::3], 9)


@pytest.mark.parametrize("decoder", [_jit.decode_obs_values, _jit.decode_obs_batch])
def test_jit_validates_observation_dimensions(decoder):
    import numpy as np

    with pytest.raises(ValueError, match="buffer too small"):
        decoder(np.zeros(15, np.uint8), 1, 1)
