"""Tests for the optional rinexpy-native C++ extension.

These tests are skipped if rinexpy-native is not installed (the
package is shipped as a separate wheel and intentionally optional).
"""

from __future__ import annotations

import os

import pytest

from rinexpy import _native
from rinexpy.obs3 import rinexobs3

from .conftest import fixture

pytest.importorskip("rinexpy_native")


def test_native_is_available():
    assert _native.is_available() is True


def test_native_env_var_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RINEXPY_USE_NATIVE", raising=False)
    assert _native.is_enabled() is False


def test_native_env_var_enables(monkeypatch):
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    assert _native.is_enabled() is True


def test_native_output_matches_python_small():
    """Native and pure-Python decoders agree on a small mixed-system file."""
    truth = rinexobs3(fixture("obs3.01gage.10o"), use_native=False)
    cpp = rinexobs3(fixture("obs3.01gage.10o"), use_native=True)
    assert truth.equals(cpp)


def test_native_output_matches_python_zip():
    """Same agreement on a zip-compressed multi-system file."""
    truth = rinexobs3(fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip"), use_native=False)
    cpp = rinexobs3(fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip"), use_native=True)
    assert truth.equals(cpp)


def test_native_with_indicators_matches():
    """Indicator columns match between native and pure-Python paths."""
    truth = rinexobs3(fixture("obs3.01gage.10o"), use_native=False, useindicators=True)
    cpp = rinexobs3(fixture("obs3.01gage.10o"), use_native=True, useindicators=True)
    assert truth.equals(cpp)


def test_native_explicit_kwarg_overrides_env(monkeypatch):
    """``use_native=False`` wins over ``RINEXPY_USE_NATIVE=1``."""
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    obs = rinexobs3(fixture("obs3.01gage.10o"), use_native=False)
    assert obs.attrs["rinextype"] == "obs"


def test_native_takes_precedence_over_jit():
    """When both are enabled, native wins (it's the faster path)."""
    a = rinexobs3(fixture("obs3.01gage.10o"), use_native=True, use_jit=True)
    b = rinexobs3(fixture("obs3.01gage.10o"), use_native=True, use_jit=False)
    assert a.equals(b)


def test_native_call_with_too_small_buffer_raises():
    """The C++ binding rejects buffers that are smaller than n_lines * n_obs * 16."""
    import numpy as np

    flat = np.zeros(10, dtype=np.uint8)
    # nanobind translates the C++ std::invalid_argument into ValueError.
    with pytest.raises(ValueError, match="too small"):
        _native.decode_obs_batch(flat, n_lines=2, n_obs=8)


def test_native_kernel_round_trip():
    """The C++ kernel and the pure-Python decoder produce equal output."""
    import numpy as np

    from rinexpy.obs3 import _decode_sv_line

    line = "  22227666.760 6  25342359.370 0 ".ljust(2 * 16)
    py = _decode_sv_line(line, n_obs=2)
    flat = np.frombuffer(line.encode("ascii"), dtype=np.uint8)
    cpp = _native.decode_obs_batch(flat, 1, 2).reshape(2, 3)
    np.testing.assert_allclose(py, cpp, equal_nan=True, rtol=0, atol=0)


# A safety net: the import-skip above gates everything else, so it's
# fine to leave RINEXPY_USE_NATIVE unset for the rest of the suite.
def teardown_module():
    os.environ.pop("RINEXPY_USE_NATIVE", None)


@pytest.mark.skipif(_native._decode_obs_values is None, reason="requires the new decimal parser")
def test_native_decimals_and_signed_zero_match_python():
    import numpy as np

    cases = [
        "  +1234567.890",
        "9999999999.999",
        "-999999999.999",
        "        -0.000",
        "       +.00001",
        "   123 456.789",
        "      12.3.456",
        "       123.45 ",
        "            42",
        "              ",
    ]
    raw = "".join(field + "06" for field in cases).encode()
    flat = np.frombuffer(raw, dtype=np.uint8)
    actual = _native.decode_obs_values(flat, 2, 5)
    expected = np.array(
        [
            [1234567.89, 9999999999.999, -999999999.999, -0.0, 0.00001],
            [np.nan, np.nan, 123.45, 42.0, np.nan],
        ]
    )
    np.testing.assert_array_equal(actual, expected)
    assert np.signbit(actual[0, 3])
    triples = _native.decode_obs_batch(flat, 2, 5)
    np.testing.assert_array_equal(triples[:, ::3], expected)
    np.testing.assert_array_equal(triples[:, 1::3], 0)
    np.testing.assert_array_equal(triples[:, 2::3], 6)


def test_native_value_only_wrapper_supports_previous_wheels(monkeypatch):
    import numpy as np

    monkeypatch.setattr(_native, "_decode_obs_values", None)
    values = _native.decode_obs_values(np.frombuffer(b"        11.12315", np.uint8), 1, 1)
    assert values.shape == (1, 1)
    assert values.item() == 11.123
    assert values.base is None


def test_native_rejects_short_value_buffer():
    import numpy as np

    with pytest.raises(ValueError, match="too small"):
        _native.decode_obs_values(np.zeros(15, np.uint8), 1, 1)


@pytest.mark.skipif(_native._decode_obs_values is None, reason="requires the new decimal parser")
def test_native_all_f14_3_widths_signs_and_indicators():
    """Check every sign position and a reproducible range of magnitudes."""
    import numpy as np

    rng = np.random.default_rng(1205)
    records = []
    for width in range(1, 11):
        for _ in range(25):
            integer = rng.integers(10 ** (width - 1), 10**width)
            fraction = rng.integers(0, 1000)
            for sign in ("", "+", "-") if width < 10 else ("",):
                text = f"{sign}{integer}.{fraction:03d}"
                flags = rng.integers(0, 100)
                records.append(f"{text:>14}{flags:02d}")
    records.extend(["          .12357", "         -.000 0", "        +0.000 6", "              48"])
    expected = np.array([float(raw[:14]) if raw[:14].strip() else np.nan for raw in records])
    # A slice with a one-byte offset exercises unaligned input buffers.
    raw = np.frombuffer(("X" + "".join(records)).encode(), dtype=np.uint8)[1:]
    for decoder in (_native.decode_obs_values, _native.decode_obs_batch):
        values = decoder(raw, len(records), 1)[:, 0]
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(np.signbit(values), np.signbit(expected))


@pytest.mark.skipif(_native._decode_obs_values is None, reason="requires the new decimal parser")
@pytest.mark.parametrize(
    "field",
    ["  + -   01.000", "  012 3456.789", "1234567890.0-0", "1234567890.0.0", "1234567890.#00"],
)
def test_native_damaged_columns_do_not_turn_into_digits(field):
    import numpy as np

    assert len(field) == 14
    raw = np.frombuffer((field + " 9").encode(), dtype=np.uint8)
    assert np.isnan(_native.decode_obs_values(raw, 1, 1).item())
