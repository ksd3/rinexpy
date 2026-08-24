"""Compare the native F14.3 writer with Python's exact decimal conversion."""

from io import StringIO

import numpy as np
import pytest

import rinexpy as rp
from rinexpy import _native

from .conftest import fixture
from .test_observation_scales import _obs3

pytestmark = pytest.mark.skipif(
    _native.format_obs_rows is None, reason="wheel lacks native observation formatting"
)


def test_rounding_across_all_exponents_and_on_both_sides_of_decimal_ties():
    rng = np.random.default_rng(771)
    # The closest double to k + 0.0005 can lie on either side of the
    # decimal midpoint. Multiplying by 1000 and rounding once more loses
    # the distinction. Also test exact ties with representable fractions.
    midway = rng.integers(-999_999_999_998, 9_999_999_999_998, 8192) / 1000 + 0.0005
    ties = np.arange(-512, 512)[:, None] + np.array([0.0625, 0.1875, 0.8125, 0.9375])
    boundaries = np.concatenate([midway, ties.ravel(), [0.0005, -0.0005, 9.9995, -99.9995]])
    values = np.concatenate(
        [
            [np.nan, -np.nan, -0.0, 0.0, -999_999_999.999, 9_999_999_999.999],
            np.exp2(np.arange(-1074.0, 34.0)),
            -np.exp2(np.arange(-1074.0, 30.0)),
            np.nextafter(boundaries, -np.inf),
            boundaries,
            np.nextafter(boundaries, np.inf),
        ]
    )
    expected = "".join(" " * 16 if np.isnan(v) else f"{v:14.3f}  " for v in values.tolist())
    assert len(expected) == values.size * 16
    values.flags.writeable = False
    assert _native.format_obs_rows(values[:, None]) == expected


def test_flags_and_missing_cells_match_the_fixed_width_contract():
    rng = np.random.default_rng(845)
    values = rng.uniform(-22e6, 120e6, (101, 31))
    values[::3, ::2] = np.nan
    flags = rng.choice(np.frombuffer(b" 0123456789", dtype=np.uint8), (*values.shape, 2))
    flags.flags.writeable = False
    actual = _native.format_obs_rows(values, flags)
    expected = "".join(
        (" " * 14 if np.isnan(v) else f"{v:14.3f}") + pair.tobytes().decode("ascii")
        for v, pair in zip(values.flat, flags.reshape(-1, 2), strict=True)
    )
    assert actual == expected
    decoded = _native.decode_obs_batch(
        np.frombuffer(actual.encode("ascii"), dtype=np.uint8), *values.shape
    )
    np.testing.assert_allclose(decoded[:, ::3], values, rtol=0, atol=0.0005)


@pytest.mark.parametrize("number", [1e10, -1e9, 1e308, np.inf, -np.inf])
def test_no_truncation_or_wrap_for_overflowing_fields(number):
    with pytest.raises(ValueError, match="field width"):
        _native.format_obs_rows(np.array([[number]]))


def test_rounding_carry_across_width_limit():
    for threshold in (9_999_999_999.9995, -999_999_999.9995):
        for value in (
            np.nextafter(threshold, 0),
            threshold,
            np.nextafter(threshold, 2 * threshold),
        ):
            expected = f"{value:14.3f}  "
            if len(expected) > 16:
                with pytest.raises(ValueError, match="field width"):
                    _native.format_obs_rows(np.array([[value]]))
            else:
                assert _native.format_obs_rows(np.array([[value]])) == expected


def test_shape_and_indicator_checks_precede_direct_native_access():
    assert _native.format_obs_rows(np.empty((0, 7))) == ""
    assert _native.format_obs_rows(np.empty((3, 0))) == ""
    values = np.zeros((3, 5))
    for shape in [(3, 4, 2), (1, 5, 2), (3, 5, 1), (3, 5, 3)]:
        with pytest.raises(ValueError, match="shape"):
            _native.format_obs_rows(values, np.zeros(shape, dtype=np.uint8))
    for value in [0, 10, 47, 58, 255]:
        flags = np.full((3, 5, 2), 32, dtype=np.uint8)
        flags[-1, -1, 1] = value
        with pytest.raises(ValueError, match="ASCII"):
            _native.format_obs_rows(values, flags)
    for bad in (values.flatten(), values.astype("f4"), values[:, ::2]):
        with pytest.raises(TypeError):
            _native.format_obs_rows(bad)


@pytest.mark.parametrize("indicators", [False, True])
@pytest.mark.parametrize(
    "source", ["york0440.15d", "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz", None]
)
def test_identical_rinex_output_across_backends(tmp_path, monkeypatch, source, indicators):
    path = fixture(source) if source else StringIO(_obs3("4.02"))
    ds = rp.load(path, useindicators=indicators).isel(time=slice(0, 200))
    native = rp.to_rinex_obs(ds, tmp_path / "fast.rnx")
    monkeypatch.setattr(_native, "format_obs_rows", None)
    reference = rp.to_rinex_obs(ds, tmp_path / "python.rnx")
    assert native.read_bytes() == reference.read_bytes()
