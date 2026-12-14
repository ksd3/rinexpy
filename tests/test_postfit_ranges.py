"""Verify single-epoch range fits independently of the chosen solver."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.positioning import ppp_solve_code_only, spp_solve

_C = 299_792_458.0
_RX = np.array([4_846_664.918, -370_195.2, 4_116_929.526])
_SV = 1e6 * np.array(
    [
        [20, 10, 15],
        [-20, 10, 15],
        [0, 20, 20],
        [0, -20, 10],
        [15, 0, 17],
        [-15, -10, 18],
        [10, -15, 16],
    ]
)
_CLOCK = 3e-6
_PR = np.linalg.norm(_SV - _RX, axis=1) + _C * _CLOCK


@pytest.fixture(params=["numpy", "native"], autouse=True)
def solver(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(_native, "_spp_solve_native", None)
    elif not _native.have_spp_solve():
        pytest.skip("post-fit native solver unavailable")


def test_exact_position_with_unknown_clock():
    sol = spp_solve(_SV, _PR, initial_guess=_RX, max_iter=1)
    np.testing.assert_allclose(sol["position"], _RX, rtol=0, atol=1e-7)
    assert sol["clock_bias"] == pytest.approx(_CLOCK, abs=1e-13)
    np.testing.assert_allclose(sol["residuals"], 0.0, atol=1e-7)


def test_code_ppp_residuals_include_satellite_clocks_and_troposphere():
    clocks = np.linspace(-3e-6, 2e-6, len(_SV))
    tropo = np.linspace(2.2, 10.0, len(_SV))
    noise = np.array([0.2, -0.6, 1.2, -0.9, -0.1, 0.4, -0.2])
    measured = _PR - _C * clocks + tropo + noise
    original = measured.copy()
    sol = ppp_solve_code_only(
        measured, _SV, clocks, initial_guess=_RX, tropospheric_delay_m=tropo, tol=5.0
    )
    predicted = np.linalg.norm(_SV - sol["position"], axis=1) + _C * sol["clock_bias"]
    np.testing.assert_allclose(sol["residuals"], _PR + noise - predicted, atol=1e-7)
    np.testing.assert_array_equal(measured, original)


def test_missing_products_and_observations_keep_original_residual_slots():
    sv = _SV.copy()
    sv[0, 2] = np.nan
    ranges = _PR.copy()
    ranges[2] = np.nan
    clocks = np.zeros(len(_SV))
    clocks[4] = np.nan
    sol = ppp_solve_code_only(ranges, sv, clocks)
    np.testing.assert_allclose(sol["position"], _RX, rtol=0, atol=1e-5)
    residuals = np.zeros(len(_SV))
    residuals[[0, 2, 4]] = np.nan
    np.testing.assert_allclose(sol["residuals"], residuals, atol=1e-7)
    clocks[1] = np.nan
    with pytest.raises(ValueError, match="4 usable"):
        ppp_solve_code_only(ranges, sv, clocks)


def test_unobservable_or_unconverged_position():
    same = np.repeat(_SV[:1], 6, axis=0)
    with pytest.raises(RuntimeError, match="singular"):
        spp_solve(same, np.repeat(_PR[0], 6))
    with pytest.raises(RuntimeError, match="converge"):
        spp_solve(_SV, _PR, max_iter=1)


def test_invalid_shapes_and_controls():
    with pytest.raises(ValueError, match="shape"):
        spp_solve(_SV, _PR[:, None])
    with pytest.raises(ValueError, match="shape"):
        ppp_solve_code_only(_PR, _SV, np.zeros((len(_SV), 1)))
    with pytest.raises(ValueError, match="initial_guess"):
        spp_solve(_SV, _PR, initial_guess=(1, np.nan, 3))
    with pytest.raises(ValueError, match="max_iter"):
        spp_solve(_SV, _PR, max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        spp_solve(_SV, _PR, tol=np.nan)
