"""Exercise both modelled and estimated PPP wet delays with a GPT2w grid."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy import interpolate_sp3, ppp_solve
from rinexpy.geodesy import azimuth_elevation, saastamoinen, vmf1
from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

from .test_ppp_driver import _synth_session

# TU Wien asknewet.f example 1 evaluated with the original Fortran routine.
_ZWD = 0.11759495752884513
_TM = 273.872
_DECREASE = 2.8071
_VAPOR = 10.9621


def _grid():
    data = np.zeros((1, 1, 42))
    q = 0.622 * _VAPOR / (980 - 0.378 * _VAPOR)
    data[0, 0, [0, 5, 10, 15]] = [98000, 290, q * 1000, -6]
    data[0, 0, [20, 21, 22, 27, 32, 37]] = [20, 80, 1.23, 0.59, _DECREASE, _TM]
    return {"lat": [40], "lon": [357], "data": data, "layout": "gpt2w"}


def _wet_session(zwd, pressure_hpa=980):
    obs, orbit, clocks, truth = _synth_session(
        n_epochs=180, n_sv=12, sigma_code_m=0, sigma_phase_m=0
    )
    sv = interpolate_sp3(orbit, obs.time).position.values
    _, elevation = azimuth_elevation(truth, sv)
    pressure = np.broadcast_to(pressure_hpa, (len(obs.time),))
    zhd = 0.0022768 * pressure / (1 - 0.00266 * np.cos(np.deg2rad(80)) - 0.000028)
    change = np.zeros_like(elevation)
    use = elevation > 7.0
    for k in range(len(elevation)):
        # Jan 1 2024 is MJD 60310. Epoch spacing is 30 seconds.
        day = 60310 + k / 2880 - 44239 + 1
        angles = elevation[k, use[k]]
        dry, wet = vmf1(0.00123, 0.00059, angles, 40.0, 100.0, day)
        change[k, use[k]] = dry * zhd[k] + wet * zwd - saastamoinen(angles, 100.0)
    for code, scale in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[code].values[:] += change / scale
        obs[code].values[~use] = np.nan
    return obs, orbit, clocks, truth


def test_modelled_wet_delay_recovers_reference_zenith_correction():
    obs, orbit, clocks, truth = _wet_session(_ZWD)
    options = {"gpt2w_grid": _grid(), "sigma_code": 0.05, "sigma_phase": 0.001}
    actual = ppp_solve(obs, orbit, clocks, gpt2w_wet_model="askne_nordius", **options)
    np.testing.assert_allclose(actual["position"], truth, rtol=0, atol=1e-5)
    assert "zwd_m" not in actual
    default = ppp_solve(obs, orbit, clocks, **options)
    saas = ppp_solve(obs, orbit, clocks, gpt2w_wet_model="saastamoinen", **options)
    assert default["position"] == saas["position"]
    assert np.linalg.norm(truth - np.array(default["position"])) > 0.01


def test_bad_wet_profile_and_conflicting_options():
    obs, orbit, clocks, _ = _synth_session(n_epochs=4)
    grid = _grid()
    grid["data"][0, 0, 37] = 0
    with pytest.raises(ValueError, match="invalid GPT2w wet delay profile"):
        ppp_solve(obs, orbit, clocks, gpt2w_grid=grid, gpt2w_wet_model="askne_nordius")
    with pytest.raises(ValueError, match="gpt2w_wet_model"):
        ppp_solve(obs, orbit, clocks, gpt2w_grid=grid, gpt2w_wet_model="unknown")
    for options in [
        {},
        {"gpt2w_grid": grid, "estimate_zwd": True},
        {"gpt2w_grid": grid, "apply_tropo": False},
    ]:
        with pytest.raises(ValueError, match="askne_nordius requires"):
            ppp_solve(obs, orbit, clocks, gpt2w_wet_model="askne_nordius", **options)


def test_water_column_uses_estimated_wet_delay():
    # The injected wet component is over twice that of the meteorological
    # model. The entire wet term is estimated by PPP, even with a grid.
    obs, orbit, clocks, truth = _wet_session(0.267)
    result = ppp_solve(
        obs,
        orbit,
        clocks,
        gpt2w_grid=_grid(),
        estimate_zwd=True,
        sigma_zwd_rate_m_per_sqrt_hr=0.0,
        sigma_code=0.05,
        sigma_phase=0.001,
    )
    assert result["zwd_m"] == pytest.approx(0.267, abs=0.0001)
    assert result["pwv_mm"] == pytest.approx(41.46501376839, abs=0.02)
    assert result["weighted_mean_temperature_k"] == _TM
    for key in ("weighted_mean_temperature_k", "pwv_mm"):
        assert result[key] == result["trace"][-1][key]
    for row in result["trace"]:
        assert row["weighted_mean_temperature_k"] == _TM
        if row["zwd_m"] >= 0:
            assert row["pwv_mm"] == pytest.approx(row["zwd_m"] * 41.46501376839 / 0.267)
        else:
            assert np.isnan(row["pwv_mm"])
    np.testing.assert_allclose(result["position"], truth, atol=0.0003, rtol=0)


def test_no_water_inference_without_column_temperature_or_wet_state():
    obs, orbit, clocks, _ = _synth_session(n_epochs=5)
    for kwargs in ({"estimate_zwd": True}, {"gpt2w_grid": _grid()}):
        result = ppp_solve(obs, orbit, clocks, **kwargs)
        assert "pwv_mm" not in result
        assert all("pwv_mm" not in row for row in result["trace"])
    grid = _grid()
    grid["data"][0, 0, 37] = 0
    result = ppp_solve(obs, orbit, clocks, gpt2w_grid=grid, estimate_zwd=True)
    assert np.isfinite(result["zwd_m"])
    assert np.isnan(result["pwv_mm"])
