"""Joint station position and zenith-delay estimation in GPS PPP."""

import numpy as np
import pytest

from rinexpy import interpolate_sp3, ppp_solve
from rinexpy.geodesy import (
    azimuth_elevation,
    niell_mapping,
    saastamoinen,
    standard_atmosphere,
    vmf1,
)
from rinexpy.kalman_ztd import StaticPPPFilterZTD
from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

from .test_ppp_driver import _synth_session


@pytest.mark.parametrize("grid", [False, True])
def test_joint_delay_recovers_known_wet_component(monkeypatch, grid):
    obs, sp3, clk, truth = _synth_session(n_epochs=240, n_sv=12, sigma_code_m=0, sigma_phase_m=0)
    sv = interpolate_sp3(sp3, obs.time).position.values
    _, elevation = azimuth_elevation(truth, sv)
    zwd = 0.267
    pressure = 980.0 if grid else standard_atmosphere(100.0)[1]
    zhd = 0.0022768 * pressure / (1 - 0.00266 * np.cos(np.deg2rad(80)) - 0.000028)
    if grid:
        # The modeled wet term would be very different. The EKF should
        # estimate the whole wet delay and use only the modeled pressure.
        weather = {
            "pressure_hpa": pressure,
            "temperature_k": 290,
            "e_hpa": 3.0,
            "a_h": 0.00123,
            "a_w": 0.00059,
        }
        monkeypatch.setattr("rinexpy.ppp.gpt2w", lambda *args, **kwargs: weather)
        dry, wet = vmf1(0.00123, 0.00059, elevation, 40.0, 100.0, 1)
    else:
        dry, wet = niell_mapping(elevation, 40.0, 100.0, 1)
    # Replace the synthetic session's original slant delay without
    # altering geometry, clocks or the carrier integer ambiguities.
    change = np.zeros_like(elevation)
    use = elevation > 5.0
    change[use] = dry[use] * zhd + wet[use] * zwd - saastamoinen(elevation[use], 100.0)
    for code, scale in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[code].values[:] += change / scale
        obs[code].values[~use] = np.nan

    kwargs = {"gpt2w_grid": {} if grid else None}
    result = ppp_solve(
        obs,
        sp3,
        clk,
        estimate_zwd=True,
        sigma_zwd_rate_m_per_sqrt_hr=0.0,
        sigma_code=0.05,
        sigma_phase=0.001,
        **kwargs,
    )
    assert isinstance(result["filter"], StaticPPPFilterZTD)
    assert result["zwd_m"] == pytest.approx(zwd, abs=0.0001)
    assert result["zhd_m"] == pytest.approx(zhd, abs=0.00001)
    assert result["ztd_m"] == pytest.approx(zhd + zwd, abs=0.0001)
    assert result["zwd_sigma_m"] < result["trace"][0]["zwd_sigma_m"]
    for field in ("zwd_m", "zhd_m", "ztd_m", "zwd_sigma_m"):
        assert result[field] == result["trace"][-1][field]
    np.testing.assert_allclose(result["position"], truth, rtol=0, atol=0.0003)


def test_estimated_troposphere_survives_power_reset_and_missing_clocks():
    obs, sp3, clk, _ = _synth_session(n_epochs=30)
    flags = np.zeros(30)
    flags[8] = 1
    obs = obs.assign_coords(epoch_flag=("time", flags))
    clk.bias.values[12, :] = np.nan
    result = ppp_solve(obs, sp3, clk, estimate_zwd=True)
    assert result["trace"][8]["ambiguity_resets"]
    assert result["n_epochs"] == 29
    assert np.isfinite(result["filter"].P).all()
    assert all(np.isfinite(r["ztd_m"]) for r in result["trace"])
    assert "ztd_m" not in ppp_solve(obs, sp3, clk)
    with pytest.raises(ValueError, match="apply_tropo"):
        ppp_solve(obs, sp3, clk, estimate_zwd=True, apply_tropo=False)
    for rate in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="rate"):
            ppp_solve(obs, sp3, clk, estimate_zwd=True, sigma_zwd_rate_m_per_sqrt_hr=rate)
