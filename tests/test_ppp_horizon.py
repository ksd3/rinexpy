"""Screen unreliable low-altitude atmospheric links before PPP residual tests."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.geodesy import lla_to_ecef, saastamoinen
from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2


def _horizon_session(height=0.0):
    n = 8
    receiver = np.array(lla_to_ecef(0, 0, height))
    az = np.radians([270, 100, 330, 180, 305, 215, 95, 133, 15])
    elevation = np.tile([0.05, 2.9, 3.2, 7.5, 19, 30, 45, 65, 75], (n, 1))
    elevation[2:4, 2] = 2.8
    el = np.radians(elevation)
    sat = receiver + 20e6 * np.stack(
        (np.sin(el), np.cos(el) * np.sin(az), np.cos(el) * np.cos(az)), axis=-1
    )
    t = np.datetime64("2024-01-01T12:00:00", "ns") + np.arange(n) * np.timedelta64(30, "s")
    coords = {"time": t, "sv": [f"G{k + 1:02d}" for k in range(el.shape[1])]}
    sp3 = xr.Dataset(
        {"position": (("time", "sv", "ECEF"), sat)},
        coords={**coords, "ECEF": list("xyz")},
    )
    clk = xr.Dataset({"bias": (("time", "sv"), np.zeros_like(el))}, coords=coords)
    # The receiver measures finite, positive atmospheric delays even
    # where the classical tangent approximation goes negative.
    delay = saastamoinen(elevation, height)
    raw = 20e6 + np.where((elevation >= 3) & (delay > 0), delay, 40.0)
    obs = xr.Dataset(
        {
            "C1C": (("time", "sv"), raw.copy()),
            "C2W": (("time", "sv"), raw.copy()),
            "L1C": (("time", "sv"), raw / LAMBDA_L1 + 31),
            "L2W": (("time", "sv"), raw / LAMBDA_L2 + 19),
        },
        coords=coords,
        attrs={"position": tuple(receiver)},
    )
    return obs, sp3, clk


@pytest.mark.parametrize("zwd", [False, True])
@pytest.mark.parametrize("grid", [False, True])
def test_low_cutoff_precedes_clock_and_arc_decisions(monkeypatch, zwd, grid):
    data = _horizon_session()
    kwargs = {"estimate_zwd": zwd, "max_code_residual_m": None}
    if grid:
        weather = {
            "pressure_hpa": 1013.25,
            "temperature_k": 288.15,
            "e_hpa": 8.0,
            "a_h": 0.00123,
            "a_w": 0.00059,
        }
        monkeypatch.setattr("rinexpy.ppp.gpt2w", lambda *a, **kw: weather)
        kwargs["gpt2w_grid"] = {}
    low = rp.ppp_solve(*data, elevation_mask_deg=0, **kwargs)
    explicit = rp.ppp_solve(*data, elevation_mask_deg=3, **kwargs)
    assert low["elevation_mask_deg"] == 0
    assert low["effective_elevation_mask_deg"] == 3
    assert low["trace"] == explicit["trace"]
    assert [row["n_used"] for row in low["trace"]] == [7, 7, 6, 6, 7, 7, 7, 7]
    assert low["trace"][2]["ambiguity_resets"] == ["G03"]
    assert low["trace"][3]["ambiguity_resets"] == []
    if not zwd and not grid:
        np.testing.assert_allclose(low["position"], data[0].attrs["position"], rtol=0, atol=1e-6)


def test_aircraft_omits_nonpositive_classical_delay():
    data = _horizon_session(14_000.0)
    fix = rp.ppp_solve(*data, elevation_mask_deg=3)
    assert saastamoinen(3.2, 14_000) < 0
    assert all(row["n_used"] == 6 for row in fix["trace"])
    np.testing.assert_allclose(fix["position"], data[0].attrs["position"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("mask", [0, -90])
def test_unmodeled_delay_preserves_requested_geometry(mask):
    data = _horizon_session()
    fix = rp.ppp_solve(*data, elevation_mask_deg=mask, apply_tropo=False)
    assert fix["effective_elevation_mask_deg"] == mask
    assert all(row["n_used"] == 9 for row in fix["trace"])
