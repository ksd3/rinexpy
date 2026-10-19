"""Receiver survey and antenna offsets in ENU versus ECEF geometry."""

import numpy as np
import pytest
import xarray as xr

from rinexpy import interpolate_sp3, ppp_solve, receiver_offset_enu
from rinexpy.geodesy import enu_to_ecef
from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

from .test_ppp_driver import _synth_session

_ANTENNA = {
    "frequencies": {
        "G01": {"north": 4, "east": -11, "up": 74},
        "G02": {"north": -3, "east": 6, "up": 92},
    }
}


@pytest.mark.parametrize("hen", [[1.25, 0.25, -0.11], "1.2500 0.2500 -0.1100"])
def test_antenna_height_east_north_and_pco(hen):
    obs = xr.Dataset(attrs={"antenna_delta_hen": hen})
    np.testing.assert_allclose(receiver_offset_enu(obs), [0.25, -0.11, 1.25])
    np.testing.assert_allclose(receiver_offset_enu(obs, _ANTENNA, "G01"), [0.239, -0.106, 1.324])
    np.testing.assert_allclose(receiver_offset_enu(obs, _ANTENNA, "G02"), [0.256, -0.113, 1.342])
    with pytest.raises(ValueError, match="together"):
        receiver_offset_enu(obs, _ANTENNA)
    with pytest.raises(ValueError, match="G05"):
        receiver_offset_enu(obs, _ANTENNA, "G05")


@pytest.mark.parametrize("hen", [None, "    ", "3 2 broken", [1, 2, np.nan], [1, 2]])
def test_marker_correction_requires_a_finite_survey(hen):
    obs = xr.Dataset(attrs={"antenna_delta_hen": hen})
    with pytest.raises(ValueError, match="DELTA"):
        receiver_offset_enu(obs)


@pytest.mark.parametrize("calibrated", [False, True])
def test_ppp_removes_two_independent_antenna_range_offsets(calibrated):
    obs, sp3, clk, marker = _synth_session(n_epochs=120, sigma_code_m=0, sigma_phase_m=0)
    kwargs = {"elevation_mask_deg": 5.0}
    expected = ppp_solve(obs, sp3, clk, **kwargs)
    with pytest.raises(ValueError, match="DELTA"):
        ppp_solve(obs, sp3, clk, apply_marker_offset=True, **kwargs)
    obs.attrs["antenna_delta_hen"] = f"{1.25:14.4f}{0.25:14.4f}{-0.11:14.4f}"
    satellites = interpolate_sp3(sp3, obs.time).position.values
    rho = np.linalg.norm(satellites - marker, axis=-1)
    # Generate observations by changing the receiver endpoint of each
    # geometric range instead of using the solver's projected offsets.
    for code, phase, wavelength, offset in (
        ("C1C", "L1C", LAMBDA_L1, [0.239, -0.106, 1.324]),
        ("C2W", "L2W", LAMBDA_L2, [0.256, -0.113, 1.342]),
    ):
        point = enu_to_ecef(offset if calibrated else [0.25, -0.11, 1.25], marker)
        correction = np.linalg.norm(satellites - point, axis=-1) - rho
        obs[code].values[:] += correction
        obs[phase].values[:] += correction / wavelength
    antenna = _ANTENNA if calibrated else None
    actual = ppp_solve(obs, sp3, clk, antenna=antenna, apply_marker_offset=True, **kwargs)
    uncorrected = ppp_solve(obs, sp3, clk, **kwargs)
    assert np.linalg.norm(marker - uncorrected["position"]) > 1
    np.testing.assert_allclose(actual["position"], expected["position"], rtol=0, atol=2e-6)


def test_ppp_combines_only_matching_antenna_grids():
    from rinexpy.antex import _pcv_array
    from rinexpy.ppp import _combined_receiver_pcv, _iono_free_code

    def pattern(offset):
        return {
            "zenith_deg": np.array([0.0, 30.0, 80.0]),
            "azimuth_deg": np.array([0.0, 120.0, 240.0, 360.0]),
            "pcv": np.arange(12.0).reshape(4, 3) + offset,
            "noazi": np.array([0.0, 5.0, 3.0]) - offset,
        }

    bands = {"G01": pattern(4), "G02": pattern(-3)}
    model = {"frequencies": bands}
    az = np.array([-10.0, 7.0, 197.3, 360.0, np.nan, 20, 0])
    el = np.array([7.0, 10.0, 70, 90, 35, -1, np.nan])
    combined = _combined_receiver_pcv(model)
    assert combined is not None
    expected = _iono_free_code(*(_pcv_array(model, name, az, el) for name in bands))
    np.testing.assert_allclose(_pcv_array(combined, "IF", az, el), expected, atol=1e-15)
    bands["G02"]["zenith_deg"][2] = 90.0
    assert _combined_receiver_pcv(model) is None
    bands["G02"]["zenith_deg"][2] = 80.0
    del bands["G02"]["noazi"]
    assert _combined_receiver_pcv(model) is None
    del bands["G02"]
    assert _combined_receiver_pcv(model) is None


@pytest.mark.parametrize("numpy_only", [False, True])
def test_prepared_tables_preserve_different_frequency_grids(monkeypatch, numpy_only):
    from rinexpy import _native
    from rinexpy.antex import apply_antex_pcv
    from rinexpy.ppp import _iono_free_code, _receiver_variations

    if numpy_only:
        monkeypatch.setattr(_native, "receiver_pcv", None)
    # G01 has an azimuth grid, G02 only an implicit uniform NOAZI row.
    bands = {
        "G01": {
            "azimuth_deg": np.array([0, 180, 360]),
            "zenith_deg": np.array([0.0, 40.0, 80.0]),
            "pcv": np.arange(18.0).reshape(3, 6)[:, ::2],
            "noazi": np.array([-1.0, 2.0, 6.0]),
        },
        "G02": {"noazi": np.array([3.0, 5.0, 7.0, 8.0])},
    }
    antenna = {"frequencies": bands}
    lookup = _receiver_variations(antenna)
    for shift in (0, 47, -20):
        az = np.array([0.0, 140, 270, np.nan, 15, 340]) + shift
        el = np.array([45.0, 30, 70, 89, -1, np.nan])
        reference = []
        for band in bands:
            values = [
                apply_antex_pcv(antenna, band, e, az_deg=a) for a, e in zip(az, el, strict=True)
            ]
            reference.append(np.asarray(values))
        expected = _iono_free_code(*reference)
        np.testing.assert_allclose(lookup(az, el), expected, rtol=0, atol=1e-15)
