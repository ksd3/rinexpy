"""GPS satellite antenna calibration tests with known orientations."""

from datetime import datetime

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp


def _entry(sv, *, up=1000, x=100, y=200, pattern=(1, 6, 11)):
    def frequency():
        return {
            "north": x,
            "east": y,
            "up": up,
            "noazi": np.array(pattern, dtype=float),
            "zenith_deg": np.linspace(0, 10, len(pattern)),
        }

    return {
        "serial": sv,
        "type": "BLOCK IIF",
        "frequencies": {"G01": frequency(), "G02": frequency()},
    }


def _orbit(n=1, svs=("G01",), pos=(24000.0, 0, 0)):
    times = np.datetime64("2018-07-19") + np.arange(n) * np.timedelta64(1, "h")
    xyz = np.tile(pos, (n, len(svs), 1)).astype(float)
    return xr.Dataset(
        {"position": (("time", "sv", "ECEF"), xyz, {"units": "km"})},
        coords={"time": times, "sv": list(svs), "ECEF": list("xyz")},
    )


def test_antex_xyz_and_nadir_are_satellite_fixed():
    orb = _orbit()
    # z points along -X. For the Sun at +Y this means y=-Z and x=+Y.
    station = [6e6, 18e6 * np.tan(np.deg2rad(3.75)), 0.0]
    got = rp.gps_antenna_corrections(orb, [_entry("G01")], station, sun_ecef_m=[0, 1.5e11, 0])
    np.testing.assert_allclose(got.offset_ecef_m.values[0, 0], [-1, 0.1, -0.2])
    assert got.nadir_deg.item() == pytest.approx(3.75)
    assert got.pcv_m.item() == pytest.approx(0.00475)


def test_ionosphere_free_band_weights_and_different_nadir_grids():
    entry = _entry("G01")
    entry["frequencies"]["G02"] = _entry("G01", up=500, pattern=(0, 4))["frequencies"]["G02"]
    gamma = (154 / 120) ** 2
    station = [6e6, 18e6 * np.tan(np.deg2rad(7)), 0.0]
    orb = _orbit()
    original = orb.copy(deep=True)
    got = rp.gps_antenna_corrections(orb, [entry], station, sun_ecef_m=[0, 3, 0])
    assert orb.identical(original)
    assert got.pcv_m.item() == pytest.approx(0.001 * (gamma * 8 - 2.8) / (gamma - 1))
    assert got.offset_ecef_m.sel(ECEF="x").item() == pytest.approx(-(gamma - 0.5) / (gamma - 1))
    alternate = orb.sel(ECEF=list("zxy"))
    alternate["position"] = alternate.position * 1000
    alternate.position.attrs["units"] = "m"
    other = rp.gps_antenna_corrections(
        alternate.transpose(), [entry], station, sun_ecef_m=[0, 3, 0]
    )
    xr.testing.assert_identical(got, other)


def test_satellite_replacement_missing_antenna_and_invalid_orbit():
    a, b = _entry("G01"), _entry("G01", up=900)
    a["valid_until"] = datetime(2018, 7, 19, 1)
    b["valid_from"] = datetime(2018, 7, 19, 3)
    orb = _orbit(5, ("G04", "G01", "E02"))
    orb.position.values[-1, 1] = 0
    result = rp.gps_antenna_corrections(orb, [b, a], [6378137, 0, 0], sun_ecef_m=[0, 1.5e11, 0])
    assert not result.calibrated.sel(sv=["G04", "E02"]).any()
    assert result.offset_ecef_m.sel(sv=["G04", "E02"]).isnull().all()
    np.testing.assert_array_equal(result.calibrated.sel(sv="G01"), [1, 1, 0, 1, 1])
    np.testing.assert_allclose(
        result.offset_ecef_m.sel(sv="G01", ECEF="x"), [-1, -1, np.nan, -0.9, np.nan]
    )
    assert np.isnan(result.pcv_m[-1, 1])
    with pytest.raises(ValueError, match="overlapping"):
        rp.gps_antenna_corrections(orb, [a, a], [6378137, 0, 0])


def test_radial_offset_does_not_require_yaw():
    a, b = _entry("G01", x=0, y=0), _entry("G02")
    orb = _orbit(1, ("G01", "G02"))
    got = rp.gps_antenna_corrections(orb, [a, b], [6378137, 0, 0], sun_ecef_m=[1, 0, 0])
    np.testing.assert_allclose(got.offset_ecef_m.values[0, 0], [-1, 0, 0])
    assert np.isnan(got.offset_ecef_m.values[0, 1]).all()


def test_real_calibration_matches_rtklib_on_common_sun_direction():
    # RTKLIB 71db0ffa satantoff + antmodel_s, using igs14 G01 on GPS
    # week 2010 day 4 and a synthetic satellite and receiver.
    entry = _entry("G01", x=394, y=0, up=1501.8)
    orb = _orbit(pos=[12340, 24000, 600])
    sun = [-142006174497.5522, -4756805103.403716, 54083391230.36526]
    got = rp.gps_antenna_corrections(orb, [entry], [1034000, 200000, 6332000], sun_ecef_m=sun)
    np.testing.assert_allclose(
        got.offset_ecef_m.values[0, 0],
        [-1.007956472079867, -1.174036886049275, 0.1276729438370887],
        atol=1e-12,
        rtol=0,
    )
    assert got.nadir_deg.item() == pytest.approx(13.66423277744923, abs=1e-12)


def test_antenna_model_requires_consistent_products():
    orb = _orbit()
    rx = [6378137, 0, 0]
    with pytest.raises(ValueError, match="broadcast"):
        rp.gps_antenna_corrections(orb.assign_attrs(orbit_type="BCT"), [], rx)
    with pytest.raises(ValueError, match="GPS time"):
        rp.gps_antenna_corrections(orb.assign_attrs(time_system="UTC"), [], rx)
    with pytest.raises(ValueError, match="receiver"):
        rp.gps_antenna_corrections(orb, [], [0, 0, 0])
    with pytest.raises(ValueError, match="sun_ecef"):
        rp.gps_antenna_corrections(orb, [], rx, sun_ecef_m=[1, 1])
    with pytest.raises(ValueError, match="nadir grid"):
        rp.gps_antenna_corrections(orb, [_entry("G01", pattern=(np.nan,))], rx)
    with pytest.raises(ValueError, match="offsets"):
        rp.gps_antenna_corrections(orb, [_entry("G01", x=None)], rx)
