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
    times = np.datetime64("2018-07-19", "ns") + np.arange(n) * np.timedelta64(1, "h")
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


def test_satellite_calibration_uses_full_antex_validity_precision():
    old, new = _entry("G01"), _entry("G01", up=900)
    old.update(valid_until=datetime(2018, 7, 18, 23, 59, 59, 999999), valid_until_extra_ns=900)
    new.update(valid_from=datetime(2018, 7, 19), valid_from_extra_ns=100)
    times = np.datetime64("2018-07-19", "ns") + np.array(
        [-100, -99, 0, 99, 100], dtype="timedelta64[ns]"
    )
    orbit = _orbit(5).assign_coords(time=times)
    got = rp.gps_antenna_corrections(orbit, [new, old], [6378137, 0, 0], sun_ecef_m=[0, 1.5e11, 0])
    np.testing.assert_array_equal(got.calibrated.sel(sv="G01"), [1, 0, 0, 0, 1])
    np.testing.assert_allclose(
        got.offset_ecef_m.sel(sv="G01", ECEF="x"), [-1, np.nan, np.nan, np.nan, -0.9]
    )
    old["valid_until_extra_ns"] = 999
    with pytest.raises(ValueError, match="100 ns"):
        rp.gps_antenna_corrections(orbit, [old], [6378137, 0, 0])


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


def test_ppp_removes_offsets_and_nadir_differences():
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    from .test_ppp_driver import _synth_session

    obs, sp3, clk, truth = _synth_session(n_epochs=80)
    entries = [
        _entry(sv, up=300 * k, x=80 * k, pattern=(-100 * k, 0, 25 * k))
        for k, sv in enumerate(obs.sv.values)
    ]
    orbit = rp.interpolate_sp3(sp3, obs.time.values)
    correction = rp.gps_antenna_corrections(orbit, entries, truth)
    los = orbit.position.values - truth
    delta = (
        np.linalg.norm(los + correction.offset_ecef_m.values, axis=-1)
        - np.linalg.norm(los, axis=-1)
        + correction.pcv_m.values
    )
    observed = obs.copy(deep=True)
    for name, units in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        observed[name].values[:] += delta / units
    original = observed.copy(deep=True)
    expected = rp.ppp_solve(obs, sp3, clk)
    biased = rp.ppp_solve(observed, sp3, clk)
    corrected = rp.ppp_solve(observed, sp3, clk, satellite_antennas=iter(entries))
    assert observed.identical(original)
    assert np.linalg.norm(np.subtract(biased["position"], expected["position"])) > 0.1
    np.testing.assert_allclose(corrected["position"], expected["position"], atol=1e-4, rtol=0)

    # A missing calibration excludes only that satellite.
    partial = rp.ppp_solve(observed, sp3, clk, satellite_antennas=entries[:-1])
    subset = rp.ppp_solve(obs.isel(sv=slice(None, -1)), sp3, clk)
    np.testing.assert_allclose(partial["position"], subset["position"], atol=1e-4, rtol=0)
    assert [r["n_used"] for r in partial["trace"]] == [r["n_used"] for r in subset["trace"]]


def test_ppp_rejects_broadcast_or_missing_satellite_calibration():
    from .test_ppp_driver import _synth_session

    obs, sp3, clk, _ = _synth_session(n_epochs=10)
    with pytest.raises(ValueError, match="no applicable"):
        rp.ppp_solve(obs, sp3, clk, satellite_antennas=[_entry("G31")])
    with pytest.raises(ValueError, match="centre-of-mass"):
        rp.ppp_solve(obs, sp3.assign_attrs(orbit_type="BCT"), clk, satellite_antennas=[])
    with pytest.raises(ValueError, match="centre-of-mass"):
        rp.ppp_solve(obs, sp3, clk, ssr=object(), satellite_antennas=[])


@pytest.mark.parametrize("wind", [False, True])
@pytest.mark.parametrize("calibrate", [False, True])
def test_native_and_numpy_antenna_geometry_match(wind, calibrate, monkeypatch):
    from rinexpy import _native
    from rinexpy.ppp import _antenna_effects, _rx_antenna_axes
    from rinexpy.satellite_antenna import _satellite_grid

    if _native.ppp_antenna_effects is None:
        pytest.skip("requires native satellite antenna kernel")
    rng = np.random.default_rng(713)
    svs = [f"G{k:02d}" for k in range(1, 33)]
    pos = rng.normal(size=(len(svs), 3)) * 1.5e7
    pos[0:4] = [[2.3e7, 0, 0], [-2.3e7, 0, 0], [0, 0, 0], [np.nan, 1, 2]]
    receiver = np.array([2.3e6, 3.7e6, 4.3e6])
    sun = np.array([1.0, 0, 0])
    entries = [_entry(svs[0], x=0, y=0)] + [
        _entry(s, x=20 * i, up=200 * i, pattern=(2, i, 1.5, i + 2)) for i, s in enumerate(svs[1:-1])
    ]
    grid = _satellite_grid(entries, np.array([np.datetime64("2024-01-01")]), svs)
    args = (
        pos,
        receiver,
        sun,
        grid if calibrate else None,
        0,
        _rx_antenna_axes(receiver) if wind else None,
        rng.normal(size=len(svs)),
    )
    actual = _antenna_effects(*args)
    monkeypatch.setattr(_native, "ppp_antenna_effects", None)
    expected = _antenna_effects(*args)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_native_antenna_lookup_guards():
    from rinexpy import _native

    kernel = _native.ppp_antenna_effects
    if kernel is None:
        pytest.skip("requires native satellite antenna kernel")
    pos = np.ones((4, 3))
    vec = np.ones(3)
    args = [
        pos,
        vec,
        vec,
        vec,
        vec,
        np.ones(4),
        np.arange(4, dtype=np.int32),
        pos,
        np.array([0.0, 45.0]),
        np.ones((4, 2)),
    ]
    for i, bad in [
        (0, pos.T),
        (1, vec[:2]),
        (2, vec[:1]),
        (3, vec[:1]),
        (4, vec[:2]),
        (5, vec),
        (6, np.array([-1, 0, 2, 3], dtype=np.int32)),
        (6, np.array([0, 1, 2, 4], dtype=np.int32)),
        (7, pos[:2]),
        (8, np.zeros(2)),
        (8, np.array([np.nan, 45])),
        (9, pos),
    ]:
        with pytest.raises(ValueError):
            kernel(*args[:i], bad, *args[i + 1 :])
