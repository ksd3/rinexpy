"""End-to-end reflector tracks from a moving spacecraft and a fixed antenna."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.gnssr import reflector_heights

_RX = np.array([6_378_137.0, 0.0, 0.0])
_C = 299_792_458.0
_OMEGA = 7.2921151467e-5


def _trajectory(seconds):
    # A smooth equatorial pass with a nonzero radial velocity component
    # relative to Earth's centre. Position is in transmission-frame ECEF.
    theta = np.deg2rad(5.25 + 24.5 * seconds / 6000.0)
    return (
        np.column_stack(
            (20_200_000 * np.sin(theta), 20_200_000 * np.cos(theta), np.zeros_like(theta))
        )
        + _RX
    )


def _session():
    origin = np.datetime64("2025-01-10T00:00:00", "ns")
    t = np.arange(0, 6001, 30)
    grid = np.arange(-900, 6901, 300)
    # Independently iterate flight time and rotate the spacecraft back
    # into the antenna's frame. At (lat, lon) = (0, 0) up = x and east = y.
    travel = np.zeros(t.size)
    for _ in range(5):
        x, y, _ = _trajectory(t - travel).T
        phase = _OMEGA * travel
        up = x * np.cos(phase) + y * np.sin(phase) - _RX[0]
        east = y * np.cos(phase) - x * np.sin(phase)
        travel = np.hypot(up, east) / _C
    elevation = np.arctan2(up, east)
    theta = 4 * np.pi * 2.4 * np.sin(elevation) / (_C / 1575.42e6)
    snr = 20 * np.log10(150 + 50 * elevation + 14 * np.cos(theta + 0.21))
    obs = xr.Dataset(
        {"S1C": (("time", "sv"), np.tile(snr[:, None], (1, 2)))},
        coords={"time": origin + t.astype("timedelta64[s]"), "sv": ["G02", "E01"]},
        attrs={"position": _RX.tolist(), "time_system": "GPS"},
    )
    # Missing E01 and a different satellite order. The unobserved
    # satellite has an SP3 missing-position sentinel.
    xyz = np.zeros((grid.size, 2, 3))
    xyz[:, 1, :] = _trajectory(grid)[:, ::-1] / 1000
    sp3 = xr.Dataset(
        {"position": (("time", "sv", "ECEF"), xyz, {"units": "km"})},
        coords={
            "time": origin + grid.astype("timedelta64[s]"),
            "sv": ["G03", "G02"],
            "ECEF": ["Z", "Y", "X"],
        },
        attrs={"time_system": "GPS"},
    ).transpose()
    return obs, sp3, np.rad2deg(elevation)


def test_sp3_track_with_earth_rotation_and_signal_flight():
    obs, sp3, angles = _session()
    copy = sp3.copy(deep=True)
    tracks = reflector_heights(obs, sp3, spectrum_elevation_deg=(5, 25))
    assert sp3.identical(copy)
    assert tracks.sv.item() == "G02"
    assert tracks.height_m.item() == pytest.approx(2.4, abs=0.01)
    assert tracks.elevation_min_deg.item() == pytest.approx(angles[0], abs=1e-7)
    assert tracks.elevation_max_deg.item() == pytest.approx(angles[angles <= 25][-1], abs=1e-7)
    assert tracks.azimuth_deg.item() == pytest.approx(90)
    assert tracks.n_fit.item() == angles.size
    assert tracks.n_samples.item() == (angles <= 25).sum()
    assert tracks.attrs["geometry"] == "SP3"

    metres = sp3.copy(deep=True)
    metres.position.values[:] *= 1000
    metres.position.attrs["units"] = "m"
    obs.attrs.pop("position")
    again = reflector_heights(obs, metres, receiver_ecef_m=_RX, spectrum_elevation_deg=(5, 25))
    xr.testing.assert_identical(again, tracks)


@pytest.mark.parametrize(
    "scale,offset", [("GLO", 18), ("UTC", 18), ("BDT", 14), ("GAL", 0), ("QZS", 0), ("IRN", 0)]
)
def test_whole_second_observation_and_orbit_time_offsets(scale, offset):
    obs, sp3, _ = _session()
    expected = reflector_heights(obs, sp3)
    delta = np.timedelta64(offset, "s")
    local_obs = obs.assign_coords(time=obs.time - delta).assign_attrs(time_system=scale)
    local_sp3 = sp3.assign_coords(time=sp3.time - delta).assign_attrs(time_system=scale)
    actual = reflector_heights(local_obs, sp3)
    for field in ("height_m", "peak_to_noise", "elevation_min_deg", "elevation_max_deg"):
        np.testing.assert_array_equal(actual[field].values, expected[field].values)
    np.testing.assert_array_equal(actual.time.values, expected.time.values - delta)
    assert actual.attrs["time_system"] == scale
    xr.testing.assert_identical(reflector_heights(obs, local_sp3), expected)


def test_no_extrapolation_or_missing_sp3_markers():
    obs, sp3, _ = _session()
    # The first receiver epoch is sampled exactly, but its signal was
    # transmitted before orbit coverage starts.
    clipped = sp3.sel(time=slice(obs.time.values[0], None))
    result = reflector_heights(obs, clipped)
    assert result.n_fit.item() == obs.sizes["time"] - 1
    assert result.fit_start.values[0] == obs.time.values[1]
    assert reflector_heights(obs, sp3, max_orbit_gap_s=100).sizes["arc"] == 0
    sp3.position.values[:] = 0.0
    assert reflector_heights(obs, sp3).sizes["arc"] == 0


def test_reject_invalid_geometry_inputs():
    obs, sp3, _ = _session()
    for broken in (
        sp3.isel(sv=[0, 0]),
        sp3.isel(time=[0]),
        sp3.isel(time=[1, 0]),
        sp3.assign_coords(ECEF=["east", "up", "north"]),
        sp3.assign_attrs(time_system="UNK"),
    ):
        with pytest.raises(ValueError):
            reflector_heights(obs, broken)
    for options in (
        {"receiver_ecef_m": (0, 0, 0)},
        {"receiver_ecef_m": (0, np.nan, 1)},
        {"max_orbit_gap_s": 0},
        {"max_orbit_gap_s": np.inf},
        {"elevation_deg": obs.S1C},
    ):
        with pytest.raises(ValueError):
            reflector_heights(obs, sp3, **options)
    with pytest.raises(ValueError):
        reflector_heights(obs)
    with pytest.raises(ValueError, match="require an SP3"):
        reflector_heights(obs, elevation_deg=obs.S1C, max_orbit_gap_s=900)
    sp3.position.attrs["units"] = "ft"
    with pytest.raises(ValueError, match="units"):
        reflector_heights(obs, sp3)


def test_utc_arc_duration_includes_positive_leap_second():
    obs, sp3, _ = _session()
    shift = np.datetime64("2016-12-31T23:00:00") - obs.time.values[0]
    utc_obs = obs.assign_coords(time=obs.time + shift).assign_attrs(time_system="UTC")
    gps_sp3 = sp3.assign_coords(time=sp3.time + shift + np.timedelta64(17, "s"))
    tracks = reflector_heights(utc_obs, gps_sp3)
    assert tracks.duration_s.item() == 6001.0
    split = reflector_heights(utc_obs, gps_sp3, max_gap_s=30.0)
    np.testing.assert_array_equal(split.n_fit, [120, 81])
