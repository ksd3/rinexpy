"""Whole-session GNSS-IR on labelled, mixed-constellation SNR data."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.gnssr import reflector_heights, snr_to_sea_height

_C = 299_792_458.0


def _session(elevation=None, labels=None, bands=None, height=2.4):
    degrees = np.linspace(5, 30, 201) if elevation is None else np.asarray(elevation)
    if labels is None:
        labels = ["G01"]
    if bands is None:
        bands = [1575.42e6] * len(labels)
    t = np.datetime64("2025-01-10T00:00:00", "ns") + np.arange(degrees.size) * np.timedelta64(
        30, "s"
    )
    el = np.repeat(degrees[:, None], len(labels), axis=1)
    az = np.linspace(10, 40, degrees.size)[:, None] + np.arange(len(labels))[None, :] * 60
    phase = 4 * np.pi * height * np.sin(np.deg2rad(el)) * np.asarray(bands)[None, :] / _C
    snr = 20 * np.log10(100 + 5 * el + 12 * np.cos(phase + 0.2))
    return xr.Dataset(
        {
            "S1C": (("time", "sv"), snr, {"units": "dB-Hz"}),
            "el": (("time", "sv"), el, {"units": "degrees"}),
            "az": (("time", "sv"), az),
        },
        coords={"time": t, "sv": labels},
        attrs={"version": 3.05, "time_system": "GPS"},
    )


def test_reordered_geometry_and_mixed_wavelengths():
    freq = [1575.42e6, 1602e6 - 7 * 562500, 1575.42e6, 1575.42e6]
    obs = _session(labels=["G01", "R03", "E14", "G03"], bands=freq)
    obs.attrs["glonass_slot_freq"] = "  1 R03 -7"
    obs.S1C.values[5, 0] = np.nan
    obs.S1C.values[20, 1] = 0.0
    obs.el.values[29, 1] = np.inf
    geom = obs.sel(sv=["E14", "R03", "G01"]).isel(time=slice(None, None, -1)).transpose()
    original = obs.copy(deep=True)
    tracks = reflector_heights(
        obs,
        elevation_deg=geom.el,
        azimuth_deg=geom.az,
        spectrum_elevation_deg=(5, 25),
    )
    assert obs.identical(original)
    assert tracks.sizes == {"arc": 3}
    np.testing.assert_array_equal(tracks.sv, ["G01", "R03", "E14"])
    np.testing.assert_allclose(tracks.wavelength_m, _C / np.array(freq[:3]))
    np.testing.assert_array_equal(tracks.direction, ["rising"] * 3)
    np.testing.assert_array_equal(tracks.n_fit, [200, 199, 201])
    np.testing.assert_array_equal(tracks.n_samples, [160, 159, 161])
    np.testing.assert_array_equal(tracks.fit_start, [obs.time.values[0]] * 3)
    np.testing.assert_array_equal(tracks.fit_end, [obs.time.values[-1]] * 3)
    np.testing.assert_array_equal(tracks.duration_s, [4800.0] * 3)
    np.testing.assert_array_equal(tracks.azimuth_deg, [10.0, 70.0, 130.0])
    np.testing.assert_allclose(tracks.height_m, 2.4, atol=0.01)
    assert tracks.accepted.values.all()
    single = obs.sel(sv="G01")
    check = reflector_heights(single, elevation_deg=single.el, spectrum_elevation_deg=(5, 25))
    np.testing.assert_array_equal(check.height_m, tracks.height_m[:1])
    direct = snr_to_sea_height(
        single.S1C.values,
        np.deg2rad(single.el.values),
        wavelength_m=_C / freq[0],
        height_search_m=(0.5, 8.0),
        n_freqs=1501,
        linearize=True,
        detrend_axis="elevation",
        floating_mean=True,
        spectrum_elevation_rad=tuple(np.deg2rad([5, 25])),
    )
    assert direct["peak_to_noise"] == pytest.approx(tracks.peak_to_noise[0].item())


def test_direction_changes_gap_and_above_window_breaks():
    # One turning-point plateau, one out-of-window excursion, one long
    # outage and one short dropout. Each usable observation is counted once.
    el = np.r_[
        np.linspace(5, 25, 101),
        25,
        np.linspace(24.8, 5, 100),
        35,
        np.linspace(5, 30, 201),
        np.linspace(30, 5, 201),
    ]
    obs = _session(el)
    obs.S1C.values[77, 0] = np.nan
    obs.S1C.values[400:410, 0] = 0.0
    result = reflector_heights(obs, elevation_deg=obs.el, azimuth_deg=obs.az)
    np.testing.assert_array_equal(result.direction, ["rising", "setting", "rising", "setting"])
    np.testing.assert_array_equal(result.n_fit, [101, 100, 197, 195])
    np.testing.assert_array_equal(result.fit_start, obs.time.values[[0, 102, 203, 410]])
    np.testing.assert_array_equal(result.fit_end, obs.time.values[[101, 201, 399, 604]])
    np.testing.assert_allclose(result.height_m, 2.4, atol=0.015)
    np.testing.assert_array_equal(result.azimuth_deg, obs.az.values[[0, 201, 203, 604], 0])


def test_glonass_missing_channel_affects_only_that_satellite_and_nav_resolves_it():
    obs = _session(labels=["G01", "R03"], bands=[1575.42e6, 1602e6])
    missing = reflector_heights(obs, elevation_deg=obs.el)
    np.testing.assert_array_equal(missing.accepted, [True, False])
    assert "GLONASS" in missing.rejection_reason.values[1]
    assert np.isnan(missing.height_m.values[1])
    nav = xr.Dataset(
        {"FreqNum": ("record", [np.nan, 0.0])}, coords={"sv": ("record", ["R03", "R03"])}
    )
    result = reflector_heights(obs, elevation_deg=obs.el, nav=nav)
    np.testing.assert_allclose(result.height_m, 2.4, atol=0.01)
    np.testing.assert_allclose(result.wavelength_m.values[1], _C / 1602e6)
    nav.FreqNum.values[0] = -3.0
    with pytest.raises(ValueError, match="conflicting"):
        reflector_heights(obs, elevation_deg=obs.el, nav=nav)


def test_rinex_302_b1_alias_and_declared_systems_only():
    obs = _session(labels=["C07", "G01"], bands=[1561.098e6, 1575.42e6]).rename({"S1C": "S1I"})
    obs.attrs["version"] = "3.02"
    obs.S1I.attrs["systems"] = "C"
    result = reflector_heights(obs, elevation_deg=obs.el, signal="S1I")
    assert result.sv.item() == "C07"
    assert result.wavelength_m.item() == pytest.approx(_C / 1561.098e6)
    assert result.height_m.item() == pytest.approx(2.4, abs=0.01)


def test_rejected_passes_keep_diagnostics_without_silent_heights():
    obs = _session(labels=["G01", "G02", "G03", "G04"])
    obs.S1C.values[12:, 0] = np.nan
    obs.el.values[:, 1] = 18.0
    obs.S1C.values[:, 2] = 45.0
    result = reflector_heights(obs, elevation_deg=obs.el, min_peak_to_noise=100)
    np.testing.assert_array_equal(
        result.rejection_reason,
        [
            "too few spectral samples",
            "insufficient elevation span",
            "no residual oscillation after detrending SNR",
            "weak spectral peak",
        ],
    )
    assert not result.accepted.any()
    assert np.isnan(result.height_m.values).all()
    assert result.peak_height_m.values[-1] == pytest.approx(2.4, abs=0.01)
    assert np.isnan(result.azimuth_deg.values).all()
    obs.S1C.values[:] = 0
    empty = reflector_heights(obs, elevation_deg=obs.el)
    assert empty.sizes == {"arc": 0}
    assert empty.accepted.dtype == np.dtype(bool)
    assert empty.time.dtype == obs.time.dtype


def test_geometry_requires_matching_subnanosecond_epochs():
    obs = _session().assign_coords(time_residual_ps=("time", np.arange(201)))
    result = reflector_heights(obs, elevation_deg=obs.el)
    assert result.time_residual_ps.item() == 100
    assert result.fit_end_residual_ps.item() == 200
    wrong = obs.el.assign_coords(time_residual_ps=("time", np.arange(201) + 1))
    with pytest.raises(ValueError, match="time_residual_ps"):
        reflector_heights(obs, elevation_deg=wrong)
    with pytest.raises(ValueError, match="time_residual_ps"):
        reflector_heights(obs, elevation_deg=obs.el.drop_vars("time_residual_ps"))


@pytest.mark.parametrize(
    "setting",
    [
        {"min_samples": 7},
        {"min_samples": 10.5},
        {"max_gap_s": np.nan},
        {"max_gap_s": 0},
        {"fit_elevation_deg": (-10, 27)},
        {"spectrum_elevation_deg": (3, 20)},
        {"spectrum_elevation_deg": (10, 31)},
        {"min_span_deg": 40},
        {"height_search_m": (8, 3)},
        {"min_peak_to_noise": -1},
        {"detrend_order": -1},
        {"n_freqs": 0},
        {"signal": "el"},
    ],
)
def test_invalid_settings_rejected_even_with_no_arcs(setting):
    obs = _session().isel(time=slice(0))
    with pytest.raises(ValueError):
        reflector_heights(obs, elevation_deg=obs.el, **setting)


def test_geometry_rejects_bad_labels_times_and_units():
    obs = _session()
    for geometry in [
        obs.el.values,
        obs.el.isel(time=slice(1, None)),
        obs.el.assign_coords(time=obs.time.values + np.timedelta64(1, "s")),
        obs.el.assign_attrs(units="radian"),
        obs.el.assign_attrs(time_system="UTC"),
        obs.el.isel(sv=[0, 0]),
        obs.el + 90.0,
    ]:
        with pytest.raises(ValueError):
            reflector_heights(obs, elevation_deg=geometry)
    with pytest.raises(ValueError, match="unique"):
        reflector_heights(obs.isel(sv=[0, 0]), elevation_deg=obs.el)
    with pytest.raises(ValueError, match="strictly increasing"):
        reflector_heights(obs.isel(time=[1, 0]), elevation_deg=obs.el)
    obs.S1C.attrs["units"] = "volts"
    with pytest.raises(ValueError, match="dB-Hz"):
        reflector_heights(obs, elevation_deg=obs.el)
