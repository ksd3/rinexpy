"""Tests for the GNSS-R reflectometry altimetry retrieval."""

from __future__ import annotations

import numpy as np
import pytest
from pytest import approx

from rinexpy.gnssr import detrend_snr, snr_to_sea_height

_LAMBDA_L1 = 0.190293672798365


def _synth_snr(
    elev_rad: np.ndarray,
    height_m: float,
    *,
    amplitude: float = 2.0,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Build a Larson-style synthetic SNR arc:

    SNR = trend(sin elev) + amplitude * cos(2 pi f sin elev)
    """
    rng = np.random.default_rng(seed)
    s = np.sin(elev_rad)
    trend = 45.0 - 30.0 * s + 10.0 * s**2  # smooth direct-signal envelope
    f = 2.0 * height_m / _LAMBDA_L1
    osc = amplitude * np.cos(2 * np.pi * f * s)
    eps = rng.normal(scale=noise, size=elev_rad.shape) if noise > 0 else 0.0
    return trend + osc + eps


def test_detrend_removes_polynomial_envelope():
    elev = np.deg2rad(np.linspace(5, 30, 200))
    snr = _synth_snr(elev, height_m=3.0, amplitude=2.0)
    residual = detrend_snr(snr, elev, order=4)
    # The residual is the oscillation; mean ~ 0 and std close to amp/sqrt(2).
    assert abs(residual.mean()) < 1e-3
    assert 0.7 < residual.std() < 2.5


def test_snr_to_sea_height_recovers_known_height():
    elev = np.deg2rad(np.linspace(5, 30, 400))
    true_h = 4.5
    snr = _synth_snr(elev, height_m=true_h, amplitude=3.0, noise=0.1)
    out = snr_to_sea_height(snr, elev, wavelength_m=_LAMBDA_L1, n_freqs=2048)
    assert out["height_m"] == approx(true_h, abs=0.1)


def test_snr_to_sea_height_short_arc_raises():
    elev = np.deg2rad(np.linspace(5, 10, 4))
    snr = _synth_snr(elev, height_m=2.0)
    with pytest.raises(ValueError):
        snr_to_sea_height(snr, elev, wavelength_m=_LAMBDA_L1)


def test_snr_to_sea_height_dimensional_check():
    elev = np.deg2rad(np.linspace(5, 30, 100))
    snr = _synth_snr(elev, height_m=2.0)
    with pytest.raises(ValueError):
        snr_to_sea_height(snr[:50], elev, wavelength_m=_LAMBDA_L1)


def test_missing_pairs_are_excluded_without_changing_sample_alignment():
    el = np.deg2rad(np.linspace(5, 30, 450))
    obs = _synth_snr(el, 4.5, amplitude=3.0)
    obs[[12, 27]] = [np.nan, np.inf]
    el[[0, 31, 44]] = [np.nan, np.inf, -np.inf]
    snr = np.ma.masked_array(obs, mask=np.arange(obs.size) == 60)
    good = np.isfinite(obs) & np.isfinite(el) & ~snr.mask
    saved = obs.copy()
    with np.errstate(all="raise"):
        result = snr_to_sea_height(snr, el, wavelength_m=_LAMBDA_L1)
        expected = snr_to_sea_height(obs[good], el[good], wavelength_m=_LAMBDA_L1)
    assert result["height_m"] == approx(4.5, abs=0.025)
    assert result["peak_power"] == expected["peak_power"]
    np.testing.assert_array_equal(result["power"], expected["power"])
    np.testing.assert_array_equal(result["detrended"][good], expected["detrended"])
    assert np.isnan(result["detrended"][~good]).all()
    np.testing.assert_array_equal(detrend_snr(snr, el), result["detrended"])
    np.testing.assert_array_equal(obs, saved)


def test_no_estimate_from_insufficient_or_degenerate_data():
    elev = np.deg2rad(np.linspace(5, 30, 80))
    snr = _synth_snr(elev, 2.0)
    missing = snr.copy()
    missing[7:] = np.nan
    for values in (missing, np.full_like(snr, np.nan)):
        with pytest.raises(ValueError, match="8 finite"):
            snr_to_sea_height(values, elev, wavelength_m=_LAMBDA_L1)
    for angles in (np.full_like(snr, 0.2), np.repeat([0.2, 0.3], 40)):
        with pytest.raises(ValueError, match="distinct elevations"):
            detrend_snr(snr, angles)
    for values in (np.ones_like(snr), _synth_snr(elev, 2.0, amplitude=0.0)):
        np.testing.assert_allclose(detrend_snr(values, elev), 0, atol=2e-13)
        with pytest.raises(ValueError, match="no residual"):
            snr_to_sea_height(values, elev, wavelength_m=_LAMBDA_L1)
    with pytest.raises(ValueError, match="radians"):
        detrend_snr(snr, np.rad2deg(elev))
    with pytest.raises(ValueError, match="equal length"):
        detrend_snr(snr, elev[:, None])


@pytest.mark.parametrize(
    ("param", "bad_value"),
    [
        ("wavelength_m", 0.0),
        ("wavelength_m", -1.0),
        ("wavelength_m", np.nan),
        ("wavelength_m", np.inf),
        ("height_search_m", (2, 2)),
        ("height_search_m", (3, 1)),
        ("height_search_m", (-0.1, 2)),
        ("height_search_m", (0.5, np.inf)),
        ("height_search_m", (np.nan, 8.0)),
        ("height_search_m", (1, 3, 4)),
        ("n_freqs", 1),
        ("n_freqs", 12.5),
        ("detrend_order", -1),
        ("detrend_order", 2.5),
        ("detrend_order", 9),
    ],
)
def test_invalid_search_settings(param, bad_value):
    el = np.deg2rad(np.linspace(5, 30, 10))
    kwargs = {"wavelength_m": _LAMBDA_L1, param: bad_value}
    with pytest.raises(ValueError):
        snr_to_sea_height(_synth_snr(el, 3.0), el, **kwargs)


def test_zero_frequency_and_rank_one_nyquist_projection():
    # Sin(elevation) samples one half-cycle per observation at the last bin.
    x = np.arange(16) / 32
    y = (-1.0) ** np.arange(16)
    with np.errstate(all="raise"):
        out = snr_to_sea_height(
            y, np.arcsin(x), wavelength_m=0.25, height_search_m=(0, 2), n_freqs=17, detrend_order=0
        )
    assert out["power"][0] == 0
    assert out["peak_power"] == approx(8)
    assert out["height_m"] == approx(2)


@pytest.mark.parametrize(
    ("n_samples", "n_freqs"),
    [(9, 7), (23, 16), (67, 257), (180, 1024), (1031, 513), (2670, 128)],
)
def test_uneven_sample_power_matches_independent_sinusoid_fits(n_samples, n_freqs):
    rng = np.random.default_rng(n_samples)
    el = np.deg2rad(np.sort(rng.uniform(5.0, 30.0, n_samples)))
    snr = _synth_snr(el, 3.5, noise=0.2)
    result = snr_to_sea_height(
        snr,
        el,
        wavelength_m=_LAMBDA_L1,
        n_freqs=n_freqs,
        height_search_m=(0.0005, 42.0),
    )
    # Solve the two-column least-squares problem without transforming
    # coordinates, using a frequency grid with a nonzero starting point.
    x = np.sin(el)
    y = snr - np.polyval(np.polyfit(x, snr, 4), x)
    y -= y.mean()
    ref = []
    for f in result["frequencies_per_sin_elev"]:
        theta = 2 * np.pi * f * x
        basis = np.column_stack((np.cos(theta), np.sin(theta)))
        model = basis @ np.linalg.lstsq(basis, y, rcond=None)[0]
        ref.append(0.5 * (model @ model))
    np.testing.assert_allclose(result["power"], ref, atol=3e-12 * max(ref), rtol=3e-11)
    reverse = snr_to_sea_height(
        snr[::-1],
        el[::-1],
        wavelength_m=_LAMBDA_L1,
        n_freqs=n_freqs,
        height_search_m=(0.0005, 42.0),
    )
    np.testing.assert_allclose(reverse["power"], ref, atol=3e-12 * max(ref), rtol=3e-11)


@pytest.mark.parametrize("floating_mean", [True, False])
def test_periodic_grid_nodes_and_exact_aliases(floating_mean):
    from rinexpy.gnssr import _lomb_scargle

    x = np.arange(128) / 256
    y = np.cos(2 * np.pi * 24 * x)
    freqs = np.arange(513, dtype=float)
    with np.errstate(all="raise"):
        power = _lomb_scargle(x, y, freqs, floating_mean=floating_mean)
    assert np.isfinite(power).all()
    assert (power >= 0).all()
    np.testing.assert_allclose(power[[24, 232, 280, 488]], 32.0, atol=2e-12)
    np.testing.assert_allclose(power[[0, 256, 512]], 0.0, atol=2e-12)


def test_linear_amplitude_fit_and_spectral_window_on_original_indices():
    # The direct signal extends above the elevation mask of the spectral
    # fit. The published GNSS-IR workflow fits it before trimming.
    degrees = np.linspace(5, 30, 251)
    elev = np.deg2rad(degrees)
    wave = 299_792_458.0 / 1_227_600_000.0
    trend = 100 + 8 * degrees - 0.1 * degrees**2
    theta = 4 * np.pi * 1.7 * np.sin(elev) / wave + 0.3
    amplitude = trend + 12.0 * np.cos(theta)
    snr_db = 20 * np.log10(amplitude)
    snr_db[[16, 72, 215]] = np.nan
    elev[11] = np.nan
    valid = np.isfinite(snr_db) & np.isfinite(elev)
    expected_mask = valid & (degrees <= 25)
    direct = np.polyval(np.polyfit(degrees[valid], amplitude[valid], 4), degrees)
    expected_residual = amplitude - direct
    expected_residual[~valid] = np.nan
    out = snr_to_sea_height(
        snr_db,
        elev,
        wavelength_m=wave,
        linearize=True,
        detrend_axis="elevation",
        spectrum_elevation_rad=tuple(np.deg2rad([5, 25])),
        height_search_m=(0.5, 8),
        n_freqs=1501,
    )
    np.testing.assert_allclose(out["detrended"], expected_residual, atol=2e-12)
    np.testing.assert_array_equal(out["spectrum_mask"], expected_mask)
    assert out["n_samples"] == expected_mask.sum()
    assert out["height_m"] == approx(1.7, abs=0.025)
    assert out["peak_amplitude"] == approx(12.0, rel=0.15)
    assert out["peak_to_noise"] == approx(out["amplitude"].max() / out["amplitude"].mean())
    assert not out["edge_peak"]
    assert out["height_resolution_m"] == approx(wave / (2 * np.ptp(np.sin(elev[expected_mask]))))
    np.testing.assert_allclose(out["amplitude"], 2 * np.sqrt(out["power"] / expected_mask.sum()))
    np.testing.assert_allclose(
        detrend_snr(snr_db, elev, linearize=True, detrend_axis="elevation"),
        out["detrended"],
    )


def test_linearize_is_opt_in_and_boundary_peak_is_flagged():
    x = np.arange(256) / 512
    linear = 80.0 + 2.0 * np.cos(2 * np.pi * 16 * x)
    snr = 20.0 * np.log10(linear)
    elev = np.arcsin(x)
    options = {"wavelength_m": 0.25, "height_search_m": (2.0, 4.0), "detrend_order": 0}
    raw = snr_to_sea_height(linear, elev, **options)
    converted = snr_to_sea_height(snr, elev, linearize=True, **options)
    np.testing.assert_allclose(raw["power"], converted["power"], atol=1e-11)
    assert raw["height_m"] == approx(2.0)
    assert raw["peak_amplitude"] == approx(2.0)
    assert raw["edge_peak"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"linearize": "False"},
        {"detrend_axis": "time"},
        {"spectrum_elevation_rad": (0.5, 0.2)},
        {"spectrum_elevation_rad": (5, 25)},
        {"spectrum_elevation_rad": (0.1, np.nan)},
        {"spectrum_elevation_rad": (0.02, 0.0874)},
    ],
)
def test_invalid_amplitude_and_window_settings(kwargs):
    elev = np.deg2rad(np.linspace(5, 30, 251))
    with pytest.raises(ValueError):
        snr_to_sea_height(_synth_snr(elev, 2.0), elev, wavelength_m=_LAMBDA_L1, **kwargs)


@pytest.mark.parametrize("count", [9, 271, 2048])
def test_floating_mean_matches_three_column_regression(count):
    from rinexpy.gnssr import _lomb_scargle

    rng = np.random.default_rng(count)
    x = np.sort(rng.uniform(0.08, 0.45, 72))
    y = 115.0 + np.cos(2 * np.pi * 7.5 * x) + rng.normal(0, 0.05, len(x))
    f = np.linspace(0.001, 30, count)
    power = _lomb_scargle(x, y, f, floating_mean=True)
    # Improvement in sum of squared errors over a constant model.
    baseline = np.sum((y - y.mean()) ** 2)
    for i in [*np.linspace(0, count - 1, 21, dtype=int), np.argmax(power)]:
        angle = 2 * np.pi * f[i] * x
        design = np.column_stack([np.ones_like(x), np.cos(angle), np.sin(angle)])
        fit = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        expected = 0.5 * (baseline - np.sum((fit - y) ** 2))
        assert power[i] == approx(expected, abs=3e-10)


def test_floating_mean_recovers_height_from_uneven_phase_coverage():
    x = np.linspace(0.1, 0.35, 256)
    snr = 20 + np.cos(2 * np.pi * 9 * x + 0.75)
    snr[(x >= 0.18) & (x <= 0.29)] = np.nan
    result = snr_to_sea_height(
        snr,
        np.arcsin(x),
        wavelength_m=0.2,
        detrend_order=0,
        floating_mean=True,
        height_search_m=(0.1, 2.0),
        n_freqs=1901,
    )
    assert result["height_m"] == approx(0.9, abs=1e-12)
    assert result["peak_power"] == approx(0.5 * np.nansum((snr - np.nanmean(snr)) ** 2))
    with pytest.raises(ValueError, match="floating_mean"):
        snr_to_sea_height(snr, np.arcsin(x), wavelength_m=0.2, floating_mean="False")
