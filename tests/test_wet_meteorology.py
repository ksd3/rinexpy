"""Zenith wet delay from surface humidity and weighted temperature."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.gpt2w import askne_nordius_zwd, precipitable_water_vapor


def test_askne_nordius_reference():
    # Compiled TU Wien asknewet.f, example 1 followed by four additional profiles.
    e = [10.9621, 3.5, 16.7, 30.5, 0.0]
    tm = [273.872, 230.0, 281.4, 292.0, 273.15]
    decrease = [2.8071, 0.5, 2.8, 4.5, 1.0]
    expected = [
        0.11759495752884513,
        0.11325599699569747,
        0.17473784490821093,
        0.21258441672900674,
        0.0,
    ]
    zwd = askne_nordius_zwd(e, tm, decrease)
    np.testing.assert_allclose(zwd, expected, atol=1e-16, rtol=1e-14)
    scalar = askne_nordius_zwd(e[0], tm[0], decrease[0])
    assert type(scalar) is float
    assert scalar == pytest.approx(expected[0], abs=1e-16)


def test_askne_nordius_broadcasts_and_masks_invalid_samples():
    e = np.ma.array([[10], [20], [30], [-1]], mask=[[0], [0], [1], [0]])
    tm = np.array([275, 0, np.inf, 275])
    decrease = [1, 2, 3, -1]
    zwd = askne_nordius_zwd(e, tm, decrease)
    assert zwd.shape == (4, 4)
    assert zwd[1, 0] == pytest.approx(2 * zwd[0, 0])
    assert np.isnan(zwd[:, 1:]).all()
    assert np.isnan(zwd[2:, :]).all()
    assert np.isnan(askne_nordius_zwd(np.nan, 275, 2))
    assert np.isnan(askne_nordius_zwd(10, 275, -1))
    assert np.isfinite(askne_nordius_zwd(10, 275, -0.5))


@pytest.mark.parametrize(
    ("constants", "k2p", "k3"),
    [("tu_wien", 64.79 - 77.604 * 18.0152 / 28.9644, 377600), ("bevis", 22.1, 373900)],
)
def test_pwv_integrated_atmospheric_column(constants, k2p, k3):
    # Independent piecewise-constant layers. Integrate the water mass and
    # wet refractivity separately before converting the synthetic path delay.
    thickness = np.array([200, 600, 1000, 1500, 2500.0])
    temperature = np.array([292, 288, 282, 276, 260.0])
    e_hpa = np.array([19, 14, 8, 3, 0.8])
    density = 100 * e_hpa / (461.5 * temperature)
    expected_kg_m2 = np.dot(density, thickness)
    tm = np.dot(e_hpa / temperature, thickness) / np.dot(e_hpa / temperature**2, thickness)
    refractivity = k2p * e_hpa / temperature + k3 * e_hpa / temperature**2
    delay_m = 1e-6 * np.dot(refractivity, thickness)
    result = precipitable_water_vapor(delay_m, tm, refractivity=constants)
    assert type(result) is float
    assert result == pytest.approx(expected_kg_m2, rel=1e-14)


def test_pwv_consistent_with_askne_nordius():
    zenith = askne_nordius_zwd(10.9621, 273.8720, 2.8071)
    water = precipitable_water_vapor(zenith, 273.8720)
    assert water == pytest.approx(18.262458925194, abs=1e-12)
    assert precipitable_water_vapor(zenith, 273.8720, refractivity="bevis") == pytest.approx(
        18.366873707879492, abs=1e-12
    )
    with pytest.raises(ValueError, match="refractivity"):
        precipitable_water_vapor(zenith, 273.8720, refractivity="unknown")


def test_pwv_trace_broadcasts_and_preserves_bad_samples():
    delays = np.array([[0.0], [0.01], [np.nan], [0.2], [-0.01], [np.inf]])
    tm = np.array([250.0, 290.0, 0.0, -1.0, np.nan])
    result = precipitable_water_vapor(delays, tm)
    assert result.shape == (6, 5)
    assert np.isnan(result[:, 2:]).all()
    assert np.isnan(result[[2, 4, 5]]).all()
    assert (result[0, :2] == 0).all()
    assert 25 < result[3, 0] < result[3, 1] < 35
    assert result[3, :2] == pytest.approx(20 * result[1, :2])
