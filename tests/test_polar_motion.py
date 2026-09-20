"""Pole-tide direction, time and reference frame checks."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp


def _eop():
    t = np.array(["2000-01-01T12", "2000-01-02T12"], dtype="datetime64[ns]")
    years = np.arange(2) / 365.25
    # m1 = +0.2, m2 = -0.1 arcsec at both epochs under the 2018 model.
    return xr.Dataset(
        {
            "x": ("time", 0.055 + 0.001677 * years + 0.2),
            "y": ("time", 0.3205 + 0.003460 * years + 0.1),
        },
        coords={"time": t},
    )


@pytest.mark.parametrize(
    ("position", "expected_mm"),
    [
        ([6378137, 0, 0], [0, 0, -1.8]),
        ([0, 6378137, 0], [0, 0, 0.9]),
        ([0, 0, 6356752], [-1.8, 0.9, 0]),
        ([0, 0, -6356752], [1.8, -0.9, 0]),
        ([4500000, 0, 4500000], [-6.6 / np.sqrt(2), 0.9 / np.sqrt(2), -6.6 / np.sqrt(2)]),
    ],
)
def test_pole_tide_uses_colatitude_and_geocentric_basis(position, expected_mm):
    data = _eop()
    utc = data.time.values[0] + np.arange(25) * np.timedelta64(1, "h")
    delta = rp.pole_tide_displacement(position, data, utc, convention="2018")
    expected = np.broadcast_to(expected_mm, (25, 3))
    np.testing.assert_allclose(delta * 1000, expected, rtol=0, atol=1e-13)


def test_original_mean_pole_through_j2000_and_later_branch():
    utc = np.datetime64("2000-01-01T12:00:00") + np.array([0, 7305], dtype="timedelta64[D]")
    data = xr.Dataset(
        {
            "x": ("time", [0.055974, (23.513 + 7.6141 * 20) / 1000]),
            "y": ("time", [0.346346, (358.891 - 0.6287 * 20) / 1000]),
        },
        coords={"time": utc.astype("datetime64[ns]")},
    )
    xyz = [4e6, 3e6, 4e6]
    np.testing.assert_allclose(rp.pole_tide_displacement(xyz, data, utc), 0, atol=1e-17)


def test_invalid_pole_inputs():
    data = _eop()
    t = data.time.values[0]
    with pytest.raises(ValueError, match="convention"):
        rp.pole_tide_displacement([1, 2, 3], data, t, convention="1950")
    with pytest.raises(ValueError, match="nonzero"):
        rp.pole_tide_displacement(np.zeros(3), data, t)
    data["x"].values[0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        rp.pole_tide_displacement([1, 2, 3], data, t)
