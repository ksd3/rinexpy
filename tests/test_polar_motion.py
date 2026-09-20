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


def _pole_file():
    from io import StringIO

    header = """Longitude Latitude u_r^R u_r^I u_n^R u_n^I u_e^R u_e^I
(degrees) (degrees) () () () () () ()
--------- --------- --- --- --- --- --- ---
"""
    records = [
        f"{x} {y} {index} -1 2 3 4 5\n"
        for y in (-45, 45)
        for index, x in enumerate((45, 135, 225, 315))
    ]
    return StringIO(header + "".join(records))


def test_ocean_pole_grid_interpolation_at_equator_and_wrap():
    grid = rp.load_ocean_pole_grid(_pole_file())
    eop = _eop()
    utc = eop.time.values
    # At 0 E, interpolate between the last and first cells in longitude.
    # At 0 N, the local radial, east, north axes coincide with X, Y and Z.
    delta = rp.ocean_pole_tide_displacement([6378137, 0, 0], eop, utc, grid=grid, convention="2018")
    a = 6378136.3
    scale = (4 * np.pi / 3) * 6.6743e-11 * a * 1025 / 9.780325
    scale *= np.sqrt(8 * np.pi / 15) * 7.2921151467e-5**2 * a**4 / 3.986004418e14
    forcing = np.deg2rad(0.2 / 3600) + 1j * np.deg2rad(-0.1 / 3600)
    response = np.array([1.5 - 1j, 4 + 5j, 2 + 3j])
    expected = scale * np.real(response * forcing.conjugate() * (0.6870 + 0.0036j))
    np.testing.assert_allclose(delta, [expected, expected], atol=1e-16, rtol=0)


def test_ocean_pole_reflection_and_incompatible_tables():
    grid = rp.load_ocean_pole_grid(_pole_file())
    data = _eop()
    utc = data.time.values[0]
    xyz = [0, 0, 6356752]
    delta = rp.ocean_pole_tide_displacement(xyz, data, utc, grid=grid)
    np.testing.assert_allclose(delta[:2], [0, 0], atol=1e-16)
    assert np.isfinite(delta[2]) and delta[2] != 0
    with pytest.raises(ValueError, match="complete grid"):
        rp.ocean_pole_tide_displacement(
            xyz, data, utc, grid=grid.isel(longitude=slice(None, None, -1))
        )
    assert np.isfinite(rp.ocean_pole_tide_displacement(xyz, data, utc)).all()


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("Longitude", "Latitude", "missing"),
        ("u_n^I", "u_s^I", "order"),
        ("45 -45", "46 -45", "coordinates"),
        ("315 45", "nan 45", "invalid"),
    ],
)
def test_reject_invalid_ocean_grids(original, replacement, error):
    from io import StringIO

    with pytest.raises(ValueError, match=error):
        rp.load_ocean_pole_grid(StringIO(_pole_file().read().replace(original, replacement)))
