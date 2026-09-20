"""Station displacement associated with the varying rotation pole.

See IERS Technical Note 36, table 7.7, and the 2018 revision of chapter 7,
equations 21, 25 and 26.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from ._io import opener
from ._types import FileLike
from .eop import _eop_values
from .geodesy import _enu_rotation
from .gpstime import _datetime_ns


def _wobble(
    eop: xr.Dataset,
    epoch: datetime | ArrayLike,
    convention: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Pole coordinates relative to the given reference pole, in arcseconds."""
    ns = _datetime_ns(epoch, utc=True)
    values = _eop_values(eop, ns, ("x", "y"))
    if not (np.isfinite(values["x"]).all() and np.isfinite(values["y"]).all()):
        raise ValueError("missing polar motion at one or more query times")
    # Julian years from J2000.0. Subtract days in floating point to avoid
    # signed nanosecond overflow at distant dates.
    years = (ns / 86_400_000_000_000 - 10957.5) / 365.25
    if convention == "2018":
        x = 55.0 + 1.677 * years
        y = 320.5 + 3.460 * years
    elif convention == "2010":
        x = np.where(
            years < 10,
            55.974 + years * (1.8243 + years * (0.18413 + 0.007024 * years)),
            23.513 + 7.6141 * years,
        )
        y = np.where(
            years < 10,
            346.346 + years * (1.7896 - years * (0.10729 + 0.000908 * years)),
            358.891 - 0.6287 * years,
        )
    else:
        raise ValueError("pole convention must be '2010' or '2018'")
    return values["x"] - x * 0.001, y * 0.001 - values["y"]


def _angles(station_ecef: ArrayLike) -> tuple[float, float]:
    """Geocentric latitude and east longitude in radians."""
    station = np.asarray(station_ecef, dtype=float)
    if station.shape != (3,) or not np.isfinite(station).all() or not station.any():
        raise ValueError("station_ecef must be a finite nonzero XYZ vector")
    x, y, z = station
    return math.atan2(z, math.hypot(x, y)), math.atan2(y, x)


def pole_tide_displacement(
    station_ecef: ArrayLike,
    eop: xr.Dataset,
    epoch: datetime | ArrayLike,
    *,
    convention: str = "2010",
) -> np.ndarray:
    """Compute the solid Earth pole tide from a polar motion time series.

    Parameters
    ----------
    station_ecef:
        Static station XYZ in metres.
    eop:
        UTC Earth orientation series with ``x`` and ``y`` in arcseconds,
        e.g. from :func:`rinexpy.load_eop`.
    epoch:
        A UTC epoch or array of UTC epochs. Convert GPS time first.
    convention:
        The original IERS ``"2010"`` mean pole (default for this existing
        function) or the updated ``"2018"`` secular pole. Match the choice
        used by the reference solution.

    Returns
    -------
    ndarray
        ECEF displacement in metres, with shape ``epoch.shape + (3,)``.
        Add it to the reference station coordinates.
    """
    lat, lon = _angles(station_ecef)
    m1, m2 = _wobble(eop, epoch, convention)
    along = m1 * math.cos(lon) + m2 * math.sin(lon)
    cross = m1 * math.sin(lon) - m2 * math.cos(lon)
    # Equation 26 uses colatitude and positive south. In latitude and
    # local ENU the east term is proportional to sin(latitude).
    east = 0.009 * math.sin(lat) * cross
    north = -0.009 * math.cos(2 * lat) * along
    up = -0.033 * math.sin(2 * lat) * along
    return np.stack([east, north, up], axis=-1) @ _enu_rotation(lat, lon)


def load_ocean_pole_grid(fn: FileLike) -> xr.DataArray:
    """Load the Desai ocean pole tide deformation grid distributed by IERS.

    Parameters
    ----------
    fn:
        Local path to ``opoleloadcoefcmcor.txt.gz``, its uncompressed
        equivalent or an open text stream. Coefficients must use the
        standard cell-centred global grid, longitude increasing first.

    Returns
    -------
    xarray.DataArray
        Dimensionless real and imaginary parts for each radial, north
        and east displacement. Keep this table for reuse across sites.

    Notes
    -----
    The source table is available at
    https://iers-conventions.obspm.fr/content/chapter7/additional_info/opoleloadcoefcmcor.txt.gz
    """
    with opener(fn) as f:
        for line in f:
            if line.lstrip().startswith("Longitude") and "u_r^R" in line:
                if line.split()[2:] != ["u_r^R", "u_r^I", "u_n^R", "u_n^I", "u_e^R", "u_e^I"]:
                    raise ValueError("unexpected ocean pole coefficient order")
                break
        else:
            raise ValueError("missing ocean pole grid header")
        if "(degrees)" not in f.readline() or not f.readline().lstrip().startswith("---"):
            raise ValueError("incomplete ocean pole grid header")
        table = np.loadtxt(f, ndmin=2)
    n = math.isqrt(len(table) // 2)
    if n < 2 or table.shape != (2 * n * n, 8) or not np.isfinite(table).all():
        raise ValueError("incomplete or invalid ocean pole grid")
    blocks = table.reshape(n, 2 * n, 8)
    lon = (np.arange(2 * n) + 0.5) * (180 / n)
    lat = lon[:n] - 90.0
    if not (
        np.allclose(blocks[..., 0], lon, rtol=0, atol=1e-8)
        and np.allclose(blocks[..., 1], lat[:, None], rtol=0, atol=1e-8)
    ):
        raise ValueError("expected regular cell-centred ocean pole coordinates")
    return xr.DataArray(
        np.ascontiguousarray(blocks[..., 2:]).reshape(n, 2 * n, 3, 2),
        dims=("latitude", "longitude", "component", "part"),
        coords={
            "latitude": lat,
            "longitude": lon,
            "component": ["radial", "north", "east"],
            "part": ["real", "imag"],
        },
        name="ocean_pole_loading",
        attrs={"units": "1"},
    )


def _sample_ocean_grid(grid: xr.DataArray, lat: float, lon: float) -> np.ndarray:
    """Bilinear interpolation with periodic longitude and reflected polar caps."""
    n = grid.shape[0] if grid.ndim else 0
    if (
        n < 2
        or grid.dims != ("latitude", "longitude", "component", "part")
        or (
            grid.shape != (n, 2 * n, 3, 2)
            or not np.array_equal(grid.component.values, ["radial", "north", "east"])
            or not np.array_equal(grid.part.values, ["real", "imag"])
            or not np.allclose(grid.longitude.values, (np.arange(2 * n) + 0.5) * (180 / n))
            or not np.allclose(grid.latitude.values, (np.arange(n) + 0.5) * (180 / n) - 90.0)
        )
    ):
        raise ValueError("expected a complete grid from load_ocean_pole_grid")
    col = lon * (n / np.pi) - 0.5
    row = (lat + 0.5 * np.pi) * (n / np.pi) - 0.5
    i, j = math.floor(row), math.floor(col)
    v, u = row - i, col - j
    table = grid.values

    def across(k: int) -> np.ndarray:
        # Extending the meridian beyond a pole changes longitude by 180
        # degrees and reverses both horizontal components in the new basis.
        flip = k < 0 or k >= n
        base = j + n if flip else j
        values = table[max(0, min(n - 1, k))]
        pair = (1 - u) * values[base % (2 * n)] + u * values[(base + 1) % (2 * n)]
        if flip:
            pair[1:] *= -1
        return pair

    return (1 - v) * across(i) + v * across(i + 1)


# IERS chapter 7, equation 29. The pole coordinates are in arcseconds.
_RADIUS = 6378136.3
_HP = math.sqrt(8 * math.pi / 15) * 7.2921151467e-5**2 * _RADIUS**4 / 3.986004418e14
_SCALE = 4 * math.pi * 6.67430e-11 * _RADIUS * 1025 * _HP / (3 * 9.780325) * math.radians(1 / 3600)


def ocean_pole_tide_displacement(
    station_ecef: ArrayLike,
    eop: xr.Dataset,
    epoch: datetime | ArrayLike,
    *,
    grid: xr.DataArray | None = None,
    convention: str = "2010",
) -> np.ndarray:
    """Displacement due to the ocean response to polar motion.

    Parameters
    ----------
    station_ecef:
        Station XYZ in metres.
    eop:
        Earth orientation time series with polar motion in arcseconds.
    epoch:
        UTC epoch or array of dates.
    grid:
        Coefficients from :func:`rinexpy.load_ocean_pole_grid` for the
        Desai equilibrium model. Omitting this retains the library's
        older approximate three-coefficient formula for compatibility.
        Use the grid for precise positioning.
    convention:
        IERS reference pole, ``"2010"`` or ``"2018"``.

    Returns
    -------
    ndarray
        ECEF displacement in metres, with shape ``epoch.shape + (3,)``.
        This is separate from the periodic loading calculated with BLQ.
    """
    lat, lon = _angles(station_ecef)
    m1, m2 = _wobble(eop, epoch, convention)
    if grid is None:
        along = m1 * math.cos(lon) + m2 * math.sin(lon)
        cross = m1 * math.sin(lon) - m2 * math.cos(lon)
        up = -0.00210 * math.sin(2 * lat) * along
        north = -0.00041 * math.cos(lat) * along
        east = -0.00041 * math.cos(lat) * cross
        enu = np.stack([east, north, up], axis=-1)
    else:
        response = _sample_ocean_grid(grid, lat, lon)
        first = m1 * 0.6870 + m2 * 0.0036
        second = m2 * 0.6870 - m1 * 0.0036
        # The grid stores up, north, east. Rotate into ECEF after applying
        # the station's complex response to each pair of wobble coordinates.
        enu = np.stack([first, second], axis=-1) @ (_SCALE * response[::-1].T)
    return enu @ _enu_rotation(lat, lon)
