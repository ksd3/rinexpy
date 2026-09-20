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
