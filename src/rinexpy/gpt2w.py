"""GPT2w surface meteorology and VMF1 coefficients.

Load an official ``gpt2_5w.grd`` (5°) or ``gpt2_1w.grd`` (1°) file from
https://vmf.geo.tuwien.ac.at/codes/ once with :func:`load_gpt2w_grid`.
The empirical model uses annual and semiannual harmonics of pressure,
temperature, humidity and mapping coefficients. Grid heights refer to
the geoid. Station heights refer to the ellipsoid.

References include Böhm et al. (2015), doi:10.1007/s10291-014-0403-7,
and TU Wien ``gpt2_1w.f`` and ``gpt2_5w.m``.
"""

from __future__ import annotations

import math
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from . import _native

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike

_STANDARD = "gpt2w"
_LEGACY = "legacy"
_J2000 = datetime(2000, 1, 1, 12)
_FIELDS = (
    "pressure_hpa",
    "temperature_k",
    "e_hpa",
    "a_h",
    "a_w",
    "T_lapse",
    "undulation_m",
    "weighted_mean_temperature_k",
    "water_vapor_decrease_factor",
)


def _layout(first: np.ndarray) -> str:
    """Recognize older custom grids that put undulation and height first."""
    if abs(first[0]) < 1000 and 0 < first[2] <= 2000 and 100 <= first[7] <= 500:
        return _LEGACY
    return _STANDARD


def load_gpt2w_grid(path: Path | str) -> dict:
    """Read a complete rectangular GPT2w grid.

    The result contains ``lat`` (north to south), ``lon`` (ascending),
    ``resolution_deg``, ``layout`` and ``data``. The last dimension of
    ``data`` retains the 42 raw fields after latitude and longitude.
    The official ordering starts with pressure in Pa. Older custom grids
    starting with undulation, reference height and pressure in hPa
    remain readable. Duplicate or missing cells raise ValueError.
    """
    import numpy as np

    source = Path(path).expanduser()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="loadtxt: input contained no data")
        rows = np.loadtxt(source, comments="%", ndmin=2)
    if not rows.size or rows.shape[1] not in (44, 46) or not np.isfinite(rows).all():
        raise ValueError("GPT2w requires finite latitude, longitude and 42 data fields per cell")
    layout = _layout(rows[0, 2:])
    if layout == _STANDARD and rows.shape[1] != 44:
        raise ValueError("official GPT2w rows require 44 columns including latitude and longitude")
    lat, i = np.unique(rows[:, 0], return_inverse=True)
    lon, j = np.unique(rows[:, 1], return_inverse=True)
    if lat[0] < -90 or lat[-1] > 90 or lon[-1] - lon[0] >= 360:
        raise ValueError("invalid GPT2w latitude or longitude coverage")
    if lat.size * lon.size != len(rows):
        raise ValueError("GPT2w requires a complete rectangular grid")
    for axis in (lat, lon):
        if axis.size > 1 and not np.allclose(np.diff(axis), axis[1] - axis[0], atol=1e-9, rtol=0):
            raise ValueError("GPT2w requires regular grid spacing")
    order = (lat.size - 1 - i) * lon.size + j
    if not (np.bincount(order, minlength=len(rows)) == 1).all():
        raise ValueError("duplicate GPT2w coordinates")
    data = np.empty((lat.size * lon.size, 42))
    data[order] = rows[:, 2:44]
    return {
        "resolution_deg": float(lat[1] - lat[0]) if lat.size > 1 else 0.0,
        "lat": lat[::-1],
        "lon": lon,
        "data": data.reshape(lat.size, lon.size, 42),
        "layout": layout,
    }


def _seasonal(mean: float, a1: float, b1: float, a2: float, b2: float, doy: float) -> float:
    """Evaluate one set of harmonics with day 1 as the phase origin."""
    theta = (doy - 1) / 365.25 * math.tau
    return (
        mean
        + a1 * math.cos(theta)
        + b1 * math.sin(theta)
        + a2 * math.cos(2 * theta)
        + b2 * math.sin(2 * theta)
    )


def _elapsed_days(epoch: datetime | np.datetime64 | float) -> float:
    import numpy as np

    if isinstance(epoch, datetime):
        if epoch.tzinfo is not None:
            epoch = epoch.astimezone(UTC).replace(tzinfo=None)
        return (epoch - _J2000).total_seconds() / 86400.0
    if isinstance(epoch, np.datetime64):
        if np.isnat(epoch):
            return math.nan
        midnight = epoch.astype("datetime64[D]")
        days = (midnight - np.datetime64("2000-01-01")) / np.timedelta64(1, "D")
        return float(days - 0.5 + (epoch - midnight) / np.timedelta64(1, "D"))
    return float(epoch) - 1.0


def _bracket(axis: np.ndarray, coordinate: float, *, longitude: bool, polar: bool):
    """Return two adjacent cell indices and the weight of the second."""
    count = len(axis)
    if count == 1:
        return 0, 0, 0.0
    first = float(axis[0])
    step = float(axis[1]) - first
    if not step or not math.isfinite(step):
        raise ValueError("invalid GPT2w grid spacing")
    wrap = longitude and math.isclose(abs(step) * count, 360.0)
    if longitude and not wrap:
        # Choose the representation closest to a regional grid.
        center = 0.5 * (first + float(axis[-1]))
        coordinate = center + (coordinate - center + 180.0) % 360.0 - 180.0
    index = (coordinate - first) / step
    if wrap:
        index %= count
        if index == count:  # a tiny negative index can round up in modulo
            index = 0.0
    else:
        index = max(0.0, min(count - 1.0, index))
    if polar:
        nearest = math.floor(index + 0.5) % count
        return nearest, nearest, 0.0
    left = math.floor(index)
    right = (left + 1) % count if wrap else min(left + 1, count - 1)
    return left, right, index - left


def _legacy_rows(cells: np.ndarray) -> np.ndarray:
    """Convert geoid-first input to the official Pa, g/kg and per-km scales."""
    import numpy as np

    rows = np.empty((4, 42))
    rows[:, :5] = cells[:, 2:7] * 100
    rows[:, 5:10] = cells[:, 7:12]
    rows[:, 10:20] = cells[:, 12:22] * 1000
    rows[:, 20:22] = cells[:, :2]
    rows[:, 22:32] = cells[:, 32:42] * 1000
    rows[:, 32:37] = cells[:, 27:32]
    rows[:, 37:42] = cells[:, 22:27]
    return rows


def _surface(
    rows: np.ndarray,
    wy: float,
    wx: float,
    days: float,
    height: float,
    seasonal: bool,
) -> np.ndarray:
    """Reduce each cell to station height *before* spatial interpolation."""
    import numpy as np

    theta = days / 365.25 * math.tau
    if seasonal:
        basis = np.array(
            [1.0, math.cos(theta), math.sin(theta), math.cos(2 * theta), math.sin(2 * theta)]
        )
    else:
        basis = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    p, t, q, lapse = (rows[:, :20].reshape(4, 4, 5) @ basis).T
    ah, aw, decrease, tm = (rows[:, 22:42].reshape(4, 4, 5) @ basis).T
    undulation, grid_height = rows[:, 20], rows[:, 21]
    q = q / 1000.0
    lapse = lapse / 1000.0
    dh = height - undulation - grid_height
    # Pressure at the target height uses the cell's virtual temperature.
    # The vapour pressure exponent follows Askne and Nordius (1987).
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        temperature = t + lapse * dh
        virtual = t * (1.0 + 0.6077 * q)
        ratio = np.exp(-(9.80665 * 0.028965) / (8.3143 * virtual) * dh)
        pressure = p * ratio / 100.0
        vapor = q * p / (0.622 + 0.378 * q) / 100.0 * ratio ** (decrease + 1)
        values = np.stack(
            (
                pressure,
                temperature,
                vapor,
                ah / 1000,
                aw / 1000,
                lapse,
                undulation,
                tm,
                decrease,
            )
        )
        north = values[:, 0] * (1 - wx) + values[:, 1] * wx
        south = values[:, 2] * (1 - wx) + values[:, 3] * wx
        return north * (1 - wy) + south * wy


def gpt2w(
    grid: dict,
    lat_deg: float,
    lon_deg: float,
    epoch: datetime | np.datetime64 | float,
    altitude_m: float = 0.0,
    *,
    seasonal: bool = True,
) -> dict:
    """Evaluate surface weather and VMF1 coefficients at a geodetic point.

    ``grid`` comes from :func:`load_gpt2w_grid`. Supply latitude and
    longitude in degrees and **ellipsoidal** station height in metres.
    Longitude wraps on global grids. In the polar caps the nearest cell
    supplies the model, as in TU Wien's reference implementation.

    Prefer a datetime or numpy.datetime64 for ``epoch``. The seasonal
    phase uses elapsed days since J2000 noon (MJD 51544.5), including the
    fractional day. A timezone-aware value is converted to UTC. Naive
    dates use the supplied time scale. Numeric day-of-year inputs retain
    the legacy approximation with day 1 at phase zero. Set
    ``seasonal=False`` for the mean field.

    Returns pressure and water vapour pressure in hPa (``pressure_hpa``,
    ``e_hpa``), ``temperature_k`` and ``weighted_mean_temperature_k`` in
    kelvin, ``T_lapse`` in K/m, ``undulation_m`` in metres, dimensionless
    ``a_h`` and ``a_w`` for VMF1 and ``water_vapor_decrease_factor``.
    """
    import numpy as np

    lat, lon, height = float(lat_deg), float(lon_deg), float(altitude_m)
    days = _elapsed_days(epoch)
    if not -90.0 <= lat <= 90.0 or not all(map(math.isfinite, (lon, height, days))):
        raise ValueError("GPT2w requires finite coordinates, dates and latitude in [-90, 90]")
    lat_axis, lon_axis = grid["lat"], grid["lon"]
    data = np.asarray(grid["data"])
    if (
        data.ndim != 3
        or data.shape[:2] != (len(lat_axis), len(lon_axis))
        or not data.size
        or data.shape[2] not in (42, 44)
    ):
        raise ValueError("GPT2w cell dimensions do not match the coordinate axes")
    layout = grid.get("layout")
    if layout is None:
        layout = _layout(data[0, 0])
    if layout not in (_STANDARD, _LEGACY):
        raise ValueError("unknown GPT2w grid layout")
    half_step = abs(float(lat_axis[1]) - float(lat_axis[0])) / 2 if len(lat_axis) > 1 else 0.0
    polar = abs(lat) >= 90.0 - half_step
    i0, i1, wy = _bracket(lat_axis, lat, longitude=False, polar=polar)
    j0, j1, wx = _bracket(lon_axis, lon, longitude=True, polar=polar)
    if (
        _native.gpt2w_surface is not None
        and data.dtype == np.float64
        and data.flags.c_contiguous
        and data.flags.aligned
    ):
        result = _native.gpt2w_surface(
            data, i0, i1, j0, j1, wy, wx, days, height, bool(seasonal), layout == _LEGACY
        )
    else:
        # Cast only the four cells, even for a full single-precision grid.
        cells = np.asarray(data[[i0, i0, i1, i1], [j0, j1, j0, j1]], dtype=float)
        if layout == _LEGACY:
            cells = _legacy_rows(cells)
        result = _surface(cells, wy, wx, days, height, seasonal).tolist()
    if not all(map(math.isfinite, result)) or result[0] <= 0 or result[1] <= 0:
        raise ValueError("invalid GPT2w result for this grid and station height")
    return dict(zip(_FIELDS, result, strict=True))


# Refractivity constants from TU Wien's asknewet.f, in K/hPa and K²/hPa.
_K2_PRIME = 64.79 - 77.604 * 18.0152 / 28.9644
_K3 = 377600.0


def _met_input(value: ArrayLike, *, lower: float = 0.0, strict: bool = False) -> float | np.ndarray:
    """Keep invalid or missing measurements out of the adjacent samples."""
    import numpy as np

    if isinstance(value, (float, int, np.floating, np.integer)):
        x = float(value)
        valid = x > lower if strict else x >= lower
        return x if math.isfinite(x) and valid else math.nan
    values = np.asarray(value, dtype=float)
    if np.ma.isMaskedArray(value):
        values = np.where(np.ma.getmaskarray(value), np.nan, values)
    valid_array = values > lower if strict else values >= lower
    return np.where(np.isfinite(values) & valid_array, values, np.nan)


def askne_nordius_zwd(
    e_hpa: ArrayLike,
    weighted_mean_temperature_k: ArrayLike,
    water_vapor_decrease_factor: ArrayLike,
) -> float | np.ndarray:
    """Model zenith wet delay in metres from vapour pressure and profile data.

    Supply surface water vapour pressure in hPa, the water-vapour-weighted
    mean temperature of the air column in kelvin and the dimensionless
    decrease factor. The three arguments use the corresponding fields of
    :func:`gpt2w`. Those fields give a climatological estimate. An observed
    surface vapour pressure may also be supplied.

    Scalars return a float. Arrays follow NumPy broadcasting. Missing or
    nonfinite inputs, negative pressure, nonpositive temperature and a
    decrease factor of -1 or less give NaN for the affected samples.

    Implements Askne and Nordius (1987), Eq. 22, with the constants used
    in https://vmf.geo.tuwien.ac.at/codes/asknewet.f.

    >>> round(askne_nordius_zwd(10.9621, 273.8720, 2.8071), 4)
    0.1176
    """
    import numpy as np

    e = _met_input(e_hpa)
    tm = _met_input(weighted_mean_temperature_k, strict=True)
    decrease = _met_input(water_vapor_decrease_factor, lower=-1.0, strict=True)
    rd = 8.3143 / 0.028965  # specific gas constant of dry air, J/(kg K)
    delay = 1e-6 * (_K2_PRIME + _K3 / tm) * rd / (decrease + 1.0) / 9.80665 * e
    return delay if isinstance(delay, np.ndarray) else float(delay)


def precipitable_water_vapor(
    zwd_m: ArrayLike,
    weighted_mean_temperature_k: ArrayLike,
    *,
    refractivity: Literal["tu_wien", "bevis"] = "tu_wien",
) -> float | np.ndarray:
    """Convert GNSS zenith wet delay in metres to precipitable water in mm.

    Supply the full wet component, for example ``zwd_m`` from
    ``ppp_solve(..., estimate_zwd=True)``. A total delay includes dry air
    and must have its hydrostatic component removed first. The second
    input is the vapour-weighted temperature of the atmospheric column
    in kelvin. A measured profile is preferable when available.
    :func:`gpt2w` provides a climatological approximation.

    The result is the equivalent liquid water depth in millimetres,
    numerically equal to integrated water vapour in kg/m² for a liquid
    density of 1000 kg/m³. The water vapour gas constant is 461.5 J/(kg K).
    The default refractivity constants match :func:`askne_nordius_zwd`.
    Choose ``refractivity="bevis"`` for 22.1 K/hPa and 373900 K²/hPa
    as used by Sun et al. (2021), doi:10.5194/amt-14-2529-2021, Eqs. 1 and 2.

    Arrays broadcast. Missing or nonfinite inputs, negative delays and
    nonpositive temperatures produce NaN at the affected samples.

    >>> round(precipitable_water_vapor(0.117595, 273.872), 2)
    18.26
    """
    import numpy as np

    if refractivity == "tu_wien":
        k2p, k3 = _K2_PRIME, _K3
    elif refractivity == "bevis":
        k2p, k3 = 22.1, 373900.0
    else:
        raise ValueError("refractivity must be 'tu_wien' or 'bevis'")
    delay = _met_input(zwd_m)
    tm = _met_input(weighted_mean_temperature_k, strict=True)
    # 10^6 for refractivity and 100 Pa/hPa for the empirical constants.
    water = 1e8 * delay / (461.5 * (k2p + k3 / tm))
    return water if isinstance(water, np.ndarray) else float(water)


__all__ = ["askne_nordius_zwd", "gpt2w", "load_gpt2w_grid", "precipitable_water_vapor"]
