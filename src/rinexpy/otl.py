"""Ocean tide loading at a GNSS station.

The direct method uses the eleven Greenwich arguments of IERS ARG2
with BLQ displacement amplitudes in metres and positive phase lags.
It omits the nodal and other minor constituents estimated by admittance
interpolation in the full 342-constituent IERS HARDISP model.

See https://barre.oso.chalmers.se/loading/BLQ_phases.html and
https://iers-conventions.obspm.fr/content/chapter7/software/ARG2.F
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from ._io import opener
from .geodesy import _enu_rotation, ecef_to_lla
from .gpstime import _datetime_ns

_OTL_NAMES = ("M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1", "Mf", "Mm", "Ssa")
# Schwiderski angular frequencies in radians per UTC second, in BLQ order.
_SPEED = 1e-4 * np.array(
    [
        1.40519,
        1.45444,
        1.37880,
        1.45842,
        0.72921,
        0.67598,
        0.72523,
        0.64959,
        0.053234,
        0.026392,
        0.003982,
    ]
)
_DAY_NS = 86_400_000_000_000
_ORIGIN = np.datetime64("1974-12-31", "D").astype(np.int64)


_BLQ_FIELDS = ("amp_radial", "amp_west", "amp_south", "phase_radial", "phase_west", "phase_south")


def read_blq(path) -> dict[str, dict[str, Any]]:
    """Read station displacement coefficients from a Scherneck BLQ file.

    Parameters
    ----------
    path:
        Path (including compressed files) or text stream. The standard
        station line is a bare identifier followed by optional ``$$``
        comments. Comment-only station labels are also supported.

    Returns
    -------
    dict
        Each station maps to six arrays, ``amp_radial``, ``amp_west``,
        ``amp_south`` in metres and the corresponding ``phase_*`` values
        in degrees of lag relative to Greenwich. The 11 columns are M2,
        S2, N2, K2, K1, O1, P1, Q1, Mf, Mm and Ssa.

    Raises
    ------
    ValueError
        For missing, duplicate or incomplete stations, invalid numbers
        or an incompatible declared column order.
    """
    stations: dict[str, dict[str, Any]] = {}
    name = hint = ""
    rows: list[list[float]] = []
    with opener(path) as stream:
        for number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("$$"):
                comment = line[2:].strip()
                if ("GRAVITY" in comment.upper() and "OCEAN LOADING" in comment.upper()) or (
                    comment.upper().startswith("AMPLITUDES (")
                    and comment.upper() != "AMPLITUDES (M)"
                ):
                    raise ValueError(f"BLQ line {number}: expected displacement in metres")
                if comment.upper().startswith("COLUMN ORDER:"):
                    order = comment.partition(":")[2].upper().split()
                    if order != [label.upper() for label in _OTL_NAMES]:
                        raise ValueError(f"BLQ line {number}: unsupported column order")
                # A standard station name always wins over comments such
                # as "$$ RADIAL" or a model identifier in the header.
                token = comment.partition(",")[0].strip()
                if len(token.split()) == 1 and token.upper() != "RADIAL":
                    hint = token
                continue
            fields = line.split()
            if len(fields) == 1 and not name and not rows:
                name = fields[0]
                continue
            if not rows:
                name = name or hint
                if not name:
                    raise ValueError(f"BLQ line {number}: missing station name")
                if name in stations:
                    raise ValueError(f"BLQ line {number}: duplicate station {name}")
            if len(fields) != 11:
                raise ValueError(f"BLQ line {number}: expected 11 columns for {name}")
            try:
                row = [float(value) for value in fields]
            except ValueError as exc:
                raise ValueError(f"BLQ line {number}: invalid number for {name}") from exc
            if not np.isfinite(row).all():
                raise ValueError(f"BLQ line {number}: non-finite coefficient for {name}")
            rows.append(row)
            if len(rows) == 6:
                stations[name] = dict(zip(_BLQ_FIELDS, np.asarray(rows), strict=True))
                name = hint = ""
                rows.clear()
    if name:
        raise ValueError(f"incomplete BLQ station {name}, expected six rows")
    if not stations:
        raise ValueError("no station blocks found in BLQ file")
    return stations


@lru_cache(maxsize=32)
def _midnight(day: int) -> np.ndarray:
    """Greenwich phases at 0h, shared by all observations on the UTC day."""
    # Julian centuries from 1900 Jan 0.5. Compute the small time-of-day
    # part separately to avoid losing fractional seconds in a Julian date.
    t = (27392.500528 + (day - int(_ORIGIN)) * 1.000000035) / 36525.0
    sun = 279.69668 + t * (36000.768930485 + t * 0.000303)
    moon = 270.434358 + t * (481267.88314137 + t * (-0.001133 + t * 1.9e-6))
    perigee = 334.329653 + t * (4069.0340329577 - t * (0.010325 + t * 1.2e-5))

    # Daily waves are sine terms. K1 also has the opposite sign to O1,
    # P1 and Q1 in the tidal potential. Fold both effects into the angle.
    m2 = 2 * (sun - moon)
    mm = moon - perigee
    k1 = sun + 90
    o1 = m2 - k1
    midnight = np.array([m2, 0, m2 - mm, 2 * sun, k1, o1, -k1, o1 - mm, 2 * moon, mm, 2 * sun])
    # Retain ARG2's rounded degree conversion to reproduce its predictions
    # for the unreduced longitudes, which can exceed half a million degrees.
    return (midnight * 0.0174532925199) % (2 * np.pi)


def _greenwich(ns: np.ndarray) -> np.ndarray:
    """Compute the eleven BLQ arguments in radians for a block of UTC times."""
    if ns.ndim == 0:
        day, tick = divmod(int(ns), _DAY_NS)
        if day < _ORIGIN - 364:
            raise ValueError("BLQ epochs must be valid UTC dates from 1974 onwards")
        return _midnight(day) + (tick * 1e-9) * _SPEED
    days, ticks = np.divmod(ns, _DAY_NS)
    first = int(days.min())
    if first < _ORIGIN - 364:
        raise ValueError("BLQ epochs must be valid UTC dates from 1974 onwards")
    result = (ticks * 1e-9)[:, None] * _SPEED
    if first == days.max():
        result += _midnight(first)
    else:
        unique, inverse = np.unique(days, return_inverse=True)
        result += np.stack([_midnight(int(d)) for d in unique])[inverse]
    return result


def _coefficients(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Check values and dimensions before mixing directional components."""
    try:
        values = np.asarray([entry[key] for key in _BLQ_FIELDS], dtype=float)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("expected six BLQ displacement rows") from exc
    if values.shape != (6, 11) or not np.isfinite(values).all():
        raise ValueError("expected six rows of 11 finite BLQ coefficients")
    return values[:3], np.deg2rad(values[3:])


def ocean_tide_loading_displacement(
    blq_entry: dict[str, Any],
    epoch,
    *,
    constituents: int = 11,
) -> np.ndarray:
    """Local (east, north, up) ocean-tide-loading displacement at UTC epochs.

    The Scherneck convention is

        d_radial(t) = sum_j A_r,j * cos(theta_j(t) - phi_r,j)
        d_west(t)   = sum_j A_w,j * cos(theta_j(t) - phi_w,j)
        d_south(t)  = sum_j A_s,j * cos(theta_j(t) - phi_s,j)

    where ``theta_j`` is the constituent's Doodson argument in radians.
    The result is returned in ENU (east, north, up) by flipping the sign
    on the west and south components.

    Parameters
    ----------
    blq_entry:
        One station entry as returned by :func:`read_blq`.
    epoch:
        UTC epoch or array of times from 1974 onwards, given as
        ``datetime`` or ``numpy.datetime64``.

    constituents:
        Use the 11 directly measured constituents (default) or the expanded
        342-line spectrum (``uv sync --extra ocean``, GPS era only). The
        latter uses IERS-style complex admittance interpolation and the
        tidal potential catalogue distributed with pyhardisp.

    Returns
    -------
    ndarray
        ENU displacements in metres with shape ``epoch.shape + (3,)``.
    """
    amplitude, phase = _coefficients(blq_entry)
    ns = _datetime_ns(epoch, utc=True)
    if constituents not in (11, 342):
        raise ValueError("constituents must be 11 or 342")
    if ns.ndim == 0 and constituents == 11:
        radial, west, south = np.sum(amplitude * np.cos(_greenwich(ns) - phase), axis=1)
        return np.array([-west, -south, radial])

    # Rotate the three sets of phase lags into sine/cosine coefficients
    # once. All epochs then share one pair of trigonometric evaluations.
    enu = amplitude[[1, 2, 0]] * np.array([[-1], [-1], [1]])
    lags = phase[[1, 2, 0]]
    cosine = (enu * np.cos(lags)).T
    sine = (enu * np.sin(lags)).T
    if constituents == 342:
        from ._ocean_spectrum import expanded_loading

        return expanded_loading(ns, cosine, sine)
    result = np.empty((ns.size, 3))
    times = ns.ravel()
    for start in range(0, times.size, 4096):
        block = slice(start, start + 4096)
        theta = _greenwich(times[block])
        result[block] = np.cos(theta) @ cosine + np.sin(theta) @ sine
    return result.reshape((*ns.shape, 3))


def ocean_tide_loading_ecef(
    blq_entry: dict[str, Any],
    station_ecef,
    epoch,
    *,
    constituents: int = 11,
) -> np.ndarray:
    """ECEF ocean-tide-loading displacement at a station.

    Computes the ENU displacement via :func:`ocean_tide_loading_displacement`
    then rotates into ECEF using the station's geodetic latitude /
    longitude.

    Parameters
    ----------
    blq_entry:
        Station entry from :func:`read_blq`.
    station_ecef:
        ``(3,)`` station position in meters ECEF.
    epoch:
        UTC epoch or array of epochs from 1974 onwards.

    constituents:
        Use the 11 directly measured constituents (default) or the expanded
        342-line spectrum (``uv sync --extra ocean``, GPS era only). The
        latter uses IERS-style complex admittance interpolation and the
        tidal potential catalogue distributed with pyhardisp.

    Returns
    -------
    ndarray
        ECEF displacements in metres with shape ``epoch.shape + (3,)``.
    """
    station = np.asarray(station_ecef, dtype=float)
    if station.shape != (3,) or not np.isfinite(station).all() or not station.any():
        raise ValueError("station_ecef must be a finite nonzero XYZ vector")
    lat, lon, _ = ecef_to_lla(station[0], station[1], station[2])
    enu = ocean_tide_loading_displacement(blq_entry, epoch, constituents=constituents)
    # Rotate a displacement vector directly. Adding millimetres to a
    # geocentric coordinate and subtracting it again loses small terms.
    return enu @ _enu_rotation(np.deg2rad(lat), np.deg2rad(lon))


__all__ = [
    "ocean_tide_loading_displacement",
    "ocean_tide_loading_ecef",
    "read_blq",
]
