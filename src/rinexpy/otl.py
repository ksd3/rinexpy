"""Ocean tide loading station displacement (IERS Conventions 2010 section 7.1.2).

When the open ocean redistributes mass with the diurnal and semidiurnal
tides, the elastic loading deforms the nearby crust. At coastal stations
the resulting station displacement can reach 5 cm radial; even at inland
sites it's typically 1-2 cm. Sub-cm PPP needs the correction applied.

The standard input is a Scherneck "BLQ" file produced by the Onsala
ocean-tide loading service (`http://holt.oso.chalmers.se/loading/`) for
a given station. The file lists, for each of 11 main tidal constituents,
the (radial, west, south) amplitude in meters and Greenwich phase lag
in degrees. The displacement at any epoch is then the harmonic sum

    d_c(t) = sum_j A_cj * cos(theta_j(t) - phi_cj)

where the constituent argument ``theta_j(t)`` is built from the same
Brown / Bretagnon fundamental arguments used by the solid-earth step-2
tide code (see :mod:`rinexpy.tides`). This module ships the 11-
constituent "short list" model used by HARDISP without the admittance
spline interpolation to 71 sub-constituents — accuracy is at the few-mm
level which is adequate for static PPP at non-extreme coastal sites.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._io import opener
from .tides import (
    _fractional_hours_ut,
    _step2_fundamental_arguments,
    _t_centuries_tt,
)

# Scherneck convention: 11 tidal constituents in the canonical order
# (M2, S2, N2, K2, K1, O1, P1, Q1, Mf, Mm, Ssa). Each row gives the
# coefficients of (TAU, S, H, P, ZNS, PS) for that constituent's
# Doodson argument, with TAU the lunar hour angle and (S, H, P, ZNS, PS)
# the slow Bretagnon mean elements.
_OTL_NAMES = ("M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1", "Mf", "Mm", "Ssa")
_OTL_ARG_COEFS = np.array([
    (2,  0,  0,  0,  0,  0),   # M2
    (2,  2, -2,  0,  0,  0),   # S2
    (2, -1,  0,  1,  0,  0),   # N2
    (2,  2,  0,  0,  0,  0),   # K2
    (1,  0,  0,  0,  0,  0),   # K1
    (1, -2,  0,  0,  0,  0),   # O1
    (1,  0, -2,  0,  0,  0),   # P1
    (1, -3,  0,  1,  0,  0),   # Q1
    (0,  2,  0,  0,  0,  0),   # Mf
    (0,  1,  0, -1,  0,  0),   # Mm
    (0,  0,  2,  0,  0,  0),   # Ssa
], dtype=float)


_BLQ_FIELDS = (
    "amp_radial", "amp_west", "amp_south", "phase_radial", "phase_west", "phase_south"
)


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
                    comment.upper().startswith("AMPLITUDES (") and comment.upper() != "AMPLITUDES (M)"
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


def ocean_tide_loading_displacement(
    blq_entry: dict[str, Any],
    epoch,
) -> np.ndarray:
    """Local (east, north, up) ocean-tide-loading displacement at an epoch.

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
        Observation epoch (``datetime`` or ``numpy.datetime64``).

    Returns
    -------
    ndarray
        ``(3,)`` ENU displacement in meters.
    """
    t = _t_centuries_tt(epoch)
    fhr = _fractional_hours_ut(epoch)
    S, H, P, ZNS, PS, TAU = _step2_fundamental_arguments(t, fhr)
    elements = np.array([TAU, S, H, P, ZNS, PS])
    theta_deg = _OTL_ARG_COEFS @ elements    # (11,)
    theta = np.radians(theta_deg)

    radial = float(np.sum(
        blq_entry["amp_radial"]
        * np.cos(theta - np.radians(blq_entry["phase_radial"]))
    ))
    west = float(np.sum(
        blq_entry["amp_west"]
        * np.cos(theta - np.radians(blq_entry["phase_west"]))
    ))
    south = float(np.sum(
        blq_entry["amp_south"]
        * np.cos(theta - np.radians(blq_entry["phase_south"]))
    ))
    return np.array([-west, -south, radial])


def ocean_tide_loading_ecef(
    blq_entry: dict[str, Any],
    station_ecef,
    epoch,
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
        Observation epoch.

    Returns
    -------
    ndarray
        ``(3,)`` ECEF displacement in meters.
    """
    from .geodesy import enu_to_ecef
    station = np.asarray(station_ecef, dtype=float)
    enu = ocean_tide_loading_displacement(blq_entry, epoch)
    return enu_to_ecef(enu, station) - station


__all__ = [
    "ocean_tide_loading_displacement",
    "ocean_tide_loading_ecef",
    "read_blq",
]
