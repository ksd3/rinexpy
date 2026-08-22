"""Solid-earth tide station displacement (IERS Conventions 2010).

Use :func:`solid_earth_tides` for a full station time series including
frequency-dependent terms. The original :func:`solid_earth_tide_displacement`
provides the simpler nominal degree-2 model described below.

For sub-cm Precise Point Positioning the station coordinates need to be
corrected for the tidal deformation of the Earth's crust under the
direct attraction of the sun and the moon. The dominant degree-2
contribution (IERS Conventions 2010 section 7.1.1) is:

    dr = sum over body in (sun, moon) of
         (GM_body / GM_Earth) * r^4 / R_body^3
         * { h2 * (3/2 * (R_hat . r_hat)^2 - 1/2) * r_hat
            + 3 * l2 * (R_hat . r_hat) * (R_hat - (R_hat . r_hat) * r_hat) }

with ``h2 = 0.6078`` (degree-2 Love number, radial) and
``l2 = 0.0847`` (degree-2 Shida number, horizontal). The peak vertical
displacement is ~30-50 cm at mid-latitudes; the horizontal component
is ~5 cm.

This module ships the geometry helper plus low-precision sun and moon
ECEF positions (~ 1 arcmin and ~ few hundred km accurate respectively,
which is plenty for a model whose internal precision is mm-class).
Callers that want higher accuracy should pass their own
``sun_ecef`` / ``moon_ecef`` from a JPL ephemeris or astropy.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
from numpy.typing import ArrayLike

from .gpstime import _datetime_ns, leap_seconds_at, utc_to_gpst

#: Gravitational parameters (m^3 / s^2) and Earth radius (m), WGS-84-ish.
GM_SUN = 1.32712442099e20
GM_MOON = 4.9048695e12
GM_EARTH = 3.986004418e14
R_EARTH = 6378137.0

#: Degree-2 Love + Shida numbers from IERS Conventions 2010.
H2_LOVE = 0.6078
L2_SHIDA = 0.0847


def _julian_date(epoch) -> float:
    """Julian date (UTC days from 4713 BC noon TT) of a datetime."""
    if isinstance(epoch, np.datetime64):
        epoch = epoch.astype("datetime64[us]").tolist()
    if epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=UTC)
    epoch_utc = epoch.astimezone(UTC)
    y = epoch_utc.year
    m = epoch_utc.month
    seconds = epoch_utc.second + 1e-6 * epoch_utc.microsecond
    d = epoch_utc.day + (epoch_utc.hour + (epoch_utc.minute + seconds / 60.0) / 60.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    A = y // 100
    B = 2 - A + A // 4
    return math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + B - 1524.5


def _body_days(epoch: datetime | ArrayLike) -> float | np.ndarray:
    """UTC Julian days for approximate body ephemerides."""
    if isinstance(epoch, (datetime, np.datetime64)):
        if isinstance(epoch, np.datetime64) and np.isnat(epoch):
            raise ValueError("body epochs must be valid UTC times")
        return _julian_date(epoch)
    ns = _datetime_ns(epoch, utc=True)
    if np.isnat(ns.view("datetime64[ns]")).any():
        raise ValueError("body epochs must be valid UTC times")
    return 2440587.5 + ns / 86_400_000_000_000.0


def _gmst_rad(jd: float | np.ndarray) -> float | np.ndarray:
    """Greenwich Mean Sidereal Time (radians) at the given Julian date."""
    T = (jd - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * T * T
        - 6.2e-6 * T * T * T
    )
    return (gmst_sec / 86400.0 * 2.0 * math.pi) % (2.0 * math.pi)


def _eci_to_ecef(pos_eci: np.ndarray, jd: float | np.ndarray) -> np.ndarray:
    """Rotate a position from ECI to ECEF by GMST around z."""
    gmst = _gmst_rad(jd)
    if isinstance(gmst, np.ndarray):
        c, s = np.cos(gmst), np.sin(gmst)
    else:
        c, s = math.cos(gmst), math.sin(gmst)
    x, y, z = pos_eci
    if pos_eci.ndim == 1:
        return np.array([c * x + s * y, c * y - s * x, z])
    return np.stack((c * x + s * y, c * y - s * x, z), axis=-1)


def sun_position_ecef(epoch) -> np.ndarray:
    """Approximate sun ECEF position in meters (~ 1 arcmin accurate).

    Uses the Vallado low-precision formula, accurate to within a few
    arcminutes through 2050. Input is a UTC datetime or array of UTC
    instants. The result has the same leading shape and a final XYZ axis.
    """
    jd = _body_days(epoch)
    trig = np if isinstance(jd, np.ndarray) else math
    T = (jd - 2451545.0) / 36525.0
    lambda_M = trig.radians(280.460 + 36000.771 * T)
    M = trig.radians(357.5291092 + 35999.05034 * T)
    lambda_ec = lambda_M + trig.radians(
        1.914666471 * trig.sin(M) + 0.019994643 * trig.sin(2.0 * M)
    )
    r_au = (
        1.000140612
        - 0.016708617 * trig.cos(M)
        - 0.000139589 * trig.cos(2.0 * M)
    )
    r_m = r_au * 1.495978707e11
    eps = trig.radians(23.439291 - 0.0130042 * T)
    x = r_m * trig.cos(lambda_ec)
    y = r_m * trig.cos(eps) * trig.sin(lambda_ec)
    z = r_m * trig.sin(eps) * trig.sin(lambda_ec)
    return _eci_to_ecef(np.array([x, y, z]), jd)


def moon_position_ecef(epoch) -> np.ndarray:
    """Approximate moon ECEF position in meters (~ few hundred km accurate).

    Six-term harmonic series for ecliptic longitude / latitude / parallax,
    from Vallado. Input is a UTC datetime or array of UTC instants. The
    result has the same leading shape and a final XYZ axis.
    """
    jd = _body_days(epoch)
    trig = np if isinstance(jd, np.ndarray) else math
    T = (jd - 2451545.0) / 36525.0
    lambda_ec = trig.radians(
        218.32 + 481267.8813 * T
        + 6.29 * trig.sin(trig.radians(134.9 + 477198.85 * T))
        - 1.27 * trig.sin(trig.radians(259.2 - 413335.38 * T))
        + 0.66 * trig.sin(trig.radians(235.7 + 890534.23 * T))
        + 0.21 * trig.sin(trig.radians(269.9 + 954397.70 * T))
        - 0.19 * trig.sin(trig.radians(357.5 + 35999.05 * T))
        - 0.11 * trig.sin(trig.radians(186.6 + 966404.05 * T))
    )
    beta = trig.radians(
        5.13 * trig.sin(trig.radians(93.3 + 483202.03 * T))
        + 0.28 * trig.sin(trig.radians(228.2 + 960400.87 * T))
        - 0.28 * trig.sin(trig.radians(318.3 + 6003.18 * T))
        - 0.17 * trig.sin(trig.radians(217.6 - 407332.20 * T))
    )
    parallax = trig.radians(
        0.9508
        + 0.0518 * trig.cos(trig.radians(134.9 + 477198.85 * T))
        + 0.0095 * trig.cos(trig.radians(259.2 - 413335.38 * T))
        + 0.0078 * trig.cos(trig.radians(235.7 + 890534.23 * T))
        + 0.0028 * trig.cos(trig.radians(269.9 + 954397.70 * T))
    )
    r_m = R_EARTH / trig.sin(parallax)
    eps = trig.radians(23.439291 - 0.0130042 * T)
    x = r_m * trig.cos(beta) * trig.cos(lambda_ec)
    y = r_m * (
        trig.cos(eps) * trig.cos(beta) * trig.sin(lambda_ec)
        - trig.sin(eps) * trig.sin(beta)
    )
    z = r_m * (
        trig.sin(eps) * trig.cos(beta) * trig.sin(lambda_ec)
        + trig.cos(eps) * trig.sin(beta)
    )
    return _eci_to_ecef(np.array([x, y, z]), jd)


def solid_earth_tide_displacement(
    station_ecef: np.ndarray,
    *,
    sun_ecef: np.ndarray | None = None,
    moon_ecef: np.ndarray | None = None,
    epoch: datetime | np.datetime64 | None = None,
    h2: float = H2_LOVE,
    l2: float = L2_SHIDA,
) -> np.ndarray:
    """Solid-earth tide station displacement in ECEF, in meters.

    Implements IERS Conventions 2010 section 7.1.1 step-1 degree-2:
    the radial (h2 * Legendre polynomial 2) and horizontal (l2)
    contributions from direct attraction by the sun and moon. The full
    convention has frequency-dependent step-2 corrections and small
    higher-degree terms; those are sub-mm to a few mm and are not
    included here.

    Parameters
    ----------
    station_ecef:
        ``(3,)`` station position in meters ECEF.
    sun_ecef, moon_ecef:
        Optional sun and moon ECEF positions in meters. If either is
        omitted, ``epoch`` must be given and the function falls back to
        the approximate :func:`sun_position_ecef` /
        :func:`moon_position_ecef` helpers.
    epoch:
        Observation epoch. Required if ``sun_ecef`` or ``moon_ecef`` is
        not supplied.
    h2, l2:
        Love and Shida numbers. Defaults match IERS Conventions 2010.

    Returns
    -------
    ndarray
        ``(3,)`` ECEF displacement vector in meters. Add to the nominal
        station coordinates to get the tidally-displaced position;
        subtract from observed coordinates to get the tide-free
        coordinates.

    Raises
    ------
    ValueError
        If neither (``sun_ecef`` AND ``moon_ecef``) nor ``epoch`` is
        provided.
    """
    if sun_ecef is None or moon_ecef is None:
        if epoch is None:
            raise ValueError(
                "Either pass both sun_ecef and moon_ecef, or pass epoch "
                "to fall back to the approximate body-position helpers."
            )
        if sun_ecef is None:
            sun_ecef = sun_position_ecef(epoch)
        if moon_ecef is None:
            moon_ecef = moon_position_ecef(epoch)

    r = np.asarray(station_ecef, dtype=float)
    r_norm = float(np.linalg.norm(r))
    r_hat = r / r_norm

    dr = np.zeros(3)
    for body_pos, gm_body in (
        (np.asarray(sun_ecef, dtype=float), GM_SUN),
        (np.asarray(moon_ecef, dtype=float), GM_MOON),
    ):
        body_norm = float(np.linalg.norm(body_pos))
        body_hat = body_pos / body_norm
        cos_psi = float(np.dot(body_hat, r_hat))
        factor = gm_body * r_norm ** 4 / (GM_EARTH * body_norm ** 3)
        radial = h2 * (1.5 * cos_psi * cos_psi - 0.5) * r_hat
        horizontal = 3.0 * l2 * cos_psi * (body_hat - cos_psi * r_hat)
        dr = dr + factor * (radial + horizontal)
    return dr


# IERS 2010 Conventions Table 7.3a (diurnal band) coefficients, ported
# directly from the reference Fortran STEP2DIU.F (Mathews, Dehant, Gipson
# 1997 / IERS Conventions Center). Columns:
#   (n_s, n_h, n_p, n_zns, n_ps, dR_ip, dR_op, dT_ip, dT_op)
# Phase angle theta_f = TAU + n_s*S + n_h*H + n_p*P + n_zns*ZNS + n_ps*PS,
# amplitudes in millimeters.
_STEP2_DIURNAL = np.array([
    (-3, 0, 2, 0, 0,  -0.01,  0.00,  0.00,  0.00),
    (-3, 2, 0, 0, 0,  -0.01,  0.00,  0.00,  0.00),
    (-2, 0, 1,-1, 0,  -0.02,  0.00,  0.00,  0.00),
    (-2, 0, 1, 0, 0,  -0.08,  0.00, -0.01,  0.01),
    (-2, 2,-1, 0, 0,  -0.02,  0.00,  0.00,  0.00),
    (-1, 0, 0,-1, 0,  -0.10,  0.00,  0.00,  0.00),
    (-1, 0, 0, 0, 0,  -0.51,  0.00, -0.02,  0.03),
    (-1, 2, 0, 0, 0,   0.01,  0.00,  0.00,  0.00),
    ( 0,-2, 1, 0, 0,   0.01,  0.00,  0.00,  0.00),
    ( 0, 0,-1, 0, 0,   0.02,  0.00,  0.00,  0.00),
    ( 0, 0, 1, 0, 0,   0.06,  0.00,  0.00,  0.00),
    ( 0, 0, 1, 1, 0,   0.01,  0.00,  0.00,  0.00),
    ( 0, 2,-1, 0, 0,   0.01,  0.00,  0.00,  0.00),
    ( 1,-3, 0, 0, 1,  -0.06,  0.00,  0.00,  0.00),
    ( 1,-2, 0,-1, 0,   0.01,  0.00,  0.00,  0.00),
    ( 1,-2, 0, 0, 0,  -1.23, -0.07,  0.06,  0.01),
    ( 1,-1, 0, 0,-1,   0.02,  0.00,  0.00,  0.00),
    ( 1,-1, 0, 0, 1,   0.04,  0.00,  0.00,  0.00),
    ( 1, 0, 0,-1, 0,  -0.22,  0.01,  0.01,  0.00),
    ( 1, 0, 0, 0, 0,  12.00, -0.80, -0.67, -0.03),
    ( 1, 0, 0, 1, 0,   1.73, -0.12, -0.10,  0.00),
    ( 1, 0, 0, 2, 0,  -0.04,  0.00,  0.00,  0.00),
    ( 1, 1, 0, 0,-1,  -0.50, -0.01,  0.03,  0.00),
    ( 1, 1, 0, 0, 1,   0.01,  0.00,  0.00,  0.00),
    ( 0, 1, 0, 1,-1,  -0.01,  0.00,  0.00,  0.00),
    ( 1, 2,-2, 0, 0,  -0.01,  0.00,  0.00,  0.00),
    ( 1, 2, 0, 0, 0,  -0.11,  0.01,  0.01,  0.00),
    ( 2,-2, 1, 0, 0,  -0.01,  0.00,  0.00,  0.00),
    ( 2, 0,-1, 0, 0,  -0.02,  0.00,  0.00,  0.00),
    ( 3, 0, 0, 0, 0,   0.00,  0.00,  0.00,  0.00),
    ( 3, 0, 0, 1, 0,   0.00,  0.00,  0.00,  0.00),
], dtype=float)

# IERS 2010 Conventions Table 7.3b (long-period band) coefficients, ported
# from STEP2LON.F. Note the column order differs from STEP2DIU:
#   (n_s, n_h, n_p, n_zns, n_ps, dR_ip, dT_ip, dR_op, dT_op)
# Phase angle theta_f = n_s*S + n_h*H + n_p*P + n_zns*ZNS + n_ps*PS (no TAU).
_STEP2_LONG_PERIOD = np.array([
    (0, 0, 0, 1, 0,  0.47,  0.23,  0.16,  0.07),
    (0, 2, 0, 0, 0, -0.20, -0.12, -0.11, -0.05),
    (1, 0,-1, 0, 0, -0.11, -0.08, -0.09, -0.04),
    (2, 0, 0, 0, 0, -0.13, -0.11, -0.15, -0.07),
    (2, 0, 0, 1, 0, -0.05, -0.05, -0.06, -0.03),
], dtype=float)


def _t_centuries_tt(epoch) -> float:
    """TT centuries since J2000 for a UTC epoch in the GPS era."""
    if isinstance(epoch, np.datetime64):
        epoch = epoch.astype("datetime64[us]").item()
    tt_minus_utc = 32.184 + leap_seconds_at(epoch)
    return (_julian_date(epoch) - 2451545.0 + tt_minus_utc / 86400.0) / 36525.0


def _fractional_hours_ut(epoch) -> float:
    """UT fractional hours of the day from a datetime / numpy.datetime64."""
    if isinstance(epoch, np.datetime64):
        epoch = epoch.astype("datetime64[us]").tolist()
    if epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=UTC)
    epoch = epoch.astimezone(UTC)
    return epoch.hour + epoch.minute / 60.0 + (
        epoch.second + epoch.microsecond * 1e-6
    ) / 3600.0


def _step2_fundamental_arguments(t: float | np.ndarray, fhr: float | np.ndarray):
    """Return (S, H, P, ZNS, PS, TAU) in degrees, reduced to [0, 360).

    Implements the Brown / Bretagnon mean-element series exactly as in
    STEP2DIU.F lines 119-158: ``S`` is the moon's mean longitude,
    ``H`` the sun's mean longitude, ``P`` the longitude of the moon's
    perigee, ``ZNS`` the longitude of the moon's ascending node, ``PS``
    the longitude of the sun's perigee, and ``TAU`` the lunar hour angle.
    """
    S = 218.31664563 + (481267.88194 + (-0.0014663889 + 0.00000185139 * t) * t) * t
    TAU = (
        fhr * 15.0
        + 280.4606184
        + (36000.7700536 + (0.00038793 + (-0.0000000258) * t) * t) * t
        - S
    )
    PR = (1.396971278 + (0.000308889 + (0.000000021 + 0.000000007 * t) * t) * t) * t
    S = S + PR
    H = 280.46645 + (
        36000.7697489 + (0.00030322222 + (0.000000020 + (-0.00000000654) * t) * t) * t
    ) * t
    P = 83.35324312 + (
        4069.01363525
        + (-0.01032172222 + (-0.0000124991 + 0.00000005263 * t) * t) * t
    ) * t
    ZNS = 234.95544499 + (
        1934.13626197
        + (-0.00207561111 + (-0.00000213944 + 0.00000001650 * t) * t) * t
    ) * t
    PS = 282.93734098 + (
        1.71945766667
        + (0.00045688889 + (-0.00000001778 + (-0.00000000334) * t) * t) * t
    ) * t
    return S % 360.0, H % 360.0, P % 360.0, ZNS % 360.0, PS % 360.0, TAU % 360.0


def _station_angles(station: np.ndarray) -> tuple[float, float, float]:
    """Sine and cosine of geocentric latitude and longitude in radians."""
    if station.shape != (3,) or not np.all(np.isfinite(station)):
        raise ValueError("station_ecef must be a finite XYZ vector")
    x, y, z = station
    horizontal = math.hypot(x, y)
    radius = math.hypot(horizontal, z)
    if radius == 0:
        raise ValueError("station_ecef must be nonzero")
    return z / radius, horizontal / radius, math.atan2(y, x)


def _tidal_time_arguments(epoch: datetime | ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """TT centuries and UTC hours, with enough precision near midnight."""
    ns = _datetime_ns(epoch, utc=True)
    utc = ns.view("datetime64[ns]")
    if np.isnat(utc).any():
        raise ValueError("tide epochs must be valid UTC times")
    # TAI - GPS is 19 s and TT - TAI is 32.184 s. Split whole days off
    # before converting to double to retain sub-second time resolution.
    gps_minus_utc = (np.asarray(utc_to_gpst(utc)).view(np.int64) - ns) * 1e-9
    days, ticks = np.divmod(ns, 86_400_000_000_000)
    seconds = ticks * 1e-9
    tt_days = (days - 10957.5) + (seconds + 51.184 + gps_minus_utc) / 86400
    return np.asarray(tt_days / 36525.0), np.asarray(seconds / 3600.0)


def _frequency_terms(
    station_ecef: np.ndarray,
    t: np.ndarray,
    fhr: np.ndarray,
    *,
    diurnal: bool = True,
    long_period: bool = True,
) -> np.ndarray:
    """Sum the IERS Table 7.3 constituents using a fixed local basis."""
    sp, cp, lon = _station_angles(np.asarray(station_ecef, dtype=float))
    cl, sl = math.cos(lon), math.sin(lon)
    sin_two = 2 * sp * cp
    cos_two = cp**2 - sp**2
    result = np.zeros((t.size, 3))
    # One block has <= 31 x 4096 harmonic phases. All three components
    # reuse their trigonometric functions and fundamental arguments.
    for start in range(0, t.size, 4096):
        idx = slice(start, start + 4096)
        *args, tau = _step2_fundamental_arguments(t.ravel()[idx], fhr.ravel()[idx])
        arguments = np.stack(args)
        radial, north, east = np.zeros((3, len(tau)))
        if diurnal:
            table = _STEP2_DIURNAL
            phase = np.deg2rad(table[:, :5] @ arguments + tau) + lon
            sine, cosine = np.sin(phase), np.cos(phase)
            radial += sin_two * (table[:, 5] @ sine + table[:, 6] @ cosine)
            north += cos_two * (table[:, 7] @ sine + table[:, 8] @ cosine)
            east += sp * (table[:, 7] @ cosine - table[:, 8] @ sine)
        if long_period:
            table = _STEP2_LONG_PERIOD
            phase = np.deg2rad(table[:, :5] @ arguments)
            sine, cosine = np.sin(phase), np.cos(phase)
            radial += (1.5 * sp**2 - 0.5) * (table[:, 5] @ cosine + table[:, 7] @ sine)
            north += sin_two * (table[:, 6] @ cosine + table[:, 8] @ sine)
        horizontal = cp * radial - sp * north
        result[idx, 0] = horizontal * cl - east * sl
        result[idx, 1] = horizontal * sl + east * cl
        result[idx, 2] = sp * radial + cp * north
    result *= 1e-3  # mm to m
    return result.reshape(*t.shape, 3)


def _step2_diurnal_core(station_ecef: np.ndarray, t: float, fhr: float) -> np.ndarray:
    """Evaluate the diurnal term at supplied TT centuries and UTC hours."""
    return _frequency_terms(station_ecef, np.asarray(t), np.asarray(fhr), long_period=False)


def _step2_long_period_core(station_ecef: np.ndarray, t: float) -> np.ndarray:
    """Evaluate the long-period term at supplied TT centuries."""
    return _frequency_terms(station_ecef, np.asarray(t), np.asarray(0.0), diurnal=False)


def step2_diurnal_displacement(station_ecef: np.ndarray, epoch: datetime | ArrayLike) -> np.ndarray:
    """Diurnal-band step-2 displacement for one fixed station.

    Parameters
    ----------
    station_ecef : array_like
        Station XYZ coordinates in metres.
    epoch : datetime or array_like
        UTC instant or array of UTC instants.

    Returns
    -------
    ndarray
        ECEF displacement in metres, with a final XYZ axis.
    """
    return _frequency_terms(station_ecef, *_tidal_time_arguments(epoch), long_period=False)


def step2_long_period_displacement(station_ecef: np.ndarray, epoch: datetime | ArrayLike) -> np.ndarray:
    """Long-period step-2 displacement for one fixed station.

    Parameters
    ----------
    station_ecef : array_like
        Station XYZ coordinates in metres.
    epoch : datetime or array_like
        UTC instant or array of UTC instants.

    Returns
    -------
    ndarray
        ECEF displacement in metres, with a final XYZ axis.
    """
    return _frequency_terms(station_ecef, *_tidal_time_arguments(epoch), diurnal=False)


def step2_displacement(station_ecef: np.ndarray, epoch: datetime | ArrayLike) -> np.ndarray:
    """Frequency-dependent solid-Earth tide correction using IERS Table 7.3.

    Parameters
    ----------
    station_ecef : array_like
        One fixed station's geocentric XYZ coordinates in metres.
    epoch : datetime or array_like
        UTC instant or array of UTC instants. Uses the GPS-era leap table.

    Returns
    -------
    ndarray
        Diurnal and long-period displacement in metres, shape
        ``epoch.shape + (3,)``. Add to the step-1 displacement.
    """
    return _frequency_terms(station_ecef, *_tidal_time_arguments(epoch))


def _body_tide(
    station: np.ndarray, body: np.ndarray, mass_ratio: float
) -> np.ndarray:
    """IERS Conventions 2010, chapter 7, time-domain terms (5) to (11)."""
    sp, cp, lon = _station_angles(station)
    cl, sl = math.cos(lon), math.sin(lon)
    up = np.array([cp * cl, cp * sl, sp])
    north = np.array([-sp * cl, -sp * sl, cp])
    east = np.array([-sl, cl, 0.0])
    distance = np.linalg.norm(body, axis=-1)
    if not np.all(np.isfinite(distance) & (distance > 0)):
        raise ValueError("body coordinates must be finite and nonzero")
    direction = body / distance[..., None]
    cosine = direction @ up
    tangent = direction - cosine[..., None] * up
    # Use the reference equatorial radius even for stations near a pole.
    ratio = 6378136.6 / distance
    factor = mass_ratio * 6378136.6 * ratio**3
    p2 = 1.5 * sp**2 - 0.5
    h2 = H2_LOVE - 0.0006 * p2
    l2 = L2_SHIDA + 0.0002 * p2
    # Legendre polynomials of degrees two and three and their derivatives.
    radial = h2 * (1.5 * cosine**2 - 0.5)
    radial += ratio * 0.292 * cosine * (2.5 * cosine**2 - 1.5)
    transverse = 3 * l2 * cosine + ratio * 0.015 * (7.5 * cosine**2 - 1.5)

    # a and b are cos(body latitude) times the cosine and sine of
    # station longitude minus body longitude. They remain well defined
    # even when the body lies on the rotation axis.
    x, y, z = np.moveaxis(direction, -1, 0)
    a, b = cl * x + sl * y, sl * x - cl * y
    cos_two = cp**2 - sp**2
    double = a**2 - b**2
    # Latitude-dependent transverse terms, diurnal and semidiurnal.
    l_day, l_half = 0.0012, 0.0024
    dn = -3 * l_day * sp**2 * z * a - 1.5 * l_half * sp * cp * double
    de = 3 * l_day * sp * cos_two * z * b - 3 * l_half * sp**2 * cp * a * b
    # Out-of-phase terms, with imaginary parts of the response factors.
    h_day, h_half, l_imag = -0.0025, -0.0022, -0.0007
    radial -= 3 * h_day * sp * cp * z * b + 1.5 * h_half * cp**2 * a * b
    dn += 3 * l_imag * (sp * cp * a * b - cos_two * z * b)
    de -= 3 * l_imag * (sp * z * a + 0.5 * cp * double)
    return factor[..., None] * (
        radial[..., None] * up
        + transverse[..., None] * tangent
        + dn[..., None] * north
        + de[..., None] * east
    )


def solid_earth_tides(
    station_ecef_m: ArrayLike,
    times_utc: datetime | ArrayLike,
    *,
    sun_ecef_m: ArrayLike | None = None,
    moon_ecef_m: ArrayLike | None = None,
) -> np.ndarray:
    """Compute solid-Earth tidal offsets at one fixed GNSS site.

    Implements the degree-2 and degree-3 terms of IERS Conventions 2010,
    chapter 7, including latitude dependence, out-of-phase terms and
    frequency-dependent corrections. See
    https://iers-conventions.obspm.fr/content/chapter7/icc7.pdf .

    Parameters
    ----------
    station_ecef_m : array_like
        Tide-free station XYZ in metres, shape (3,).
    times_utc : datetime or array_like
        UTC instants in the GPS era. For GPS observation times use
        ``gpst_to_utc(obs.time.values)``.
    sun_ecef_m, moon_ecef_m : array_like, optional
        Geocentric body positions in the same Earth-fixed frame, in
        metres. Each must have a final XYZ axis and broadcast to the
        epoch shape. Defaults use the built-in approximate Sun and Moon
        ephemerides, with UTC as an approximation to UT1.

    Returns
    -------
    ndarray
        XYZ displacements in metres, shape ``times_utc.shape + (3,)``.
        Add to tide-free marker coordinates for instantaneous position.
        This convention retains the permanent component of displacement.
        Ocean loading, atmospheric loading and pole tides are separate.

    Notes
    -----
    The simpler :func:`solid_earth_tide_displacement` computes only
    the nominal degree-2 response and supports custom Love numbers.
    """
    station = np.asarray(station_ecef_m, dtype=float)
    t, fhr = _tidal_time_arguments(times_utc)
    result = _frequency_terms(station, t, fhr)
    for supplied, approximate, mass_ratio in (
        (sun_ecef_m, sun_position_ecef, 332946.0482),
        (moon_ecef_m, moon_position_ecef, 0.0123000371),
    ):
        if supplied is None:
            body = approximate(times_utc)
        else:
            body = np.asarray(supplied, dtype=float)
            if body.shape[-1:] != (3,):
                raise ValueError("body coordinates must have a final XYZ axis")
            body = np.broadcast_to(body, result.shape)
        result += _body_tide(station, body, mass_ratio)
    return result


def pole_tide_displacement(
    station_ecef: np.ndarray,
    eop,
    epoch,
) -> np.ndarray:
    """Solid-earth pole tide displacement (IERS 2010 section 7.1.4).

    The pole tide is the elastic crustal response to the centrifugal
    bulge that wobbles with the Earth's polar motion. The displacement
    at the station is

        delta_radial = -33 mm * sin(2*phi) * (m1*cos(lon) + m2*sin(lon))
        delta_north  = -9  mm * cos(2*phi) * (m1*cos(lon) + m2*sin(lon))
        delta_east   = +9  mm *  cos(phi)  * (m1*sin(lon) - m2*cos(lon))

    where ``m1 = x_p - x_mean`` and ``m2 = -(y_p - y_mean)`` are the
    polar-motion deviations from the long-term mean pole position (in
    arcseconds), ``x_p`` / ``y_p`` come from the EOP series, and
    ``x_mean`` / ``y_mean`` follow the IERS 2010 linear-drift mean-pole
    model. Peak amplitude ~5 mm at mid-latitudes; required for sub-cm
    PPP.

    Parameters
    ----------
    station_ecef:
        ``(3,)`` ECEF station position in meters.
    eop:
        EOP dataset from :func:`rinexpy.eop.load_eop`.
    epoch:
        Observation epoch.

    Returns
    -------
    ndarray
        ``(3,)`` ECEF displacement in meters.
    """
    from .eop import interp_eop
    from .geodesy import ecef_to_lla, enu_to_ecef
    station = np.asarray(station_ecef, dtype=float)
    lat_deg, lon_deg, _ = ecef_to_lla(*station)
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    e = interp_eop(eop, epoch)
    # Linear-drift mean-pole model (IERS 2010 section 7.1.4, table 7.7).
    # t in years from 2000.0; for epochs before 2010 the pre-2010
    # coefficients apply, after 2010 the post-2010 set.
    if isinstance(epoch, np.datetime64):
        epoch_py = epoch.astype("datetime64[us]").tolist()
    else:
        epoch_py = epoch
    t_years = (epoch_py.year + epoch_py.month / 12.0) - 2000.0
    if t_years < 10.0:
        x_mean = 0.055 + 1.677e-3 * t_years
        y_mean = 0.3205 + 3.460e-3 * t_years
    else:
        x_mean = 0.0230 + 7.6e-3 * t_years
        y_mean = 0.3543 - 0.6e-3 * t_years
    m1 = e["x"] - x_mean    # arcseconds
    m2 = -(e["y"] - y_mean)
    s2p = math.sin(2.0 * phi)
    c2p = math.cos(2.0 * phi)
    cp = math.cos(phi)
    sl = math.sin(lam)
    cl = math.cos(lam)
    d_up = -33e-3 * s2p * (m1 * cl + m2 * sl)
    d_north = -9e-3 * c2p * (m1 * cl + m2 * sl)
    d_east = 9e-3 * cp * (m1 * sl - m2 * cl)
    enu = np.array([d_east, d_north, d_up])
    return enu_to_ecef(enu, station) - station


def ocean_pole_tide_displacement(
    station_ecef: np.ndarray,
    eop,
    epoch,
) -> np.ndarray:
    """Ocean pole tide loading displacement (IERS 2010 section 7.1.5).

    The ocean pole tide is the ocean's response to the centrifugal
    bulge that wobbles with polar motion. Following the simplified
    Desai 2002 / IERS 2010 §7.1.5 analytical approximation:

        delta_radial =  ( K_r * (m1 * cos(lon) + m2 * sin(lon)) ) * P(lat)
        delta_north  =  ( K_n * (m1 * cos(lon) + m2 * sin(lon)) ) * Q(lat)
        delta_east   = -( K_e * (m1 * sin(lon) - m2 * cos(lon)) ) * Q(lat)

    where ``K_r = -2.10 mm``, ``K_n = -0.41 mm``, ``K_e = 0.41 mm``
    are the standard IERS 2010 amplitude coefficients (the gridded
    Desai 2002 coefficients refine these on a 1-degree grid; the
    spatial-mean values used here are accurate to ~10 % of the
    amplitude). ``P(lat) = sin(2 phi)``, ``Q(lat) = cos(phi)``.

    Peak amplitude is ~1 mm at mid-latitudes - an order of magnitude
    smaller than the solid-earth pole tide. Required only for sub-cm
    PPP / VLBI work.

    Parameters
    ----------
    station_ecef:
        ``(3,)`` ECEF station position (m).
    eop:
        EOP dataset (from :func:`rinexpy.eop.load_eop`) providing
        ``x``, ``y`` polar-motion components.
    epoch:
        Observation epoch.

    Returns
    -------
    ndarray
        ``(3,)`` ECEF displacement (m).
    """
    from .eop import interp_eop
    from .geodesy import ecef_to_lla, enu_to_ecef
    station = np.asarray(station_ecef, dtype=float)
    lat_deg, lon_deg, _ = ecef_to_lla(*station)
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    e = interp_eop(eop, epoch)
    if isinstance(epoch, np.datetime64):
        epoch_py = epoch.astype("datetime64[us]").tolist()
    else:
        epoch_py = epoch
    t_years = (epoch_py.year + epoch_py.month / 12.0) - 2000.0
    if t_years < 10.0:
        x_mean = 0.055 + 1.677e-3 * t_years
        y_mean = 0.3205 + 3.460e-3 * t_years
    else:
        x_mean = 0.0230 + 7.6e-3 * t_years
        y_mean = 0.3543 - 0.6e-3 * t_years
    m1 = e["x"] - x_mean
    m2 = -(e["y"] - y_mean)
    sin_lam = math.sin(lam)
    cos_lam = math.cos(lam)
    K_R = -2.10e-3   # m / arcsec
    K_N = -0.41e-3
    K_E = +0.41e-3
    longitudinal_in = m1 * cos_lam + m2 * sin_lam
    longitudinal_out = m1 * sin_lam - m2 * cos_lam
    d_up = K_R * math.sin(2.0 * phi) * longitudinal_in
    d_north = K_N * math.cos(phi) * longitudinal_in
    d_east = -K_E * math.cos(phi) * longitudinal_out
    enu = np.array([d_east, d_north, d_up])
    return enu_to_ecef(enu, station) - station


__all__ = [
    "GM_EARTH",
    "GM_MOON",
    "GM_SUN",
    "H2_LOVE",
    "L2_SHIDA",
    "R_EARTH",
    "moon_position_ecef",
    "ocean_pole_tide_displacement",
    "pole_tide_displacement",
    "solid_earth_tide_displacement",
    "solid_earth_tides",
    "step2_displacement",
    "step2_diurnal_displacement",
    "step2_long_period_displacement",
    "sun_position_ecef",
]
