"""GNSS reflectometry (GNSS-R) SNR retrievals.

The dominant retrieval is *interferometric altimetry*: a GNSS antenna
mounted above a smooth reflective surface (sea, ice, soil) receives the
direct LOS signal plus a delayed copy reflected off the surface. The
interference between the two appears in the SNR observation as a slow
oscillation versus satellite elevation. Larson (2008) showed that the
frequency of that oscillation is

    f = 2 H / lambda                                              (1)

where ``H`` is the antenna-to-reflector height (m) and ``lambda`` is
the carrier wavelength. Detrending the SNR vs ``sin(elevation)`` and
finding the peak frequency of the residual gives ``H`` directly.

Functions in this module:

- :func:`detrend_snr` removes the direct-signal SNR trend (low-order
  polynomial in ``sin(elevation)``).
- :func:`snr_to_sea_height` runs the full retrieval pipeline and returns
  the reflector height.

References
----------
- Larson, K. M., E. E. Small, E. D. Gutmann, A. L. Bilich, J. J. Braun,
  and V. U. Zavorotny. (2008). *Using GPS multipath to measure soil
  moisture fluctuations: initial results.* GPS Solutions 12 (3): 173-177.
- Larson, K. M., J. Lofgren, R. Haas. (2013). *Coastal sea level
  measurements using a single geodetic GPS receiver.* Advances in
  Space Research 51 (8): 1301-1310.
"""

from __future__ import annotations

import numpy as np


def _as_vector(values: np.ndarray) -> np.ndarray:
    if np.ma.isMaskedArray(values):
        return np.ma.asarray(values, dtype=float).filled(np.nan)
    return np.asarray(values, dtype=float)


def _detrend(
    snr_db: np.ndarray,
    elevation_rad: np.ndarray,
    order: int,
    minimum: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit paired data only, retaining the correspondence with the original arc."""
    snr = _as_vector(snr_db)
    elev = _as_vector(elevation_rad)
    if snr.shape != elev.shape or snr.ndim != 1:
        raise ValueError("snr_db and elevation_rad must be 1-D arrays of equal length")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("polynomial order must be a nonnegative integer")
    valid = np.isfinite(snr) & np.isfinite(elev)
    needed = max(minimum, int(order) + 2)
    if np.count_nonzero(valid) < needed:
        raise ValueError(f"need at least {needed} finite SNR/elevation pairs for a stable fit")
    angles = elev[valid]
    if (np.abs(angles) > np.pi / 2 + 1e-7).any():
        raise ValueError("elevation_rad must be in radians between -pi/2 and pi/2")
    x = np.sin(angles)
    span = np.ptp(x)
    if not span:
        raise ValueError("a reflector arc must span distinct elevations")

    # A narrow arc may have a large common offset. Fit in [-1, 1] to
    # condition the polynomial and check rank even with repeated angles.
    z = 2.0 * (x - x.min()) / span - 1.0
    centered = snr[valid]
    scale = float(np.max(np.abs(centered)))
    centered -= centered.mean()
    coeffs, diagnostics = np.polynomial.polynomial.polyfit(z, centered, order, full=True)
    if diagnostics[1] < order + 1:
        raise ValueError("too few distinct elevations for the requested polynomial order")
    residual = np.full_like(snr, np.nan)
    residual[valid] = centered - np.polynomial.polynomial.polyval(z, coeffs)
    return residual, x, valid, scale


def detrend_snr(
    snr_db: np.ndarray,
    elevation_rad: np.ndarray,
    *,
    order: int = 4,
) -> np.ndarray:
    """Polynomial-detrend SNR observations versus ``sin(elevation)``.

    The direct-signal SNR rises roughly with antenna gain pattern,
    which is smooth in elevation. Removing a low-order polynomial in
    ``sin(elev)`` isolates the multipath oscillation.

    Parameters
    ----------
    snr_db:
        ``(n,)`` SNR observations in dB-Hz (or linear power; the fit
        is unit-agnostic).
    elevation_rad:
        ``(n,)`` satellite elevation in radians, monotonic in time.
    order:
        Polynomial order (default 4).

    Returns
    -------
    ndarray
        Detrended SNR residual, same shape as ``snr_db``. Masked and
        nonfinite pairs are excluded from the fit and left as NaN.
        At least ``order + 2`` usable samples are required, with enough
        distinct elevations to estimate all coefficients.
    """
    return _detrend(snr_db, elevation_rad, order, 0)[0]


def _lomb_scargle(x: np.ndarray, y: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Unnormalized Lomb-Scargle power for unevenly spaced samples."""
    y = y - np.mean(y)
    power = np.zeros(freqs.size)
    tolerance = np.finfo(float).eps * x.size
    for i, w in enumerate(2.0 * np.pi * freqs):
        if not w:
            continue
        theta = w * x
        # The phase rotation makes the two basis functions orthogonal.
        # At Nyquist one of them can vanish, leaving just one projection.
        phase = 0.5 * np.arctan2(np.sin(2 * theta).sum(), np.cos(2 * theta).sum())
        for basis in (np.cos(theta - phase), np.sin(theta - phase)):
            norm = basis @ basis
            if norm > tolerance:
                power[i] += 0.5 * (y @ basis) ** 2 / norm
    return power


def snr_to_sea_height(
    snr_db: np.ndarray,
    elevation_rad: np.ndarray,
    *,
    wavelength_m: float,
    height_search_m: tuple[float, float] = (0.5, 50.0),
    n_freqs: int = 1024,
    detrend_order: int = 4,
) -> dict:
    """SNR-based interferometric altimetry retrieval (Larson 2008/2013).

    Parameters
    ----------
    snr_db:
        ``(n,)`` SNR samples (dB-Hz or linear).
    elevation_rad:
        ``(n,)`` matching satellite elevations in radians. The arc
        should span > 10 deg for a stable fit; the function does not
        enforce that.
    wavelength_m:
        Carrier wavelength (e.g. 0.1903 for GPS L1).
    height_search_m:
        Increasing nonnegative ``(h_min, h_max)`` bounds (m). Default
        ``(0.5, 50)`` covers most ground- / sea-level geodetic
        installations.
    n_freqs:
        Integer number of frequencies, at least two, including both bounds.
    detrend_order:
        Polynomial order forwarded to :func:`detrend_snr`.

    Returns
    -------
    dict
        ``{"height_m": float, "peak_power": float,
        "frequencies_per_sin_elev": ndarray, "power": ndarray,
        "detrended": ndarray}``. Power is the unnormalized Lomb-Scargle
        periodogram, approximately ``N * amplitude**2 / 4`` at the peak
        of a well-sampled sinusoid. Missing pairs in ``detrended`` are NaN.

    Raises
    ------
    ValueError
        If fewer than eight finite pairs remain, the trend cannot be
        estimated, there is no residual oscillation or search settings
        are invalid. A single peak alone does not establish the presence
        of a particular reflector.
    """
    if isinstance(n_freqs, bool) or not isinstance(n_freqs, (int, np.integer)) or n_freqs < 2:
        raise ValueError("n_freqs must be an integer of at least 2")
    if (
        isinstance(wavelength_m, (bool, np.bool_))
        or not isinstance(wavelength_m, (int, float, np.integer, np.floating))
        or not np.isfinite(wavelength_m)
        or wavelength_m <= 0
    ):
        raise ValueError("wavelength_m must be positive and finite")
    wavelength_m = float(wavelength_m)
    bounds = np.asarray(height_search_m, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1]:
        raise ValueError("height_search_m must be two finite heights with 0 <= min < max")
    # f in cycles per unit of sin(elevation), h = f * wavelength / 2.
    with np.errstate(over="ignore"):
        f_min, f_max = 2.0 * bounds / wavelength_m
    if f_max > np.finfo(float).max / (4 * np.pi) or f_min == f_max:
        raise ValueError("height_search_m and wavelength_m must give distinct finite frequencies")

    residual, x, valid, scale = _detrend(snr_db, elevation_rad, detrend_order, 8)
    y = residual[valid]
    if np.max(np.abs(y)) <= 32.0 * np.finfo(float).eps * scale:
        raise ValueError("no residual oscillation after detrending SNR")

    freqs = np.linspace(f_min, f_max, int(n_freqs))
    power = _lomb_scargle(x, y, freqs)
    if not np.isfinite(power).all() or power.max() <= 0:
        raise ValueError("no finite, positive spectral peak in the search range")
    peak_idx = int(np.argmax(power))
    peak_freq = float(freqs[peak_idx])
    height_m = peak_freq * wavelength_m / 2.0
    return {
        "height_m": height_m,
        "peak_power": float(power[peak_idx]),
        "frequencies_per_sin_elev": freqs,
        "power": power,
        "detrended": residual,
    }


__all__ = ["detrend_snr", "snr_to_sea_height"]
