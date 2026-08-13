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
- Zechmeister, M. and M. Kürster (2009). *The generalised Lomb-Scargle
  periodogram.* Astronomy and Astrophysics 496, 577-584.
"""

from __future__ import annotations

from functools import lru_cache
from math import comb
from typing import Literal

import numpy as np

_DetrendAxis = Literal["sin", "elevation"]


def _as_vector(values: np.ndarray) -> np.ndarray:
    if np.ma.isMaskedArray(values):
        return np.ma.asarray(values, dtype=float).filled(np.nan)
    return np.asarray(values, dtype=float)


def _detrend(
    snr_db: np.ndarray,
    elevation_rad: np.ndarray,
    order: int,
    minimum: int,
    linearize: bool,
    detrend_axis: _DetrendAxis,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit paired data only, retaining the correspondence with the original arc."""
    snr = _as_vector(snr_db)
    elev = _as_vector(elevation_rad)
    if snr.shape != elev.shape or snr.ndim != 1:
        raise ValueError("snr_db and elevation_rad must be 1-D arrays of equal length")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("polynomial order must be a nonnegative integer")
    if detrend_axis not in ("sin", "elevation"):
        raise ValueError("detrend_axis must be 'sin' or 'elevation'")
    if not isinstance(linearize, (bool, np.bool_)):
        raise ValueError("linearize must be a boolean")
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
    predictor = x if detrend_axis == "sin" else angles
    z = 2.0 * (predictor - predictor.min()) / np.ptp(predictor) - 1.0
    centered = snr[valid]
    if linearize:
        # GNSS-IR estimates voltage amplitude, the square root of power.
        with np.errstate(over="ignore", under="ignore"):
            centered = 10.0 ** (centered / 20.0)
        if not np.isfinite(centered).all() or (centered == 0).any():
            raise ValueError("SNR values cannot be converted from dB-Hz to linear amplitude")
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
    linearize: bool = False,
    detrend_axis: _DetrendAxis = "sin",
) -> np.ndarray:
    """Remove the smooth direct-signal trend from an SNR arc.

    The direct-signal SNR rises roughly with antenna gain pattern,
    which is smooth in elevation. Removing a low-order polynomial in
    ``sin(elev)`` isolates the multipath oscillation.

    Parameters
    ----------
    snr_db:
        ``(n,)`` SNR observations. Defaults to fitting the supplied units.
    elevation_rad:
        ``(n,)`` satellite elevation in radians, monotonic in time.
    order:
        Polynomial order (default 4).
    linearize:
        Convert dB-Hz observations to linear amplitude with
        ``10**(snr_db / 20)`` before fitting. Use this with RINEX signal
        strengths in dB-Hz for the voltage-domain model of Larson et al.
    detrend_axis:
        Fit a polynomial in ``"sin"`` of elevation (default) or in
        ``"elevation"`` angle, as in the gnssrefl software.

    Returns
    -------
    ndarray
        Detrended SNR residual, same shape as ``snr_db``. Masked and
        nonfinite pairs are excluded from the fit and left as NaN.
        At least ``order + 2`` usable samples are required, with enough
        distinct elevations to estimate all coefficients.
    """
    return _detrend(snr_db, elevation_rad, order, 0, linearize, detrend_axis)[0]


def _direct_power(
    x: np.ndarray, y: np.ndarray, freqs: np.ndarray, floating_mean: bool
) -> np.ndarray:
    """Direct orthogonal projections for singular or nearly singular bins."""
    power = np.zeros(freqs.size)
    tolerance = np.finfo(float).eps * x.size
    for i, w in enumerate(2.0 * np.pi * freqs):
        if not w:
            continue
        theta = w * x
        if floating_mean:
            # Subtract the constant term before projecting. At aliases
            # keep only the independent columns above phase roundoff.
            basis = np.column_stack((np.cos(theta), np.sin(theta)))
            basis -= basis.mean(axis=0)
            vectors, singular, _ = np.linalg.svd(basis, full_matrices=False)
            cutoff = np.finfo(float).eps * np.sqrt(x.size) * max(32.0, 8 * np.abs(theta).max())
            components = vectors[:, singular > cutoff].T @ y
            power[i] = 0.5 * (components @ components)
            continue
        # The phase rotation makes the two basis functions orthogonal.
        # At Nyquist one of them can vanish, leaving just one projection.
        phase = 0.5 * np.arctan2(np.sin(2 * theta).sum(), np.cos(2 * theta).sum())
        for basis in (np.cos(theta - phase), np.sin(theta - phase)):
            norm = basis @ basis
            if norm > tolerance:
                power[i] += 0.5 * (y @ basis) ** 2 / norm
    return power


@lru_cache(maxsize=2)
def _stencil(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric weights at equally spaced nodes relative to the centre."""
    offsets = np.arange(-radius, radius + 1, dtype=np.intp)
    weights = np.array([(-1.0) ** i * comb(2 * radius, int(i) + radius) for i in offsets])
    return offsets, weights / weights[radius]


def _fourier_sums(
    grid: np.ndarray, values: np.ndarray, size: int, count: int, radius: int
) -> np.ndarray:
    """Evaluate nonuniform Fourier sums on consecutive, centred FFT bins.

    Spread each input over nearby periodic grid points with Lagrange
    weights (Press & Rybicki, 1989, doi:10.1086/167197). The requested
    bins have angular phase increments of at most pi/4 (pi/8 on longer
    arcs). At distance <= 1/2 grid step, the per-exponential interpolation
    error is bounded by 0.5 * theta**(2r+1) * (r!)**2 / (2r+1)!.
    Radii 18 and 11 respectively bring this below float64 epsilon.
    """
    offsets, factors = _stencil(radius)
    signal = np.zeros(size, dtype=complex)
    # Bound scratch arrays independently of the length of a high-rate arc.
    for start in range(0, grid.size, 1024):
        block = slice(start, start + 1024)
        nearest = np.rint(grid[block])
        delta = (grid[block] - nearest)[:, None]
        weights = delta - offsets
        # Scale all barycentric ratios by delta, making the centre weight
        # exactly one, including for a sample right on a grid point.
        weights[:, radius] = 1.0
        np.divide(delta, weights, out=weights)
        weights *= factors
        weights[:, radius] = 1.0
        samples = values[block] / weights.sum(axis=1)
        nodes = nearest.astype(np.intp)[:, None] + offsets
        nodes &= size - 1  # periodic indices on a power-of-two grid
        np.add.at(signal, nodes.ravel(), (weights * samples[:, None]).ravel())

    result = np.fft.fft(signal)
    mid = count // 2
    return np.concatenate((result[-mid:], result[: count - mid]))


def _lomb_scargle(
    x: np.ndarray, y: np.ndarray, freqs: np.ndarray, *, floating_mean: bool = False
) -> np.ndarray:
    """Unnormalized Lomb-Scargle power for unevenly spaced samples.

    Use two nonuniform Fourier transforms on the requested frequency
    grid and a third for the optional floating mean. No interpolation
    or resampling of the SNR arc is required.
    """
    y = y - np.mean(y)
    x = x - 0.5 * (x.max() + x.min())
    count = freqs.size
    if count < 16:
        return _direct_power(x, y, freqs, floating_mean)
    step = (freqs[-1] - freqs[0]) / (count - 1)
    scale = max(abs(freqs[-1]), abs(freqs[0]))
    if scale > 2**20 or np.max(np.abs(np.diff(freqs) - step)) > 16 * np.finfo(float).eps * scale:
        return _direct_power(x, y, freqs, floating_mean)

    # Shift the search band to zero before gridding. For dense arcs the
    # narrower spread on a larger grid outweighs the cost of a larger FFT.
    size = 4 << (count - 1).bit_length()
    radius = 18
    if x.size > 2 * count:
        size *= 2
        radius = 11
    grid = x * (step * size)
    phase = np.exp((-2j * np.pi * freqs[count // 2]) * x)
    data = _fourier_sums(grid, y * phase, size, count, radius)
    window = _fourier_sums(grid * 2, phase * phase, size, count, radius)

    # Solve the two-coefficient (cos, -sin) least-squares problem at each
    # frequency. Twice its Gram matrix has diagonal N +/- Re(window)
    # and off-diagonal Im(window). Avoid cancellation at spectral aliases.
    cc = x.size + window.real
    ss = x.size - window.real
    cs = window.imag
    if floating_mean:
        # Eliminate the fitted intercept by centring both basis columns.
        # Y is already centred, so its two cross-products are unchanged.
        sums = _fourier_sums(grid, phase, size, count, radius)
        cc -= (2 / x.size) * sums.real**2
        ss -= (2 / x.size) * sums.imag**2
        cs -= (2 / x.size) * sums.real * sums.imag
    determinant = cc * ss - cs * cs
    regular = determinant > 1e-3 * x.size**2
    a, b = data.real, data.imag
    projected = ss * a * a + cc * b * b - 2 * cs * a * b
    power = np.empty(count)
    np.divide(projected, determinant, out=power, where=regular)
    if not regular.all():
        power[~regular] = _direct_power(x, y, freqs[~regular], floating_mean)
    return power


def snr_to_sea_height(
    snr_db: np.ndarray,
    elevation_rad: np.ndarray,
    *,
    wavelength_m: float,
    height_search_m: tuple[float, float] = (0.5, 50.0),
    n_freqs: int = 1024,
    detrend_order: int = 4,
    linearize: bool = False,
    detrend_axis: _DetrendAxis = "sin",
    spectrum_elevation_rad: tuple[float, float] | None = None,
    floating_mean: bool = False,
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
    detrend_order, linearize, detrend_axis:
        Options for :func:`detrend_snr`. Use ``linearize=True`` to fit
        RINEX dB-Hz data as amplitudes. By default the supplied values
        are fitted directly.
    spectrum_elevation_rad:
        Optional inclusive elevation bounds in radians applied **after**
        the trend fit. Trim the input arc to the desired fit window.
        This allows fitting the direct signal over a wider elevation
        range than the reflected signal, for example 5-30 degrees for
        the fit and 5-25 degrees for the spectrum.
    floating_mean:
        Fit a constant at each frequency in addition to the sine and
        cosine, following Zechmeister and Kürster (2009). Useful when
        gaps or an elevation mask sample some phases more than others.
        By default the mean is subtracted once before the spectral fit.

    Returns
    -------
    dict
        ``{"height_m": float, "peak_power": float,
        "frequencies_per_sin_elev": ndarray, "power": ndarray,
        "detrended": ndarray, ...}``. Power is the unnormalized
        Lomb-Scargle periodogram. ``detrended`` covers the whole fit
        window, with NaN at missing pairs. The boolean ``spectrum_mask``
        selects the ``n_samples`` pairs used for the spectrum.

        ``amplitude`` and ``peak_amplitude`` use ``2 * sqrt(power / n_samples)``
        in the detrended signal's units. ``peak_to_noise`` divides this
        peak by mean amplitude across the searched band. It is a quality
        diagnostic for screening weak signals. ``edge_peak`` marks
        a peak at either search boundary. ``height_resolution_m`` is
        the nominal one-cycle spacing ``wavelength / (2 * span(sin(e)))``,
        which may be much larger than the grid step.

        The reported height is antenna-to-reflector distance. Retrieving
        sea level or snow depth requires a reference height. The input
        angles are used as supplied, without a refraction correction.

    Raises
    ------
    ValueError
        If fewer than eight finite pairs remain, the trend cannot be
        estimated, there is no residual oscillation or search settings
        are invalid. A single peak alone does not establish the presence
        of a particular reflector.
    """
    if not isinstance(floating_mean, (bool, np.bool_)):
        raise ValueError("floating_mean must be a boolean")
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

    residual, x, valid, scale = _detrend(
        snr_db, elevation_rad, detrend_order, 8, linearize, detrend_axis
    )
    if spectrum_elevation_rad is not None:
        limits = np.asarray(spectrum_elevation_rad, dtype=float)
        if limits.shape != (2,) or not -np.pi / 2 <= limits[0] < limits[1] <= np.pi / 2:
            raise ValueError("spectrum_elevation_rad must increase within [-pi/2, pi/2]")
        lo, hi = np.sin(limits)
        band = (x >= lo) & (x <= hi)
        valid[np.flatnonzero(valid)] = band
        x = x[band]
        if x.size < 8 or not np.ptp(x):
            raise ValueError("spectrum requires 8 finite pairs spanning distinct elevations")
    y = residual[valid]
    if np.ptp(y) <= 32.0 * np.finfo(float).eps * scale:
        raise ValueError("no residual oscillation after detrending SNR")

    freqs = np.linspace(f_min, f_max, int(n_freqs))
    power = _lomb_scargle(x, y, freqs, floating_mean=floating_mean)
    if not np.isfinite(power).all() or power.max() <= 0:
        raise ValueError("no finite, positive spectral peak in the search range")
    peak_idx = int(np.argmax(power))
    peak_freq = float(freqs[peak_idx])
    height_m = peak_freq * wavelength_m / 2.0
    amplitude = 2.0 * np.sqrt(power / x.size)
    return {
        "height_m": height_m,
        "peak_power": float(power[peak_idx]),
        "frequencies_per_sin_elev": freqs,
        "power": power,
        "detrended": residual,
        "spectrum_mask": valid,
        "n_samples": x.size,
        "amplitude": amplitude,
        "peak_amplitude": float(amplitude[peak_idx]),
        "peak_to_noise": float(amplitude[peak_idx] / amplitude.mean()),
        "edge_peak": peak_idx in (0, freqs.size - 1),
        "height_resolution_m": float(wavelength_m / (2 * np.ptp(x))),
    }


__all__ = ["detrend_snr", "snr_to_sea_height"]
