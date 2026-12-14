"""Dual- and triple-frequency carrier-phase combinations and ambiguity resolution.

For L1+L2 GPS the standard linear combinations of carrier-phase
observables exploit the wide separation in wavelength to break the
single-frequency ambiguity-fix problem in two:

- **Wide-Lane (WL)** — long wavelength (~86 cm). The
  **Melbourne-Wübbena (MW)** combination of phase and code removes
  geometry and first-order ionosphere. It leaves the wide-lane ambiguity
  ``N_WL = N1 - N2``, hardware biases, multipath and observation noise.
- **Narrow-Lane (NL)** — short wavelength (~10.7 cm), the integer
  ambiguity ``N_NL = N1 + N2`` is harder. Once ``N_WL`` is fixed,
  ``N1 = (N_WL + N_NL)/2`` decouples nicely.

Frequencies (GPS L-band):

- f1 = 1575.42 MHz, λ1 = c/f1 ≈ 0.190294 m
- f2 = 1227.60 MHz, λ2 = c/f2 ≈ 0.244210 m
- f_WL = f1 - f2 = 347.82 MHz, λ_WL ≈ 0.861918 m
- f_NL = f1 + f2 = 2803.02 MHz, λ_NL ≈ 0.106953 m
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache

import numpy as np

#: Speed of light, m/s.
_C = 299_792_458.0
#: GPS L1 / L2 / L5 frequencies (Hz).
F1 = 1.57542e9
F2 = 1.22760e9
F5 = 1.17645e9

#: Carrier wavelengths (m).
LAMBDA_L1 = _C / F1
LAMBDA_L2 = _C / F2
LAMBDA_L5 = _C / F5
LAMBDA_WL = _C / (F1 - F2)
LAMBDA_NL = _C / (F1 + F2)
#: Extra-Wide-Lane wavelengths.
LAMBDA_EWL_15 = _C / (F1 - F5)
LAMBDA_EWL_25 = _C / (F2 - F5)


def _lane_wavelength(f1: float, f2: float) -> float:
    if not (math.isfinite(f1) and math.isfinite(f2) and f1 > 0 and f2 > 0 and f1 != f2):
        raise ValueError("carrier frequencies must be distinct, positive and finite")
    return _C / (f1 - f2)


def _threshold(value: float) -> None:
    if not 0 <= value < 2**52:
        raise ValueError("cycle threshold must be finite and between 0 and 2**52")


def _nearest(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round in floating point, leaving gaps with nonfinite distances."""
    values = np.asarray(values, dtype=float)
    rounded = np.asarray(np.rint(values))
    # Beyond 2**52 a double cannot distinguish sub-cycle residuals.
    # Clear nonfinite and out-of-range values before the single int cast.
    rounded[~(np.abs(values) < 2**52)] = 0
    return rounded.astype(np.int64), np.abs(values - rounded)


def wide_lane_phase(phi1_cycles: np.ndarray, phi2_cycles: np.ndarray) -> np.ndarray:
    """Wide-Lane carrier-phase combination in cycles of lambda_WL.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        L1 and L2 carrier-phase observations in cycles.

    Returns
    -------
    ndarray
        ``phi1 - phi2`` in cycles. The raw phase difference still includes
        geometry, first-order ionosphere and instrumental effects.
    """
    return np.asarray(phi1_cycles) - np.asarray(phi2_cycles)


def narrow_lane_phase(phi1_cycles: np.ndarray, phi2_cycles: np.ndarray) -> np.ndarray:
    """Narrow-Lane carrier-phase combination in cycles of lambda_NL.

    Returns ``phi1 + phi2`` (cycles). Pairs with the WL combination to
    decouple the L1/L2 ambiguities (``N1 = (N_WL + N_NL) / 2``).
    """
    return np.asarray(phi1_cycles) + np.asarray(phi2_cycles)


def melbourne_wubbena(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    *,
    f1: float = F1,
    f2: float = F2,
) -> np.ndarray:
    """Melbourne-Wuebbena (MW) combination, in meters.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        L1 / L2 carrier-phase observations in cycles.
    p1_m, p2_m:
        L1 / L2 pseudorange observations in meters.
    f1, f2:
        Corresponding carrier frequencies in Hz, defaulting to GPS L1/L2.

    Returns
    -------
    ndarray
        ``lambda_WL * N_WL + biases + noise`` in meters. The signed
        wavelength is ``c / (f1 - f2)``.

    Notes
    -----
    Per Melbourne (1985) and Wuebbena (1985):

        MW = lambda_WL * (Phi1 - Phi2) - (f1*P1 + f2*P2) / (f1 + f2)

    where Phi_i are phase observations in cycles. The difference between
    the wide-lane phase and the narrow-lane code cancels geometry and
    first-order ionosphere. Biases, multipath and code noise can still
    move the result by more than half a cycle.
    """
    wavelength = _lane_wavelength(f1, f2)
    with np.errstate(invalid="ignore", over="ignore"):
        phase = np.asarray(phi1_cycles, dtype=float) - np.asarray(phi2_cycles, dtype=float)
        code = (f1 * np.asarray(p1_m, dtype=float) + f2 * np.asarray(p2_m, dtype=float)) / (f1 + f2)
        return wavelength * phase - code


def resolve_wide_lane(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    *,
    sigma_threshold: float = 0.25,
    f1: float = F1,
    f2: float = F2,
) -> dict:
    """Round-to-nearest WL ambiguity from the Melbourne-Wübbena combination.

    Parameters
    ----------
    phi1_cycles, phi2_cycles, p1_m, p2_m:
        Per-satellite L1/L2 phase (cycles) and pseudorange (m).
    sigma_threshold:
        Maximum acceptable per-SV deviation from the rounded integer,
        in cycles of λ_WL. Anything larger is flagged as unfixed.
        Default 0.25 cycles (~22 cm).
    f1, f2:
        Corresponding carrier frequencies in Hz, defaulting to GPS L1/L2.

    Returns
    -------
    dict
        ``{"N_WL": ndarray[int], "float_WL": ndarray, "fixed_mask": ndarray[bool],
        "fraction_fixed": float}``. ``N_WL`` is the rounded integer
        ambiguity per SV (zero where the round-to-int is rejected by
        ``sigma_threshold``). ``fixed_mask`` reports which values pass the
        residual test. A nearby integer can still be incorrect.
    """
    _threshold(sigma_threshold)
    mw = melbourne_wubbena(phi1_cycles, phi2_cycles, p1_m, p2_m, f1=f1, f2=f2)
    float_n = mw / _lane_wavelength(f1, f2)
    n_int, distance = _nearest(float_n)
    fixed_mask = distance < sigma_threshold
    fraction = float(np.mean(fixed_mask)) if fixed_mask.size else 0.0
    return {
        "N_WL": np.where(fixed_mask, n_int, 0),
        "float_WL": float_n,
        "fixed_mask": fixed_mask,
        "fraction_fixed": fraction,
    }


def split_wl_into_l1_l2(n_wl: np.ndarray, n_nl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover ``(N1, N2)`` from ``(N_WL = N1-N2, N_NL = N1+N2)``.

    Both inputs must already be integer-valued. The result is also
    integer (per definition of the lane combinations).

    Parameters
    ----------
    n_wl, n_nl:
        Integer Wide-Lane and Narrow-Lane ambiguities.

    Returns
    -------
    n1, n2 : ndarray[int]
        Per-frequency integer ambiguities.

    Raises
    ------
    ValueError
        If any element of ``n_wl + n_nl`` is odd (which would mean the
        decomposition is inconsistent and at least one of WL or NL is
        wrong).
    """
    n_wl = np.asarray(n_wl, dtype=int)
    n_nl = np.asarray(n_nl, dtype=int)
    s = n_wl + n_nl
    if np.any(s % 2 != 0):
        raise ValueError("N_WL + N_NL must be even (otherwise the decomposition is inconsistent)")
    n1 = s // 2
    n2 = n1 - n_wl
    return n1, n2


def fix_iono_free_ambiguity(
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    float_iono_free_ambig_m: float,
    *,
    f1: float = F1,
    f2: float = F2,
    sigma_wl_cycles: float = 0.25,
    sigma_nl_cycles: float = 0.15,
) -> dict:
    """Resolve integer L1, L2 ambiguities given a PPP float iono-free ambiguity.

    Implements the standard PPP Wide-Lane / Narrow-Lane decomposition
    (Ge et al. 2008, Geng et al. 2010):

    1. Take the median Melbourne-Wuebbena combination across the valid
       epochs of a single continuous arc to estimate ``N_WL = N1 - N2``.
       Round to the nearest integer and reject the fix if the fractional
       residual exceeds ``sigma_wl_cycles``.
    2. With ``N_WL`` held at its integer, derive the float ``N_NL =
       N1 + N2`` from the PPP float iono-free phase ambiguity in meters:

           B_IF = (lambda_WL/2) * N_WL + (lambda_NL/2) * N_NL

       so

           N_NL_float = 2 * (B_IF - (lambda_WL/2) * N_WL) / lambda_NL

    3. Round ``N_NL_float`` to the nearest integer and reject the fix if
       the fractional residual exceeds ``sigma_nl_cycles`` OR if
       ``N_NL`` and ``N_WL`` have different parities (the parity
       constraint enforces ``N1`` and ``N2`` being integer).
    4. Reconstruct ``N1 = (N_WL + N_NL) / 2`` and ``N2 = (N_NL - N_WL) / 2``.

    Parameters
    ----------
    p1_m, p2_m:
        Per-epoch code pseudoranges on L1 and L2, in meters.
    phi1_cycles, phi2_cycles:
        Per-epoch carrier phase on L1 and L2, in cycles. Must match
        ``p1_m`` / ``p2_m`` in length.
    float_iono_free_ambig_m:
        The PPP-derived float iono-free phase ambiguity, in meters,
        for this satellite. Use observations and ambiguities with
        consistent satellite and receiver phase bias corrections. An
        uncalibrated PPP ambiguity can include fractional hardware delays.
    f1, f2:
        Carrier frequencies in Hz. Defaults are GPS L1, L2.
    sigma_wl_cycles, sigma_nl_cycles:
        Maximum fractional-cycle residual from the rounded integer.
        The defaults correspond to about 22 cm in MW and 8 mm in B_IF
        for GPS L1/L2.

    Returns
    -------
    dict
        ``{"n_wl": int | None, "n_nl": int | None, "n1": int | None,
        "n2": int | None, "wl_fixed": bool, "nl_fixed": bool,
        "parity_ok": bool, "fixed_iono_free_ambig_m": float | None,
        "float_n_wl": float, "float_n_nl": float}``.
        Integer fields are ``None`` if the fix isn't accepted; the
        ``float_*`` fields are always populated for diagnostics.
    """
    _threshold(sigma_wl_cycles)
    _threshold(sigma_nl_cycles)
    shape = np.shape(p1_m)
    if len(shape) > 1 or any(np.shape(v) != shape for v in (p2_m, phi1_cycles, phi2_cycles)):
        raise ValueError("code and phase must describe a single arc with matching shapes")
    mw = melbourne_wubbena(phi1_cycles, phi2_cycles, p1_m, p2_m, f1=f1, f2=f2)
    lam_wl = _lane_wavelength(f1, f2)
    lam_nl = _C / (f1 + f2)
    finite = np.isfinite(mw)
    float_wl = float(np.median(mw[finite]) / lam_wl) if finite.any() else math.nan
    if not abs(float_wl) < 2**52:
        return {
            "n_wl": None,
            "n_nl": None,
            "n1": None,
            "n2": None,
            "wl_fixed": False,
            "nl_fixed": False,
            "parity_ok": False,
            "fixed_iono_free_ambig_m": None,
            "float_n_wl": float("nan"),
            "float_n_nl": float("nan"),
        }
    n_wl_int = round(float_wl)
    wl_resid = abs(float_wl - n_wl_int)
    wl_fixed = wl_resid < sigma_wl_cycles

    float_nl = (2.0 * float(float_iono_free_ambig_m) - lam_wl * n_wl_int) / lam_nl
    nl_valid = abs(float_nl) < 2**52
    n_nl_int = round(float_nl) if nl_valid else 0
    nl_fixed = nl_valid and abs(float_nl - n_nl_int) < sigma_nl_cycles
    parity_ok = nl_valid and (n_wl_int + n_nl_int) % 2 == 0

    if wl_fixed and nl_fixed and parity_ok:
        n1 = (n_wl_int + n_nl_int) // 2
        n2 = (n_nl_int - n_wl_int) // 2
        fixed_b_if = 0.5 * lam_wl * n_wl_int + 0.5 * lam_nl * n_nl_int
        return {
            "n_wl": n_wl_int,
            "n_nl": n_nl_int,
            "n1": n1,
            "n2": n2,
            "wl_fixed": True,
            "nl_fixed": True,
            "parity_ok": True,
            "fixed_iono_free_ambig_m": float(fixed_b_if),
            "float_n_wl": float_wl,
            "float_n_nl": float_nl,
        }
    return {
        "n_wl": n_wl_int if wl_fixed else None,
        "n_nl": None,
        "n1": None,
        "n2": None,
        "wl_fixed": wl_fixed,
        "nl_fixed": nl_fixed,
        "parity_ok": parity_ok,
        "fixed_iono_free_ambig_m": None,
        "float_n_wl": float_wl,
        "float_n_nl": float_nl,
    }


def lambda_dual_freq(
    a_l1_float: np.ndarray,
    a_l2_float: np.ndarray,
    cov_block: np.ndarray | None = None,
    *,
    p1_m: np.ndarray | None = None,
    p2_m: np.ndarray | None = None,
    sigma_threshold: float = 0.25,
    phi1_cycles: np.ndarray | None = None,
    phi2_cycles: np.ndarray | None = None,
    f1: float = F1,
    f2: float = F2,
    ratio_threshold: float = 3.0,
    min_likelihood_ratio: float = 1.0,
    max_nodes: int = 100_000,
    max_seconds: float | None = None,
) -> dict:
    """Resolve two carrier ambiguities per satellite in cycles.

    Pass geometry-removed ambiguity estimates in ``a_l1_float`` and
    ``a_l2_float``. With a positive definite ``cov_block`` in cycles²
    ordered as ``[all L1, all L2]``, use joint integer least squares.
    Only satellites with both estimates available enter the search.
    ``ratio_threshold``, ``min_likelihood_ratio``, ``max_nodes`` and
    ``max_seconds`` apply to :func:`rinexpy.lambda_ar.lambda_resolve`.
    An incomplete or rejected search leaves every satellite unfixed.

    Without a covariance, round the wide-lane difference and the L1
    estimate independently and require both residuals to be below
    ``sigma_threshold`` cycles. In either mode, optional simultaneous
    raw phases (cycles) and code measurements (meters) add a per-satellite
    Melbourne-Wuebbena check. Its wide-lane integer must match the candidate
    and pass the same residual threshold. Use the same differencing and
    bias convention as for the ambiguity estimates. Code alone cannot
    reconstruct this combination and is ignored with a warning.

    Returns ``N_L1``, ``N_L2``, ``N_WL``, ``fixed_mask`` and ``fraction_fixed``.
    Rejected and missing estimates are zeroed. The ``lambda`` entry holds
    joint search diagnostics before the optional raw data check, or None
    when no search ran. ``sv_indices`` maps each half of those candidates
    back to the input satellites.
    """
    _threshold(sigma_threshold)
    a1 = np.asarray(a_l1_float, dtype=float)
    a2 = np.asarray(a_l2_float, dtype=float)
    if a1.shape != a2.shape:
        raise ValueError("L1 and L2 float ambiguity vectors must have same shape")

    raw = (phi1_cycles, phi2_cycles, p1_m, p2_m)
    if any(v is not None and np.shape(v) != a1.shape for v in raw):
        raise ValueError("raw phase and code must have the same shape as the ambiguities")
    check = None
    if phi1_cycles is not None or phi2_cycles is not None:
        if phi1_cycles is None or phi2_cycles is None or p1_m is None or p2_m is None:
            raise ValueError("Melbourne-Wuebbena requires both raw phases and both pseudoranges")
        check = resolve_wide_lane(
            phi1_cycles,
            phi2_cycles,
            p1_m,
            p2_m,
            f1=f1,
            f2=f2,
            sigma_threshold=sigma_threshold,
        )
    elif p1_m is not None or p2_m is not None:
        if p1_m is None or p2_m is None:
            raise ValueError("supply both pseudoranges")
        warnings.warn(
            "Ignoring pseudoranges without raw phi1_cycles and phi2_cycles. "
            "Float ambiguity estimates cannot replace raw carrier phases.",
            UserWarning,
            stacklevel=2,
        )

    result = None
    indices = None
    if cov_block is None:
        if (
            ratio_threshold != 3.0
            or min_likelihood_ratio != 1.0
            or max_nodes != 100_000
            or max_seconds is not None
        ):
            raise ValueError("joint search options require cov_block")
        with np.errstate(invalid="ignore", over="ignore"):
            n_wl, wl_distance = _nearest(a1 - a2)
        n1, l1_distance = _nearest(a1)
        n2 = n1 - n_wl
        fixed = (wl_distance < sigma_threshold) & (l1_distance < sigma_threshold)
    else:
        from .lambda_ar import lambda_resolve

        covariance = np.asarray(cov_block, dtype=float)
        if a1.ndim != 1 or covariance.shape != (2 * a1.size, 2 * a1.size):
            raise ValueError("cov_block must be (2*n, 2*n) for two vectors of length n")
        if not math.isfinite(ratio_threshold) or ratio_threshold < 1:
            raise ValueError("ratio_threshold must be finite and at least 1")
        indices = np.flatnonzero((np.abs(a1) < 2**52) & (np.abs(a2) < 2**52))
        n1 = np.zeros(a1.shape, dtype=np.int64)
        n2 = np.zeros(a1.shape, dtype=np.int64)
        fixed = np.zeros(a1.shape, dtype=bool)
        if indices.size:
            if indices.size != a1.size:
                retained = np.concatenate((indices, indices + a1.size))
                covariance = covariance[np.ix_(retained, retained)]
            result = lambda_resolve(
                np.concatenate((a1[indices], a2[indices])),
                covariance,
                ratio_threshold=ratio_threshold,
                min_likelihood_ratio=min_likelihood_ratio,
                max_nodes=max_nodes,
                max_seconds=max_seconds,
            )
            if result["accepted"]:
                n1[indices], n2[indices] = result["a_int"].reshape(2, -1)
                fixed[indices] = True
        n_wl = n1 - n2

    if check is not None:
        fixed = fixed & check["fixed_mask"] & (check["N_WL"] == n_wl)
    return {
        "N_L1": np.where(fixed, n1, 0),
        "N_L2": np.where(fixed, n2, 0),
        "N_WL": np.where(fixed, n_wl, 0),
        "fixed_mask": fixed,
        "fraction_fixed": float(np.mean(fixed)) if fixed.size else 0.0,
        "lambda": result,
        "sv_indices": indices,
    }


def extra_wide_lane_phase(phi2_cycles: np.ndarray, phi5_cycles: np.ndarray) -> np.ndarray:
    """Extra-wide-lane phase difference in cycles, including range and ionosphere."""
    return np.asarray(phi2_cycles) - np.asarray(phi5_cycles)


def melbourne_wubbena_ewl(
    phi2_cycles: np.ndarray,
    phi5_cycles: np.ndarray,
    p2_m: np.ndarray,
    p5_m: np.ndarray,
    *,
    f2: float = F2,
    f5: float = F5,
) -> np.ndarray:
    """L2/L5 Melbourne-Wuebbena combination in EWL cycles."""
    mw = melbourne_wubbena(phi2_cycles, phi5_cycles, p2_m, p5_m, f1=f2, f2=f5)
    return mw / _lane_wavelength(f2, f5)


def resolve_extra_wide_lane(
    mw_ewl_cycles: np.ndarray,
    *,
    threshold_cycles: float = 0.25,
) -> dict:
    """Round the EWL MW combination to integer N_EWL and validate.

    Returns ``N_EWL`` (rounded even when rejected), ``fixed_mask``, and
    ``fraction_fixed``. Finite residuals up to ``threshold_cycles`` pass.
    """
    _threshold(threshold_cycles)
    n_ewl, distance = _nearest(mw_ewl_cycles)
    fixed = distance <= threshold_cycles
    return {
        "N_EWL": n_ewl,
        "fixed_mask": fixed,
        "fraction_fixed": float(np.mean(fixed)) if fixed.size else 0.0,
    }


@lru_cache(maxsize=64)
def _tcar_weights(
    f1: float,
    f2: float,
    f5: float,
    sigma_code: float,
    sigma_phase: float,
) -> tuple[np.ndarray, float]:
    """Coefficients and formal uncertainty of N1 given the two lane integers."""
    if not all(0 < x < math.inf for x in (sigma_code, sigma_phase)):
        raise ValueError("code and phase standard deviations must be finite and positive")
    _lane_wavelength(f1, f2)
    _lane_wavelength(f2, f5)
    _lane_wavelength(f1, f5)
    frequencies = np.array((f1, f2, f5))
    iono = (f1 / frequencies) ** 2
    # Unknowns are common range, ionospheric delay on carrier 1 and N1.
    # Add back the lane integers to put all phase rows on the same ambiguity.
    design = np.ones((6, 3))
    design[:3, 1], design[:3, 2] = iono, 0.0
    design[3:, 1], design[3:, 2] = -iono, _C / frequencies
    noise = np.repeat([sigma_code, sigma_phase], 3)
    whitened = design / noise[:, None]
    if np.linalg.matrix_rank(whitened) < 3:
        raise ValueError("carrier frequencies or noise scales make the model singular")
    row = np.linalg.pinv(whitened)[2]
    return row / noise, float(np.linalg.norm(row))


def tcar_resolve(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    phi5_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    p5_m: np.ndarray,
    *,
    f1: float = F1,
    f2: float = F2,
    f5: float = F5,
    threshold_ewl: float = 0.25,
    threshold_wl: float = 0.25,
    threshold_l1: float = 0.25,
    axis: int | None = None,
    sigma_code_m: float = 0.3,
    sigma_phase_m: float = 0.003,
    min_likelihood_ratio: float = 100.0,
) -> dict:
    """Resolve three phase ambiguities by a cascade of integer estimates.

    Supply matching phase (cycles) and code (meters) arrays with consistent
    hardware bias corrections for each carrier (Hz). By default process
    each sample independently. Set ``axis`` to the time dimension to
    average complete samples over one continuous arc per satellite.
    Split at cycle slips before averaging. Range and ionosphere may vary.

    Melbourne-Wuebbena yields N2 - N5 and N1 - N2. After rounding those
    differences, weighted least squares estimates N1 alongside the common
    range and first-order ionospheric delay. Each rounding residual must
    pass its corresponding threshold in cycles. The result contains
    ``N_EWL``, ``N_WL`` and their stage masks, then ``N_L1``, ``N_L2``,
    ``N_L5`` (zero when rejected), ``fixed_mask`` and ``fraction_fixed``.

    ``float_N_L1``, ``sigma_N_L1`` (cycles) and ``log_likelihood_ratio``
    are conditional on correct lane differences. The latter compares the
    nearest and next nearest N1 integers. Both the formal sigma and the
    likelihood assume independent, unbiased Gaussian measurements with
    the stated meter standard deviations and ``n_samples`` complete epochs.

    The default ``min_likelihood_ratio=100`` rejects weakly separated
    integers. At the default noise levels one GPS epoch leaves about 2.7
    cycles uncertainty in N1, so an arc of observations is needed to pass.
    Set ``min_likelihood_ratio=1`` for residual-only acceptance, e.g. in
    noise-free simulations. Neither rule guards against a wrong lane
    integer, slips or unmodeled biases.
    """
    for threshold in (threshold_ewl, threshold_wl, threshold_l1):
        _threshold(threshold)
    if not math.isfinite(min_likelihood_ratio) or min_likelihood_ratio < 1:
        raise ValueError("min_likelihood_ratio must be finite and at least 1")
    weights, sigma = _tcar_weights(f1, f2, f5, sigma_code_m, sigma_phase_m)
    values = [
        np.asarray(value, dtype=float)
        for value in (phi1_cycles, phi2_cycles, phi5_cycles, p1_m, p2_m, p5_m)
    ]
    valid = np.isfinite(values[0])
    for value in values[1:]:
        if value.shape != valid.shape:
            raise ValueError("three-frequency phase and code must have matching shapes")
        valid &= np.isfinite(value)

    if axis is None:
        count = valid.astype(np.int64)
    else:
        if not isinstance(axis, (int, np.integer)) or not -valid.ndim <= axis < valid.ndim:
            raise ValueError("axis must identify the time dimension")
        count = np.sum(valid, axis=axis)
        divisor = np.where(count > 0, count, np.nan)
        values = [np.sum(v, axis=axis, where=valid) / divisor for v in values]
    l1, l2, l5, p1, p2, p5 = values

    ewl = melbourne_wubbena_ewl(l2, l5, p2, p5, f2=f2, f5=f5)
    wl = melbourne_wubbena(l1, l2, p1, p2, f1=f1, f2=f2) / _lane_wavelength(f1, f2)
    n_ewl, ewl_distance = _nearest(ewl)
    n_wl, wl_distance = _nearest(wl)
    fixed_ewl = ewl_distance <= threshold_ewl
    fixed_wl = wl_distance <= threshold_wl

    # Center all six observations on P1 before applying the weights.
    # This removes the ~23,000 km common offset before summing in cycles.
    with np.errstate(invalid="ignore", over="ignore"):
        float_l1 = (
            weights[1] * (p2 - p1)
            + weights[2] * (p5 - p1)
            + weights[3] * (l1 * (_C / f1) - p1)
            + weights[4] * ((l2 + n_wl) * (_C / f2) - p1)
            + weights[5] * ((l5 + n_wl + n_ewl) * (_C / f5) - p1)
        )
    n1, l1_distance = _nearest(float_l1)
    formal_sigma = sigma / np.sqrt(np.where(count > 0, count, np.nan))
    separation = (0.5 - l1_distance) / formal_sigma**2
    fixed = (
        fixed_ewl
        & fixed_wl
        & (l1_distance <= threshold_l1)
        & (separation >= math.log(min_likelihood_ratio))
    )
    return {
        "N_EWL": n_ewl,
        "N_WL": n_wl,
        "N_L1": np.where(fixed, n1, 0),
        "N_L2": np.where(fixed, n1 - n_wl, 0),
        "N_L5": np.where(fixed, n1 - n_wl - n_ewl, 0),
        "fixed_mask_ewl": fixed_ewl,
        "fixed_mask_wl": fixed_wl,
        "fixed_mask": fixed,
        "fraction_fixed": float(np.mean(fixed)) if fixed.size else 0.0,
        "n_samples": count,
        "float_N_L1": float_l1,
        "sigma_N_L1": formal_sigma,
        "log_likelihood_ratio": separation,
    }


__all__ = [
    "F1",
    "F2",
    "F5",
    "LAMBDA_EWL_15",
    "LAMBDA_EWL_25",
    "LAMBDA_L1",
    "LAMBDA_L2",
    "LAMBDA_L5",
    "LAMBDA_NL",
    "LAMBDA_WL",
    "extra_wide_lane_phase",
    "fix_iono_free_ambiguity",
    "lambda_dual_freq",
    "melbourne_wubbena",
    "melbourne_wubbena_ewl",
    "narrow_lane_phase",
    "resolve_extra_wide_lane",
    "resolve_wide_lane",
    "split_wl_into_l1_l2",
    "tcar_resolve",
    "wide_lane_phase",
]
