"""Quality control for RINEX observations.

``detect_slips(obs)`` selects signals separately for each satellite
and tests for discontinuities within continuous phase-tracking arcs.
Use ``adaptive=True`` for history-based tests with noise or cadence
dependent thresholds. Individual detectors also accept plain arrays.

Single-frequency checks use a phase rate or a comparison against code
on the same carrier. Two carriers enable geometry-free phase checks
and, with both codes present, Melbourne-Wuebbena wide-lane tests.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import numpy as np
import xarray as xr

from . import _native
from ._adaptive import SlipDiagnostics, code_phase_window, gf_predictor, mw_running, sample_steps
from ._signals import epoch_steps, phase_arcs, select_signals, signal_values, validated_slip_masks

_C = 299_792_458.0
_F_L1 = 1575.42e6
_F_L2 = 1227.60e6
_LAMBDA_L1 = _C / _F_L1
_LAMBDA_L2 = _C / _F_L2


def _series(*values: np.ndarray) -> tuple[np.ndarray, ...]:
    """Require aligned epoch series before differencing or stepping a filter."""
    arrays = tuple(np.asarray(value, dtype=float) for value in values)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("observation series must be one-dimensional")
    if any(array.shape != arrays[0].shape for array in arrays[1:]):
        raise ValueError("observation series must match shape")
    return arrays


def _mask(slips: np.ndarray, n: int) -> np.ndarray:
    """Accept boolean and binary numeric flags without coercing NaN to True."""
    mask = np.asarray(slips)
    if mask.shape != (n,):
        raise ValueError(f"slips must match shape ({n},), got {mask.shape}")
    if mask.dtype.kind == "b":
        return mask
    if mask.dtype.kind not in "iuf" or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("slips must contain boolean or binary flags")
    return mask.astype(bool)


def _window(value: int, *, name: str = "window", minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _threshold(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("threshold must be finite and nonnegative")


def _check_pair(first: float, second: float, quantity: str = "frequencies") -> None:
    for x in (first, second):
        if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x <= 0:
            raise ValueError(f"carrier {quantity} must be positive and finite")
    if first == second:
        raise ValueError(f"carrier {quantity} must be distinct")


def _positive(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite")


def detect_slips_phase_only(
    phi_cycles: np.ndarray,
    *,
    threshold_cycles: float = 1.0,
) -> np.ndarray:
    """Flag cycle slips from a single-frequency carrier-phase series.

    Uses the second time difference: a step of 1 cycle in ``phi``
    appears as a step of 1 cycle in the first difference and as a
    delta of 1 cycle in the second difference. For clean data sampled
    densely enough that range rate barely changes between epochs,
    the second difference stays well below 1 cycle.

    Parameters
    ----------
    phi_cycles:
        ``(n_epoch,)`` carrier-phase in cycles. NaN where there's no
        measurement.
    threshold_cycles:
        Detection threshold on the absolute second difference.
        Default 1.0 catches obvious slips and lets quiet noise pass.

    Returns
    -------
    ndarray of bool, shape ``(n_epoch,)``
        True at epoch indices where a slip is detected.
    """
    _threshold(threshold_cycles)
    (phi,) = _series(phi_cycles)
    n = len(phi)
    out = np.zeros(n, dtype=bool)
    if n < 3:
        return out
    d2 = phi[2:] - 2.0 * phi[1:-1] + phi[:-2]
    out[2:] = np.isfinite(d2) & (np.abs(d2) > threshold_cycles)
    return out


def detect_slips_code_phase(
    phi_cycles: np.ndarray,
    p_m: np.ndarray,
    *,
    time: float | np.ndarray | xr.DataArray = 1.0,
    wavelength_m: float = _LAMBDA_L1,
    window: int = 100,
    sigma_multiplier: float = 6.0,
    minimum_threshold_cycles: float = 1.0,
    max_gap_s: float | None = 60,
    resets: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | SlipDiagnostics:
    """Test single-frequency phase against the code on the same carrier.

    Subtract the pseudorange from the carrier range to cancel geometry
    and clock changes. Compare this difference in cycles to the mean
    and population standard deviation over the preceding full window.
    This implements Example 2 of Sanz Subirana, Juan Zornoza and
    Hernández-Pajares (2011), *Examples of single frequency Cycle-Slip
    Detectors*, ESA Navipedia. Data gaps restart the estimate without
    declaring a slip.

    Parameters
    ----------
    phi_cycles, p_m:
        Aligned phase in cycles and code pseudorange in meters. Use NaN
        for missing measurements.
    time:
        Positive sample interval in seconds or the actual observation
        times in numeric seconds, datetime64 values or ``obs.time``.
    wavelength_m:
        Wavelength of this carrier in meters, default GPS L1.
    window:
        Previous samples required in the same arc, at least two.
        No tests occur while warming up or refilling after a slip.
    sigma_multiplier, minimum_threshold_cycles:
        Flag an absolute residual above the larger of the scaled scatter
        and the minimum threshold. Set the latter to zero for no floor.
    max_gap_s, resets:
        Restart after time gaps longer than this (None disables the limit)
        and at True entries of this optional mask. Missing observations
        always restart the estimate.
    return_diagnostics:
        Return a :class:`SlipDiagnostics` with residuals, thresholds and
        scatter in cycles. By default return a boolean slip mask.

    Notes
    -----
    Code noise and multipath can mask small slips. The ionospheric terms
    in code and phase have opposite signs, so rapid changes can resemble
    jumps. Shorter windows adapt faster but give noisier thresholds.
    """
    phase, code = _series(phi_cycles, p_m)
    _positive(wavelength_m, "wavelength_m")
    _positive(sigma_multiplier, "sigma_multiplier")
    _threshold(minimum_threshold_cycles)
    window = _window(window, minimum=2)
    steps = sample_steps(time, len(phase), max_gap_s)
    if resets is not None:
        resets = _mask(resets, len(phase))
    with np.errstate(invalid="ignore"):
        cycles = phase - code / wavelength_m
    result = code_phase_window(
        cycles,
        steps=steps,
        window=window,
        resets=resets,
        max_gap_s=max_gap_s,
        sigma_multiplier=sigma_multiplier,
        minimum_threshold_cycles=minimum_threshold_cycles,
    )
    return result if return_diagnostics else result.slips


def detect_slips_geometry_free(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    *,
    lambda1: float = _LAMBDA_L1,
    lambda2: float = _LAMBDA_L2,
    threshold_m: float = 0.05,
) -> np.ndarray:
    """Flag cycle slips via the geometry-free phase combination.

    ``GF = lambda1 * phi1 - lambda2 * phi2``. Removes geometry and
    the clocks; leaves the ionospheric delay difference plus
    integer-ambiguity terms. Between slips the ionospheric variation
    is slow (millimetres per second at most), so any per-epoch jump
    above ``threshold_m`` is suspicious.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        ``(n_epoch,)`` carrier-phase in cycles on the two frequencies.
    lambda1, lambda2:
        Carrier wavelengths in meters. Defaults are GPS L1 and L2.
    threshold_m:
        First-difference threshold in meters. Default 0.05 m, well
        above typical ionospheric rates.

    Returns
    -------
    ndarray of bool, shape ``(n_epoch,)``
        True where a slip is detected.
    """
    _threshold(threshold_m)
    _check_pair(lambda1, lambda2, "wavelengths")
    phi1, phi2 = _series(phi1_cycles, phi2_cycles)
    gf = lambda1 * phi1 - lambda2 * phi2
    n = len(gf)
    out = np.zeros(n, dtype=bool)
    if n < 2:
        return out
    dgf = np.diff(gf)
    out[1:] = np.isfinite(dgf) & (np.abs(dgf) > threshold_m)
    return out


def detect_slips_gf_polynomial(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    *,
    time: float | np.ndarray | xr.DataArray = 1.0,
    lambda1: float = _LAMBDA_L1,
    lambda2: float = _LAMBDA_L2,
    window: int = 10,
    threshold_m: float | None = None,
    time_constant_s: float = 60,
    max_gap_s: float | None = 60,
    resets: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | SlipDiagnostics:
    """Detect phase jumps against a moving quadratic geometry-free fit.

    This implements the predictor and sampling-dependent threshold from
    Sanz Subirana, Juan Zornoza and Hernández-Pajares (2011), *Detector
    based in carrier phase data: The geometry-free combination*, ESA
    Navipedia. Here gaps restart the history without declaring a slip.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        Two aligned phase series, in full cycles.
    time:
        Positive sample interval in seconds, or the actual observation
        times as numeric seconds, datetime64 values or ``obs.time``.
    lambda1, lambda2:
        Wavelengths in meters. Defaults are GPS L1 and L2.
    window:
        Previous samples in the least-squares prediction, at least three.
        The first ``window`` samples of each arc cannot be tested.
    threshold_m:
        Optional fixed threshold. Otherwise use
        ``1.5 * abs(lambda2-lambda1) * (1 - exp(-dt/time_constant_s)/2)``.
    time_constant_s:
        Positive time scale of the sampling-dependent threshold.
    max_gap_s:
        Restart after gaps larger than this, or None to disable the limit.
        A missing phase always breaks the arc.
    resets:
        Optional boolean mask of known arc starts, such as loss of lock.
    return_diagnostics:
        If True, return a :class:`SlipDiagnostics` with residuals and
        thresholds in meters. Otherwise return a boolean slip mask.

    Notes
    -----
    Fast ionospheric variation may resemble a slip. Pairs of integer
    jumps with nearly equal changes in meters may be missed.
    """
    first, second = _series(phi1_cycles, phi2_cycles)
    _check_pair(lambda1, lambda2, "wavelengths")
    window = _window(window, minimum=3)
    if threshold_m is not None:
        _threshold(threshold_m)
    _positive(time_constant_s, "time_constant_s")
    steps = sample_steps(time, len(first), max_gap_s)
    if resets is not None:
        resets = _mask(resets, len(first))
    with np.errstate(invalid="ignore"):
        gf = lambda1 * first - lambda2 * second
    result = gf_predictor(
        gf,
        steps=steps,
        window=window,
        resets=resets,
        max_gap_s=max_gap_s,
        threshold_m=threshold_m,
        maximum_m=1.5 * abs(lambda2 - lambda1),
        time_constant_s=time_constant_s,
    )
    return result if return_diagnostics else result.slips


def _mw_cycles(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    f1: float,
    f2: float,
) -> np.ndarray:
    """Melbourne-Wuebbena ambiguity in wide-lane cycles."""
    _check_pair(f1, f2)
    phi1, phi2, p1, p2 = _series(phi1_cycles, phi2_cycles, p1_m, p2_m)
    lam1 = _C / f1
    lam2 = _C / f2
    with np.errstate(invalid="ignore"):
        return (phi1 - phi2) - (f1 - f2) / (f1 + f2) * (p1 / lam1 + p2 / lam2)


def detect_slips_mw(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    *,
    f1: float = _F_L1,
    f2: float = _F_L2,
    threshold_cycles: float = 0.5,
) -> np.ndarray:
    """Flag cycle slips via the Melbourne-Wuebbena combination.

    In cycles of the wide-lane wavelength:

    ``MW = (phi1 - phi2) - (f1 - f2)/(f1 + f2) * (p1/lambda1 + p2/lambda2)``

    cancels geometry and most of the ionosphere, leaving
    ``N_WL = N1 - N2`` plus noise dominated by the code term. The
    first-difference noise scales linearly with code RMS. For noisy
    code measurements see :func:`detect_slips_mw_adaptive`.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        ``(n_epoch,)`` carrier-phase in cycles on the two frequencies.
    p1_m, p2_m:
        ``(n_epoch,)`` code pseudorange in meters on the same
        frequencies.
    f1, f2:
        Carrier frequencies in Hz. Defaults are GPS L1 and L2.
    threshold_cycles:
        First-difference threshold in wide-lane cycles. Default 0.5.

    Returns
    -------
    ndarray of bool, shape ``(n_epoch,)``
        True where a slip is detected.
    """
    _threshold(threshold_cycles)
    mw = _mw_cycles(phi1_cycles, phi2_cycles, p1_m, p2_m, f1, f2)
    n = len(mw)
    out = np.zeros(n, dtype=bool)
    if n < 2:
        return out
    dmw = np.diff(mw)
    out[1:] = np.isfinite(dmw) & (np.abs(dmw) > threshold_cycles)
    return out


def detect_slips_mw_adaptive(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    *,
    time: float | np.ndarray | xr.DataArray = 1.0,
    f1: float = _F_L1,
    f2: float = _F_L2,
    sigma_multiplier: float = 4.0,
    initial_sigma_cycles: float = 0.5,
    minimum_threshold_cycles: float = 0.5,
    min_history: int = 1,
    max_gap_s: float | None = 60,
    resets: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | SlipDiagnostics:
    """Detect jumps in the Melbourne-Wuebbena wide-lane ambiguity.

    The running mean and scatter follow equation 2 of Sanz Subirana,
    Juan Zornoza and Hernández-Pajares (2011), *Detector based in code
    and carrier phase data: The Melbourne-Wübbena combination*, ESA
    Navipedia. Each sample is compared to the preceding arc statistics
    before updating the mean. A detected jump restarts the estimate at
    the current sample. Gaps reset the history without declaring a slip.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        Aligned phases in full cycles.
    p1_m, p2_m:
        Corresponding code pseudoranges in meters.
    time:
        Sample interval in seconds or the observation time axis.
    f1, f2:
        Carrier frequencies in Hz, default GPS L1 and L2.
    sigma_multiplier, initial_sigma_cycles:
        Positive threshold multiplier and initial scatter in wide-lane
        cycles. The default limit on the second epoch is two cycles.
    minimum_threshold_cycles:
        Lower limit in wide-lane cycles, guarding against estimates
        that approach zero on quiet arcs. Set to zero for no floor.
    min_history:
        Previous samples needed for a comparison. Increase above one
        to allow more time to learn the noise of a new arc.
    max_gap_s, resets:
        Restart after time gaps exceeding this limit (None disables it)
        and at True entries in this optional boolean mask. Missing data
        always restart the history.
    return_diagnostics:
        If True, return a :class:`SlipDiagnostics` with residuals, limits
        and scatter in wide-lane cycles. Otherwise return a boolean mask.

    Notes
    -----
    Equal integer jumps on the two carriers cancel. Strong multipath at
    acquisition can distort the running mean and hide small slips.
    """
    _positive(sigma_multiplier, "sigma_multiplier")
    _positive(initial_sigma_cycles, "initial_sigma_cycles")
    _threshold(minimum_threshold_cycles)
    min_history = _window(min_history, name="min_history")
    cycles = _mw_cycles(phi1_cycles, phi2_cycles, p1_m, p2_m, f1, f2)
    steps = sample_steps(time, len(cycles), max_gap_s)
    if resets is not None:
        resets = _mask(resets, len(cycles))
    result = mw_running(
        cycles,
        steps=steps,
        resets=resets,
        max_gap_s=max_gap_s,
        sigma_multiplier=sigma_multiplier,
        initial_sigma_cycles=initial_sigma_cycles,
        minimum_threshold_cycles=minimum_threshold_cycles,
        min_history=min_history,
    )
    return result if return_diagnostics else result.slips


def _phase_candidates(
    phase: np.ndarray,
    continuous: np.ndarray,
    steps: np.ndarray,
    threshold: float,
    max_step: float | None,
) -> tuple[np.ndarray, int]:
    """Extrapolate the last rate using the actual spacing of three epochs."""
    out = np.zeros(len(phase), dtype=bool)
    good = continuous[1:]
    if max_step is not None:
        good = good & (steps <= max_step)
    tested = good[1:] & good[:-1]
    count = int(tested.sum())
    if count:
        rate = np.diff(phase) / steps
        residual = np.diff(rate) * steps[1:]
        out[2:] = tested & (np.abs(residual) > threshold)
        # A single permanent step makes two opposite second differences.
        # Suppress its compensating pulse when the original rate resumes.
        resumed = np.abs((rate[2:] - rate[:-2]) * steps[2:]) <= threshold
        out[3:] &= ~(out[2:-1] & resumed)
    return out, count


def _dual_candidates(
    first: np.ndarray,
    second: np.ndarray,
    code1: np.ndarray,
    code2: np.ndarray,
    *,
    f1: float,
    f2: float,
    valid: np.ndarray,
    starts: np.ndarray,
    steps: np.ndarray,
    adaptive: bool,
    mw_limit: float,
    gf_limit: float | None,
) -> tuple[np.ndarray, int, int]:
    """Prefer MW at transitions with complete code. Check GF at code dropouts."""
    continuous = valid & ~starts
    dual_code = np.isfinite(code1) & np.isfinite(code2)
    mw = continuous.copy()
    mw[1:] &= dual_code[1:] & dual_code[:-1]
    gf = continuous & ~mw
    lam1, lam2 = _C / f1, _C / f2
    flags = np.zeros(len(first), dtype=bool)
    if not adaptive:
        n_mw, n_gf = int(mw.sum()), int(gf.sum())
        if n_mw:
            flags |= mw & detect_slips_mw(
                first, second, code1, code2, f1=f1, f2=f2, threshold_cycles=mw_limit
            )
        if n_gf:
            flags |= gf & detect_slips_geometry_free(
                first,
                second,
                lambda1=lam1,
                lambda2=lam2,
                threshold_m=0.05 if gf_limit is None else gf_limit,
            )
        return flags, n_mw, n_gf

    # Neither method may use a rejected half-cycle phase in its history.
    first = np.where(valid, first, np.nan)
    n_mw = n_gf = 0
    if mw.any():
        wide_lane = mw_running(
            _mw_cycles(first, second, code1, code2, f1, f2),
            steps=steps,
            resets=starts,
            max_gap_s=None,
            sigma_multiplier=4,
            initial_sigma_cycles=0.5,
            minimum_threshold_cycles=mw_limit,
            min_history=5,
        )
        n_mw = int(wide_lane.tested.sum())
        flags |= wide_lane.slips
    if gf.any():
        # A GF check only occurs next to a missing code. This already
        # restarts MW. Carry MW detections into the phase history too.
        predictor = gf_predictor(
            lam1 * first - lam2 * second,
            steps=steps,
            window=10,
            resets=starts | flags,
            max_gap_s=None,
            threshold_m=gf_limit,
            maximum_m=1.5 * abs(lam2 - lam1),
            time_constant_s=60,
            evaluate=gf,
        )
        n_gf = int(predictor.tested.sum())
        flags |= predictor.slips
    return flags, n_mw, n_gf


def detect_slips(
    obs: xr.Dataset,
    *,
    threshold_cycles_mw: float = 0.5,
    threshold_m_gf: float | None = None,
    threshold_cycles_phase: float = 1.0,
    nav: xr.Dataset | None = None,
    bands: tuple[int, int] | None = None,
    max_gap_s: float | None = None,
    max_phase_step_s: float | None = 1.0,
    max_gf_step_m: float | None = None,
    reject_half_cycle: bool = True,
    adaptive: bool = False,
    as_mask: bool = False,
) -> dict:
    """Report cycle-slip candidates and actual coverage by satellite.

    Keep a single pair of tracking codes per satellite over the selected
    span. At adjacent, valid epochs use Melbourne-Wuebbena (MW) when both
    codes and phases are present. Use geometry-free (GF) phase changes
    where a code drops out. For a single carrier, extrapolate the previous
    phase rate using the actual time steps. The adaptive option replaces
    these checks with predictions from recent observations. No numerical
    test crosses a tracking interruption, receiver power event or large
    data gap.

    Parameters
    ----------
    obs:
        RINEX observations. Load with ``useindicators=True`` to include
        reported loss of lock and half-cycle status in the checks.
    threshold_cycles_mw, threshold_m_gf, threshold_cycles_phase:
        Absolute thresholds for the three methods. GF defaults to 0.05 m
        in fixed mode. Adaptive MW and code-phase checks use the cycle
        thresholds as lower bounds. Adaptive GF uses a cadence-dependent
        threshold unless a value is given. Tune thresholds to code noise,
        dynamics and sampling interval. An MW-only check cannot detect
        equal integer jumps on both carriers.
    nav:
        Optional navigation data to supply missing GLONASS channel
        assignments. Unknown FDMA frequencies allow only a single-phase
        check on those signals.
    bands:
        Optional two RINEX band numbers, for example ``(1, 5)`` for E1/E5a.
    max_gap_s:
        Maximum time between adjacent samples of a continuous arc,
        default 1.5 times the median time step.
    max_phase_step_s:
        Upper limit in seconds for single-phase checks. The conservative
        1 s default avoids interpreting orbital curvature in sparse data
        as slips. Use None to disable this limit.
    max_gf_step_m:
        Optional upper limit on the absolute change in the geometry-free
        phase combination between adjacent samples of every dual-carrier
        arc. Flag larger steps and restart the numerical estimators there.
        This runs even with complete code and during predictor warm-up.
        Choose a limit appropriate for the receiver, sampling rate and
        ionospheric activity. A low limit can reject genuine ionospheric
        changes or noisy carrier observations. Disabled by default.
    reject_half_cycle:
        Exclude RINEX 3/4 phases with LLI bit 1 set, default True.
    adaptive:
        Use :func:`detect_slips_mw_adaptive` after five samples on two
        frequencies with complete code. Use :func:`detect_slips_gf_polynomial`
        at code dropouts after ten continuous dual-phase samples.
        On a single frequency use :func:`detect_slips_code_phase` with
        100 samples of history, falling back to the phase rate if there
        is no complete window or the wavelength is unknown. Warm-up and
        missing measurements reduce the number of comparisons.
    as_mask:
        Return epoch flags as boolean arrays aligned with ``obs.time``
        instead of lists of epoch indices. Pass these directly to
        repair, smoothing and multipath routines.

    Returns
    -------
    dict
        ``slips_by_sv`` maps each SV to a list of candidate epoch indices,
        including loss-of-lock reports. ``methods_by_sv`` lists the primary
        numerical check (``mw``, ``gf``, ``code_phase``, ``phase``, ``gf_step``, or ``none``).
        For each SV,
        ``checks_by_sv`` counts comparisons by method, ``signals_by_sv``
        records the selected variables and frequencies in Hz, and
        ``loss_of_lock_by_sv`` lists receiver-reported events separately.
        ``arc_starts_by_sv`` marks the first valid sample after a gap or
        receiver event, as well as valid slip candidates. Use these
        boundaries to restart a Hatch filter. If ``max_gf_step_m`` is set,
        ``gf_jumps_by_sv`` lists the events marked by that check. Its
        ``gf_step`` comparison count overlaps the other dual-carrier tests.

    Raises
    ------
    ValueError
        If there is no carrier phase, times are out of order or detection
        parameters are invalid.
    """
    if not isinstance(adaptive, (bool, np.bool_)):
        raise ValueError("adaptive must be a boolean")
    for threshold in (threshold_cycles_mw, threshold_cycles_phase):
        _threshold(threshold)
    if threshold_m_gf is not None:
        _threshold(threshold_m_gf)
    if max_phase_step_s is not None:
        _positive(max_phase_step_s, "max_phase_step_s")
    if max_gf_step_m is not None:
        _positive(max_gf_step_m, "max_gf_step_m")
    if not any(
        isinstance(name, str) and name.startswith("L") and 2 <= len(name) <= 3 and name[1].isdigit()
        for name in obs.data_vars
    ):
        raise ValueError("detect_slips requires a carrier-phase variable such as L1C or L1")

    pairs = select_signals(obs, nav=nav, bands=bands, reject_half_cycle=reject_half_cycle)
    first, second, code1, code2 = (
        signal_values(obs, pairs, role) for role in ("l1", "l2", "p1", "p2")
    )
    arcs = phase_arcs(
        obs,
        pairs,
        max_gap_s=max_gap_s,
        reject_half_cycle=reject_half_cycle,
        phases=(first, second),
    )
    steps = epoch_steps(obs)

    def events(mask: np.ndarray) -> np.ndarray | list[int]:
        return mask.copy() if as_mask else np.flatnonzero(mask).tolist()

    slips_by_sv: dict[str, np.ndarray | list[int]] = {}
    methods_by_sv: dict[str, str] = {}
    checks_by_sv: dict[str, dict[str, int]] = {}
    signals_by_sv: dict[str, dict] = {}
    loss_of_lock: dict[str, np.ndarray | list[int]] = {}
    arc_starts: dict[str, np.ndarray | list[int]] = {}
    gf_jumps: dict[str, np.ndarray | list[int]] = {}

    for j, pair in enumerate(pairs):
        label = pair.sv if "sv" in obs.dims else "<single>"
        flags = arcs.loss_of_lock[:, j].copy()
        loss_of_lock[label] = events(flags)
        checks = {"mw": 0, "gf": 0, "phase": 0}
        if adaptive:
            checks["code_phase"] = 0
        f1, f2 = pair.f1_hz, pair.f2_hz
        starts = arcs.start[:, j]
        if max_gf_step_m is not None:
            checks["gf_step"] = 0
            jumps = np.zeros_like(flags)
            if f1 is not None and f2 is not None:
                continuous = arcs.valid[:, j] & ~starts
                checks["gf_step"] = int(continuous.sum())
                jumps = continuous & detect_slips_geometry_free(
                    first[:, j],
                    second[:, j],
                    lambda1=_C / f1,
                    lambda2=_C / f2,
                    threshold_m=max_gf_step_m,
                )
                flags |= jumps
                starts = starts | jumps
            gf_jumps[label] = events(jumps)
        if f1 is not None and f2 is not None:
            candidates, checks["mw"], checks["gf"] = _dual_candidates(
                first[:, j],
                second[:, j],
                code1[:, j],
                code2[:, j],
                f1=f1,
                f2=f2,
                valid=arcs.valid[:, j],
                starts=starts,
                steps=steps,
                adaptive=adaptive,
                mw_limit=threshold_cycles_mw,
                gf_limit=threshold_m_gf,
            )
            flags |= candidates
        elif pair.l1 is not None:
            if adaptive and f1 is not None and pair.p1:
                phase = np.where(arcs.valid[:, j], first[:, j], np.nan)
                single = code_phase_window(
                    phase - code1[:, j] / (_C / f1),
                    steps=steps,
                    window=100,
                    resets=arcs.start[:, j],
                    max_gap_s=None,
                    sigma_multiplier=6,
                    minimum_threshold_cycles=threshold_cycles_phase,
                )
                checks["code_phase"] = int(single.tested.sum())
                flags |= single.slips
            if not checks.get("code_phase"):
                continuous = arcs.valid[:, j] & ~arcs.start[:, j]
                candidates, checks["phase"] = _phase_candidates(
                    first[:, j], continuous, steps, threshold_cycles_phase, max_phase_step_s
                )
                flags |= candidates

        slips_by_sv[label] = events(flags)
        arc_starts[label] = events(arcs.start[:, j] | (flags & arcs.valid[:, j]))
        methods_by_sv[label] = next((name for name, count in checks.items() if count), "none")
        checks_by_sv[label] = checks
        signals_by_sv[label] = {
            "l1": pair.l1,
            "l2": pair.l2,
            "p1": pair.p1,
            "p2": pair.p2,
            "f1_hz": f1,
            "f2_hz": f2,
        }

    report: dict = {
        "slips_by_sv": slips_by_sv,
        "methods_by_sv": methods_by_sv,
        "checks_by_sv": checks_by_sv,
        "signals_by_sv": signals_by_sv,
        "loss_of_lock_by_sv": loss_of_lock,
        "arc_starts_by_sv": arc_starts,
    }
    if max_gf_step_m is not None:
        report["gf_jumps_by_sv"] = gf_jumps
    return report


def _divergence_weight(f1: float, f2: float) -> float:
    """Twice f2² / (f1² - f2²), keeping the small frequency difference explicit."""
    _check_pair(f1, f2)
    first, second = float(f1), float(f2)
    return 2 * (second / (first - second)) / (1 + first / second)


def mp1(
    p1_m: np.ndarray,
    l1_m: np.ndarray,
    l2_m: np.ndarray,
    *,
    f1: float = _F_L1,
    f2: float = _F_L2,
) -> np.ndarray:
    """TEQC-style MP1 multipath combination on the primary frequency.

    ``MP1 = P1 - (1 + 2/(alpha - 1)) * L1 + (2/(alpha - 1)) * L2``

    with ``alpha = (f1/f2)^2``. Cancels the geometric range, clocks,
    troposphere and first-order ionospheric terms. The result includes
    carrier ambiguity, hardware biases, multipath and measurement noise.
    The two phase terms can amplify noise on closely spaced carriers.

    Parameters
    ----------
    p1_m:
        Primary-frequency pseudorange in meters.
    l1_m, l2_m:
        Carrier phase on the two frequencies, in meters (cycles times
        the wavelength). All inputs must have the same shape.
    f1, f2:
        Frequencies in Hz. Defaults are GPS L1, L2.

    Returns
    -------
    ndarray
        MP1 in meters at each input sample.
    """
    weight = _divergence_weight(f1, f2)
    code, first, second = (np.asarray(x, dtype=float) for x in (p1_m, l1_m, l2_m))
    if not code.shape == first.shape == second.shape:
        raise ValueError("code and both phase arrays must match shape")
    # Cancel the shared satellite distance before multiplying the phase
    # difference. This also avoids allocating two weighted phase arrays.
    with np.errstate(invalid="ignore"):
        difference = first - second
        difference *= weight
        result = code - first
        result -= difference
    return result


def mp2(
    p2_m: np.ndarray,
    l1_m: np.ndarray,
    l2_m: np.ndarray,
    *,
    f1: float = _F_L1,
    f2: float = _F_L2,
) -> np.ndarray:
    """TEQC-style MP2 multipath combination on the secondary frequency.

    ``MP2 = P2 - (2*alpha/(alpha - 1)) * L1 + (2*alpha/(alpha - 1) - 1) * L2``

    with ``alpha = (f1/f2)^2``. Same cancellation properties as
    :func:`mp1` but on the second-frequency code.
    """
    return mp1(p2_m, l2_m, l1_m, f1=f2, f2=f1)


def multipath_rms(mp_m: np.ndarray, slips: np.ndarray | None = None) -> float:
    """Per-arc RMS of an MP series, averaged across arcs.

    Splits ``mp_m`` at True entries in ``slips`` (or treats the whole series
    as a single arc when ``slips`` is None), subtracts each arc's mean,
    and returns the average RMS across arcs. NaN samples are dropped.
    Arcs shorter than 2 valid samples are skipped.

    Parameters
    ----------
    mp_m:
        ``(n_epoch,)`` MP series from :func:`mp1` or :func:`mp2`.
    slips:
        Optional ``(n_epoch,)`` bool mask marking cycle-slip epochs;
        each True splits the series into a new arc.

    Returns
    -------
    float
        Arc-averaged RMS in meters. NaN if no arc has enough samples.
    """
    (mp,) = _series(mp_m)
    flags = None if slips is None else _mask(slips, len(mp))
    return _multipath_arcs(mp, flags, 2)[0]


def _multipath_arcs(
    mp: np.ndarray,
    flags: np.ndarray | None,
    minimum: int,
    out: np.ndarray | None = None,
) -> tuple[float, int, int]:
    """Compute mean arc RMS, sample count and arc count, optionally writing residuals."""
    starts = np.array([0], dtype=np.intp)
    if flags is not None:
        starts = np.r_[0, np.flatnonzero(flags[1:]) + 1]
    finite = np.isfinite(mp)
    keep = None
    if not finite.all():
        # A slip on a missing epoch still separates the observations
        # before and after it. Drop empty arcs after remapping the starts.
        keep = np.flatnonzero(finite)
        mp = mp[keep]
        starts = np.unique(np.searchsorted(keep, starts))
        starts = starts[starts < len(mp)]
    if len(mp) < minimum:
        return float("nan"), 0, 0
    if starts.size == 1:
        residual = mp - mp[0]
        if out is not None:
            out[finite] = residual - residual.mean()
        return float(np.std(residual)), len(mp), 1

    counts = np.diff(np.r_[starts, len(mp)])
    usable = counts >= minimum
    if not usable.any():
        return float("nan"), 0, 0
    # Center first on a nearby observation. Directly subtracting squared
    # moments can lose sub-meter variations on a large ambiguity offset.
    residual = mp - np.repeat(mp[starts], counts)
    means = np.add.reduceat(residual, starts) / counts
    residual -= np.repeat(means, counts)
    if out is not None:
        if not usable.all():
            residual[~np.repeat(usable, counts)] = np.nan
        if keep is None:
            out[:] = residual
        else:
            out[keep] = residual
    np.square(residual, out=residual)
    sums = np.add.reduceat(residual, starts)
    sizes = counts[usable]
    return float(np.sqrt(sums[usable] / sizes).mean()), int(sizes.sum()), len(sizes)


def code_multipath(
    obs: xr.Dataset,
    *,
    nav: xr.Dataset | None = None,
    bands: tuple[int, int] | None = None,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
    max_gap_s: float | None = None,
    reject_half_cycle: bool = True,
    min_arc_samples: int = 2,
) -> xr.Dataset:
    """Estimate code multipath and noise on mixed-constellation observations.

    Form :func:`mp1` and :func:`mp2` from two phase observations and each
    available code. Remove the arithmetic mean within every continuous
    phase-tracking arc to cancel the unknown ambiguity and constant
    biases. A missing code excludes that sample without splitting the
    phase arc. These residuals include measurement noise and any variable
    biases. Constant multipath is removed along with the arc mean.

    Parameters
    ----------
    obs:
        RINEX observations. Load with ``useindicators=True`` to recognize
        loss of lock and half-cycle ambiguity. Satellite order is preserved.
    nav:
        Optional navigation data for GLONASS frequency channels absent
        from the observation header.
    bands:
        Two RINEX band numbers in primary and secondary order, such as
        ``(1, 5)``. By default choose a fixed signal pair per satellite
        favoring code samples on either band with both carriers available.
    slip_masks:
        Optional additional Boolean arc starts keyed by satellite, each
        aligned with the full time axis. For example, pass the
        ``slips_by_sv`` from ``detect_slips(..., as_mask=True)`` after
        checking the selected phases. The two analyses may favor different
        signals. Use ``bands`` to restrict the choice.
    max_gap_s:
        A longer gap between epochs restarts the arc. Default 1.5 times
        the median observed step. Missing phases, receiver power events
        and loss of lock also restart the arc.
    reject_half_cycle:
        Exclude RINEX 3/4 phases marked with possible half-cycle ambiguity.
    min_arc_samples:
        Minimum number of valid code samples on an arc for the band being
        evaluated, at least two.

    Returns
    -------
    xarray.Dataset
        ``mp1`` and ``mp2`` are centered residuals in meters on ``(time, sv)``.
        ``arc_start`` marks the dual-phase tracking boundaries before sample
        count filtering. Each band has per-satellite ``_samples``, ``_arcs``
        and ``_rms`` variables. RMS is the equal-weight mean of population
        RMS values over the retained arcs, as in :func:`multipath_rms`.
        Coordinates identify the selected observation names (``l1``, ``l2``,
        ``p1``, ``p2``) and frequencies (``f1_hz``, ``f2_hz``). Unavailable
        estimates are NaN with zero sample counts.
    """
    minimum = _window(min_arc_samples, name="min_arc_samples", minimum=2)
    masks = validated_slip_masks(obs, slip_masks)
    pairs = select_signals(
        obs,
        nav=nav,
        bands=bands,
        reject_half_cycle=reject_half_cycle,
        prefer_multipath=True,
    )
    first, second = (signal_values(obs, pairs, name) for name in ("l1", "l2"))
    arcs = phase_arcs(
        obs,
        pairs,
        max_gap_s=max_gap_s,
        reject_half_cycle=reject_half_cycle,
        phases=(first, second),
    )
    for j, pair in enumerate(pairs):
        if pair.sv in masks:
            arcs.start[:, j] |= masks[pair.sv] & arcs.valid[:, j]
        if pair.f1_hz is not None and pair.f2_hz is not None:
            first[:, j] *= _C / pair.f1_hz
            second[:, j] *= _C / pair.f2_hz
    first[~arcs.valid] = np.nan
    boundaries = arcs.start
    del arcs  # Release full-size validity and receiver flag masks before allocating both bands.

    labels = np.asarray([p.sv for p in pairs], dtype=str)
    result = xr.Dataset(coords={"time": obs.time.variable, "sv": labels})
    for coord in ("time_residual_ps", "epoch_flag", "receiver_clock_offset"):
        if coord in obs and obs[coord].dims == ("time",):
            result.coords[coord] = obs[coord].variable
    for role in ("l1", "l2", "p1", "p2"):
        names = np.asarray([getattr(p, role) or "" for p in pairs], dtype=str)
        result.coords[role] = ("sv", names)
    for role in ("f1_hz", "f2_hz"):
        freq = np.asarray([getattr(p, role) for p in pairs], dtype=float)
        result.coords[role] = ("sv", freq, {"units": "Hz"})
    result["arc_start"] = (("time", "sv"), boundaries)
    for role, name, method in (("p1", "mp1", mp1), ("p2", "mp2", mp2)):
        codes = signal_values(obs, pairs, role)
        centered = np.full_like(first, np.nan)
        rms = np.full(len(pairs), np.nan)
        samples = np.zeros(len(pairs), dtype=np.int64)
        n_arcs = np.zeros(len(pairs), dtype=np.int64)
        for j, pair in enumerate(pairs):
            if pair.f1_hz is None or pair.f2_hz is None or getattr(pair, role) is None:
                continue
            raw = method(codes[:, j], first[:, j], second[:, j], f1=pair.f1_hz, f2=pair.f2_hz)
            rms[j], samples[j], n_arcs[j] = _multipath_arcs(
                raw, boundaries[:, j], minimum, centered[:, j]
            )
        del codes
        result[name] = (("time", "sv"), centered, {"units": "m"})
        result[name + "_rms"] = ("sv", rms, {"units": "m", "long_name": "Mean RMS over arcs"})
        result[name + "_samples"] = ("sv", samples)
        result[name + "_arcs"] = ("sv", n_arcs)
    result.attrs["min_arc_samples"] = minimum
    for key in ("marker_name", "time_system", "interval", "filename"):
        if key in obs.attrs:
            result.attrs[key] = obs.attrs[key]
    return result


def hatch_filter(
    pr_m: np.ndarray,
    phase_m: np.ndarray,
    *,
    window: int = 100,
    slips: np.ndarray | None = None,
) -> np.ndarray:
    """Carrier-smooth a code pseudorange series via the Hatch filter.

    The recursion is

        P_s[k] = (P[k] + (m - 1) * (P_s[k-1] + (phi[k] - phi[k-1]))) / m

    where ``m`` ramps from 1 up to ``window`` as samples accumulate.
    The carrier phase tracks range cleanly between slips, so the
    smoothed pseudorange inherits carrier-grade noise while keeping
    the code's absolute scale (no integer ambiguity).

    Parameters
    ----------
    pr_m:
        ``(n_epoch,)`` raw code pseudorange in meters. NaN where
        there's no observation.
    phase_m:
        ``(n_epoch,)`` carrier phase in meters (cycles times the
        wavelength). NaN where there's no observation.
    window:
        Maximum smoothing window in epochs. Default 100 (a common
        choice; larger windows give smoother output but more lag if
        the ionosphere drifts).
    slips:
        Optional ``(n_epoch,)`` bool mask. ``True`` at any epoch
        resets the filter to take the raw ``pr_m`` value (i.e. as
        if the SV had just been reacquired). Pair with the output
        of :func:`detect_slips_mw` or similar.

    Returns
    -------
    ndarray
        ``(n_epoch,)`` smoothed pseudorange in meters. NaN epochs in
        either input map to NaN in the output and reset the filter.

    Raises
    ------
    ValueError
        If observations or flags are misaligned, a flag is nonbinary,
        or ``window`` is not a positive integer.
    """
    pr, phi = _series(pr_m, phase_m)
    # Longer windows have the same effect and may exceed the C++ range.
    window = min(_window(window), max(len(pr), 1))
    if slips is not None:
        slips = _mask(slips, len(pr))

    if _native.have_hatch_filter():
        if slips is None:
            slips_u8 = np.empty(0, dtype=np.uint8)
        else:
            slips_u8 = np.ascontiguousarray(slips, dtype=np.uint8)
        return np.asarray(
            _native.hatch_filter(
                np.ascontiguousarray(pr), np.ascontiguousarray(phi), slips_u8, window
            )
        )

    if window == 1:
        return np.where(np.isfinite(pr) & np.isfinite(phi), pr, np.nan)

    # The recursion is inherently serial. Convert small blocks to Python
    # floats once, avoiding NumPy scalar dispatch at every arithmetic
    # operation while keeping the same operation order as the C++ kernel.
    out = np.empty_like(pr)
    block = 1024
    finite = math.isfinite
    previous = prev_phi = 0.0
    m = 0
    for start in range(0, len(pr), block):
        stop = start + block
        code = pr[start:stop].tolist()
        phase = phi[start:stop].tolist()
        reset = slips[start:stop].tolist() if slips is not None else [False] * len(phase)
        for i, carrier in enumerate(phase):
            raw = code[i]
            if not (finite(carrier) and finite(raw)):
                m = 0
                code[i] = math.nan
                continue
            if not m or reset[i]:
                m = 1
                previous = raw
            else:
                if m < window:
                    m += 1
                previous = (raw + (m - 1) * (previous + (carrier - prev_phi))) / m
                code[i] = previous
            prev_phi = carrier
        out[start:stop] = code
    return out


def hatch_filter_divergence_free(
    pr_m: np.ndarray,
    phase1_m: np.ndarray,
    phase2_m: np.ndarray,
    *,
    f1: float = _F_L1,
    f2: float = _F_L2,
    window: int = 100,
    slips: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth primary code with two phases that track its ionospheric drift.

    A changing ionosphere delays code and advances phase. The ordinary
    single-carrier Hatch filter can therefore develop a bias that increases
    with its window. Here the propagation phase is

    ``L1 + 2 * (L1 - L2) / ((f1 / f2)**2 - 1)``.

    This has the same first-order ionospheric delay as the primary code.
    The smoothed code retains that delay and still needs an ionospheric
    correction for positioning. Closely spaced frequencies amplify phase
    noise in this combination.

    Pass aligned one-dimensional pseudorange at ``f1`` and carrier phases at
    ``f1`` and ``f2``, all in meters. Multiply cycles by each carrier's wavelength
    first. Frequencies are in Hz and default to GPS L1 and L2. To smooth
    secondary code, reverse both the phases and the frequencies.

    Returns a series in meters. As in :func:`hatch_filter`, ``window`` is the
    maximum number of epochs. Flag cycle slips on either phase and breaks
    in tracking with ``slips`` to restart at the current raw code. A nonfinite
    sample in any series yields NaN and resets the next valid sample.

    References
    ----------
    ESA Navipedia, "Code-Carrier Divergence Effect", equations 7 and 8.
    https://gssc.esa.int/navipedia/index.php/Code-Carrier_Divergence_Effect
    """
    weight = _divergence_weight(f1, f2)
    code, first, second = _series(pr_m, phase1_m, phase2_m)
    with np.errstate(invalid="ignore"):
        propagation = first - second
        propagation *= weight
        propagation += first
    return hatch_filter(code, propagation, window=window, slips=slips)


def _apply_jumps(phase: np.ndarray, events: np.ndarray, jumps: np.ndarray) -> np.ndarray:
    """Subtract cumulative integer corrections, writing each epoch once."""
    if not jumps.any():
        return phase.copy()
    if jumps.size == 1:
        out = phase.copy()
        out[events[0] :] -= jumps[0]
        return out
    # Reuse the output buffer for the cumulative integer correction.
    out = np.zeros_like(phase)
    out[events] = jumps
    np.cumsum(out, out=out)
    np.subtract(phase, out, out=out)
    return out


def repair_slips(
    phase_cycles: np.ndarray,
    slips: np.ndarray,
    *,
    fit_window: int = 5,
) -> np.ndarray:
    """Repair integer cycle slips in a single-signal phase series.

    For each slip flagged in ``slips``, a least-squares line is fit to
    the last ``fit_window`` pre-slip epochs, the expected phase at the
    slip epoch is predicted by extrapolation, and the rounded integer
    residual (in cycles) is subtracted from all subsequent phase
    samples. The detector decides where the slips are; this routine
    is just the integer-jump correction.

    Reliability notes:

    - The linear-extrapolation model breaks down at low elevation where
      the ionosphere accelerates. For long-arc repair, prefer a dual-
      frequency MW+GF estimate (see :func:`repair_slips_dual`).
    - Slips closer together than ``fit_window`` epochs are repaired
      against the already-repaired segment, which works only if the
      first slip was estimated correctly.

    Parameters
    ----------
    phase_cycles:
        ``(n_epoch,)`` carrier phase in cycles. NaN where there's no
        observation.
    slips:
        ``(n_epoch,)`` bool mask. ``True`` at every epoch where a slip
        was detected (typically the output of :func:`detect_slips_mw`
        or similar).
    fit_window:
        Number of pre-slip epochs used for the extrapolation fit.
        Default 5; use larger for cleaner data, smaller for fast-
        varying conditions.

    Returns
    -------
    ndarray
        ``(n_epoch,)`` repaired phase in cycles. Same shape and NaN
        pattern as the input; finite epochs after a detected slip are
        shifted by an integer.
    """
    (phase,) = _series(phase_cycles)
    slips = _mask(slips, len(phase))
    fit_window = _window(fit_window, name="fit_window", minimum=2)
    events = np.flatnonzero(slips[2:]) + 2
    events = events[np.isfinite(phase[events])]
    if not events.size:
        return phase.copy()

    # For a line fitted on epochs 0..w-1, the least-squares prediction
    # at w is a fixed weighted sum. Center the phase locally to avoid
    # fitting a very large intercept to sub-cycle changes.
    w = min(fit_window, int(events[-1]))
    weights = -2.0 / w + np.arange(w) * (6.0 / (w * (w - 1)))
    if events[0] >= w and np.all(np.diff(events) >= w):
        # No previous jump occurs inside a fit window. A constant phase
        # offset cancels in every residual, so all fits are independent.
        windows = np.lib.stride_tricks.sliding_window_view(phase, w)[events - w]
        if np.isfinite(windows).all():
            origins = windows[:, -1]
            predicted = np.einsum("ij,j->i", windows - origins[:, None], weights)
            jumps = np.rint((phase[events] - origins) - predicted)
            return _apply_jumps(phase, events, jumps)

    # Overlapping fits need the preceding corrected samples. Finalize
    # each segment up to the next event instead of rewriting every tail.
    out = phase.copy()
    offset = 0
    start = 0
    for k in events.tolist():
        if offset:
            out[start:k] -= offset
        start = k
        y = out[max(0, k - w) : k]
        valid = np.isfinite(y)
        if len(y) == w and valid.all():
            origin = y[-1]
            estimate = weights @ (y - origin)
        else:
            # An early event or missing observations change the fit
            # weights. Keep the original epoch spacing of valid samples.
            if valid.sum() < 2:
                continue
            x = np.arange(-len(y), 0, dtype=float)[valid]
            y = y[valid]
            origin = y[-1]
            dy = y - origin
            x_mean = x.mean()
            x -= x_mean
            estimate = dy.mean() - x_mean * (x @ dy) / (x @ x)
        offset += round((phase[k] - offset - origin) - estimate)
    if offset:
        out[start:] -= offset
    return out


def repair_slips_dual(
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    slips: np.ndarray,
    *,
    f1: float = _F_L1,
    f2: float = _F_L2,
) -> tuple[np.ndarray, np.ndarray]:
    """Dual-frequency cycle slip repair via MW + GF jumps.

    At each flagged slip the joint integer pair ``(dN1, dN2)`` is
    solved from

        dN_WL = round(MW[k] - MW[k-1])
        dN1 = round((GF[k] - GF[k-1] - lambda2*dN_WL) / (lambda1 - lambda2))
        dN2 = dN1 - dN_WL

    A missing observation on either side of an event prevents repair at
    that event. The method assumes the wide-lane jump is distinguishable
    from code noise and the geometry-free change from ionospheric drift.
    Noise or drift exceeding half the respective rounding interval can
    produce an incorrect integer correction.

    Parameters
    ----------
    phi1_cycles, phi2_cycles:
        ``(n_epoch,)`` carrier phases on the two frequencies.
    p1_m, p2_m:
        ``(n_epoch,)`` code pseudoranges on the same two frequencies.
    slips:
        ``(n_epoch,)`` bool slip mask.
    f1, f2:
        Carrier frequencies in Hz. Defaults are GPS L1 and L2.

    Returns
    -------
    (phi1_repaired, phi2_repaired):
        Both shaped ``(n_epoch,)`` and unit-matched to the inputs.
    """
    _check_pair(f1, f2)
    first, second, p1, p2 = _series(phi1_cycles, phi2_cycles, p1_m, p2_m)
    slips = _mask(slips, len(first))
    events = np.flatnonzero(slips[1:]) + 1
    if not events.size:
        return first.copy(), second.copy()
    lam1 = _C / f1
    lam2 = _C / f2
    # Every prior correction appears on both sides of each new event,
    # so it cancels in the difference. Calculate the jumps together,
    # before touching either input, even for consecutive flagged epochs.
    previous = events - 1
    with np.errstate(invalid="ignore"):
        dl1, dl2, dp1, dp2 = (
            series[events] - series[previous] for series in (first, second, p1, p2)
        )
        wl = np.rint((dl1 - dl2) - (f1 - f2) / (f1 + f2) * (dp1 / lam1 + dp2 / lam2))
        gf = lam1 * dl1 - lam2 * dl2
    valid = np.isfinite(wl) & np.isfinite(gf)
    events = events[valid]
    wl = wl[valid]
    n1 = np.rint((gf[valid] - lam2 * wl) / (lam1 - lam2))

    return _apply_jumps(first, events, n1), _apply_jumps(second, events, n1 - wl)


__all__ = [
    "SlipDiagnostics",
    "code_multipath",
    "detect_slips",
    "detect_slips_code_phase",
    "detect_slips_geometry_free",
    "detect_slips_gf_polynomial",
    "detect_slips_mw",
    "detect_slips_mw_adaptive",
    "detect_slips_phase_only",
    "hatch_filter",
    "hatch_filter_divergence_free",
    "mp1",
    "mp2",
    "multipath_rms",
    "repair_slips",
    "repair_slips_dual",
]
