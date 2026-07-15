"""Arc-local predictors for observation quality control."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real

import numpy as np
import xarray as xr

from ._signals import epoch_steps


@dataclass(frozen=True, slots=True)
class SlipDiagnostics:
    """One detector result. Diagnostics are NaN at untested epochs.

    ``residual`` is observed minus predicted. The absolute value must
    exceed ``threshold`` for a candidate slip. If available, ``sigma``
    gives the estimated scatter before testing the current sample.
    ``units`` applies to all three quantities.
    """

    slips: np.ndarray
    residual: np.ndarray
    threshold: np.ndarray
    units: str
    sigma: np.ndarray | None = None

    @property
    def tested(self) -> np.ndarray:
        """Epochs with a valid prediction and observation."""
        return np.isfinite(self.residual)


def sample_steps(
    time: float | np.ndarray | xr.DataArray, n: int, max_gap_s: float | None
) -> np.ndarray:
    """Accept regular sampling periods or the precise observation time axis."""
    if max_gap_s is not None and (
        isinstance(max_gap_s, bool)
        or not isinstance(max_gap_s, Real)
        or not np.isfinite(max_gap_s)
        or max_gap_s <= 0
    ):
        raise ValueError("max_gap_s must be positive and finite")
    if isinstance(time, Real):
        if isinstance(time, bool) or not np.isfinite(time) or time <= 0:
            raise ValueError("sampling interval must be positive and finite")
        return np.full(max(0, n - 1), float(time))
    values = np.asarray(time)
    if values.shape != (n,):
        raise ValueError("time must be a sampling interval or match the measurement shape")
    axis = xr.Dataset(coords={"time": values})
    if isinstance(time, xr.DataArray) and "time_residual_ps" in time.coords:
        axis.coords["time_residual_ps"] = ("time", time.coords["time_residual_ps"].values)
    return epoch_steps(axis)


def _starts(
    valid: np.ndarray,
    steps: np.ndarray,
    resets: np.ndarray | None,
    max_gap_s: float | None,
) -> np.ndarray:
    """Start a new prediction history after every interruption."""
    starts = valid.copy()
    starts[1:] &= ~valid[:-1]
    if resets is not None:
        starts |= resets
    if max_gap_s is not None:
        starts[1:] |= steps > max_gap_s
    return starts


def _full_history(
    valid: np.ndarray,
    steps: np.ndarray,
    resets: np.ndarray | None,
    max_gap_s: float | None,
    window: int,
) -> np.ndarray:
    """Current sample and the previous window belong to the same tracking arc."""
    starts = _starts(valid, steps, resets, max_gap_s)
    i = np.arange(len(valid))
    last_start = np.maximum.accumulate(np.where(starts, i, 0))
    return valid & (i - last_start >= window)


def _flag_windows(result: SlipDiagnostics, window: int) -> None:
    """The flagged sample starts a new history. Drop windows crossing the jump."""
    next_test = 0
    for k in np.flatnonzero(np.abs(result.residual) > result.threshold).tolist():
        if k >= next_test:
            result.slips[k] = True
            next_test = k + window
            result.residual[k + 1 : next_test] = np.nan
            result.threshold[k + 1 : next_test] = np.nan
            if result.sigma is not None:
                result.sigma[k + 1 : next_test] = np.nan


def _window_sums(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Sums over left[j:] and right[:j] at every possible window offset j."""
    sums = np.cumsum(left[:, ::-1], axis=1)[:, ::-1]
    sums[:, 1:] += np.cumsum(right[:, :-1], axis=1)
    return sums


def code_phase_window(
    cycles: np.ndarray,
    *,
    steps: np.ndarray,
    window: int,
    resets: np.ndarray | None,
    max_gap_s: float | None,
    sigma_multiplier: float,
    minimum_threshold_cycles: float,
) -> SlipDiagnostics:
    """Compare each phase minus code sample to the previous window in linear time."""
    n = len(cycles)
    residual = np.full(n, np.nan)
    threshold = np.full(n, np.nan)
    sigma = np.full(n, np.nan)
    result = SlipDiagnostics(np.zeros(n, dtype=bool), residual, threshold, "cycles", sigma)
    if n <= window:
        return result

    finite = np.isfinite(cycles)
    tested = _full_history(finite, steps, resets, max_gap_s, window)
    if not tested.any():
        return result

    # Each window consists of a suffix of one block and a prefix of the
    # next. Every such window includes the last sample of the left block.
    # Subtract that common sample before taking moments to remove large
    # constant ambiguities. Independent suffix/prefix sums avoid subtracting
    # cumulative totals spanning a reset, a different arc or a data hole.
    values = np.pad(np.where(finite, cycles, 0.0), (0, -n % window)).reshape(-1, window)
    anchor = values[:-1, -1:]
    left = values[:-1] - anchor
    right = values[1:] - anchor
    mean = _window_sums(left, right) / window
    variance = _window_sums(left * left, right * right) / window - mean * mean
    residual[window:] = (right - mean).ravel()[: n - window]
    sigma[window:] = np.sqrt(np.maximum(variance, 0)).ravel()[: n - window]
    residual[~tested] = np.nan
    sigma[~tested] = np.nan
    threshold[:] = np.maximum(minimum_threshold_cycles, sigma_multiplier * sigma)
    _flag_windows(result, window)
    return result


@lru_cache(maxsize=16)
def _regular_weights(window: int) -> np.ndarray:
    """Quadratic least-squares prediction at zero for uniformly spaced samples."""
    x = np.arange(-window, 0, dtype=float) / window
    return np.linalg.pinv(np.column_stack((np.ones(window), x, x * x)))[0]


def _irregular_predictions(
    series: np.ndarray,
    steps: np.ndarray,
    window: int,
    candidates: np.ndarray,
    residual: np.ndarray,
) -> None:
    """Fit only windows with unequal steps, bounding the batched SVD memory."""
    frames = np.lib.stride_tricks.sliding_window_view(series, window + 1)
    spans = np.lib.stride_tricks.sliding_window_view(steps, window)
    batch = max(1, 65536 // window)
    for start in range(0, len(candidates), batch):
        rows = candidates[start : start + batch]
        # Distances before the current sample, scaled to [0, 1].
        x = np.cumsum(spans[rows, ::-1], axis=1)[:, ::-1]
        x /= x[:, :1]
        design = np.stack((np.ones_like(x), x, x * x), axis=2)
        u, s, vh = np.linalg.svd(design, full_matrices=False)
        good = s[:, -1] > s[:, 0] * window * np.finfo(float).eps
        # Evaluate the fitted intercept at x=0. Rank-deficient windows
        # have no trustworthy prediction.
        keep = rows[good]
        weights = np.einsum("bi,bji->bj", vh[good, :, 0] / s[good], u[good])
        predicted = np.einsum("ij,ij->i", frames[keep, :-1], weights)
        residual[keep + window] = series[keep + window] - predicted


def gf_predictor(
    gf: np.ndarray,
    *,
    steps: np.ndarray,
    window: int,
    resets: np.ndarray | None,
    max_gap_s: float | None,
    threshold_m: float | None,
    maximum_m: float,
    time_constant_s: float,
    evaluate: np.ndarray | None = None,
) -> SlipDiagnostics:
    """Test against the previous full quadratic window of each continuous arc."""
    n = len(gf)
    residual = np.full(n, np.nan)
    threshold = np.full(n, np.nan)
    slips = np.zeros(n, dtype=bool)
    result = SlipDiagnostics(slips, residual, threshold, "m")
    if n <= window:
        return result

    finite = np.isfinite(gf)
    tested = _full_history(finite, steps, resets, max_gap_s, window)
    if evaluate is not None:
        # The phase history may include samples tested by a code-based
        # detector. Excluded comparisons must never trigger a restart.
        tested &= evaluate
    if not tested.any():
        return result

    # Reuse the same coefficients at every cadence. A window spanning
    # multiple cadences requires its own fit at the actual sample times.
    changed = np.r_[0, np.cumsum(steps[1:] != steps[:-1])]
    regular = changed[window - 1 :] == changed[: n - window]
    if np.any(regular & tested[window:]):
        frames = np.lib.stride_tricks.sliding_window_view(np.where(finite, gf, 0.0), window + 1)
        predicted = np.einsum("ij,j->i", frames[:, :-1], _regular_weights(window))
        residual[window:] = np.where(regular & tested[window:], gf[window:] - predicted, np.nan)
    irregular = np.flatnonzero(~regular & tested[window:])
    if irregular.size:
        _irregular_predictions(gf, steps, window, irregular, residual)
    if threshold_m is None:
        threshold[1:] = maximum_m * (1 - 0.5 * np.exp(-steps / time_constant_s))
    else:
        threshold.fill(threshold_m)
    threshold[~np.isfinite(residual)] = np.nan

    _flag_windows(result, window)
    return result


def mw_running(
    cycles: np.ndarray,
    *,
    steps: np.ndarray,
    resets: np.ndarray | None,
    max_gap_s: float | None,
    sigma_multiplier: float,
    initial_sigma_cycles: float,
    minimum_threshold_cycles: float,
    min_history: int,
) -> SlipDiagnostics:
    """Track the wide-lane ambiguity mean and innovation scatter within each arc."""
    n = len(cycles)
    starts = _starts(np.isfinite(cycles), steps, resets, max_gap_s)
    slips = np.zeros(n, dtype=bool)
    residual = np.full(n, np.nan)
    threshold = np.full(n, np.nan)
    sigma = np.full(n, np.nan)
    count = 0
    mean = variance = 0.0
    initial_variance = float(initial_sigma_cycles) ** 2

    # Avoid NumPy scalar arithmetic in the serial recursion and bound
    # the Python float conversion to a small piece of a long session.
    block = 2048
    for start in range(0, n, block):
        values = cycles[start : start + block].tolist()
        restart = starts[start : start + block].tolist()
        for i, value in enumerate(values):
            if not math.isfinite(value):
                count = 0
                continue
            if count == 0 or restart[i]:
                count, mean, variance = 1, value, initial_variance
                continue
            delta = value - mean
            if count >= min_history:
                k = start + i
                scatter = math.sqrt(variance)
                limit = max(minimum_threshold_cycles, sigma_multiplier * scatter)
                sigma[k] = scatter
                residual[k] = delta
                threshold[k] = limit
                if abs(delta) > limit:
                    slips[k] = True
                    count, mean, variance = 1, value, initial_variance
                    continue
            # Use the previous mean in both updates, per Navipedia eq. 2.
            count += 1
            mean += delta / count
            variance += (delta * delta - variance) / count
    return SlipDiagnostics(slips, residual, threshold, "cycles", sigma)
