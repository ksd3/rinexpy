"""Ionospheric variability from dual-frequency carrier phase measurements."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import xarray as xr

from ._signals import epoch_steps, phase_arcs, select_signals, signal_values, validated_slip_masks

_C = 299_792_458.0
_IONO = 40.3e16  # first-order dispersive delay in metres per TECU, before dividing by f²


def _window_left(steps: np.ndarray, window_s: float) -> np.ndarray:
    """Index of the first sample strictly after each trailing time limit."""
    if not steps.size:
        return np.zeros(1, dtype=np.int64)
    span = steps.sum()
    if window_s > span * 2:
        return np.zeros(steps.size + 1, dtype=np.int64)
    # Avoid adding rounded fractions of a second 86,400 times. Most files
    # fit in an int64 even at the picosecond resolution of RINEX 4.02.
    if max(span, window_s) < 9e6 and steps.min() >= 1e-12:
        ticks = np.r_[np.int64(0), np.rint(steps * 1e12).astype(np.int64)].cumsum()
        width = max(1, round(window_s * 1e12))
        return np.searchsorted(ticks, ticks - width, side="right")
    times = np.r_[np.longdouble(0), steps.astype(np.longdouble)].cumsum()
    return np.searchsorted(times, times - window_s, side="right")


def _window_std(values: np.ndarray, counts: np.ndarray, minimum: int, ddof: int) -> np.ndarray:
    """Standard deviations of the last counts[i] consecutive finite values.

    Merge centered moments of adjacent blocks. A large rate outside the
    window cannot pollute a later result by cancellation of prefix sums.
    Storage is linear in the number of epochs, even for day-long windows.
    """
    out = np.full_like(values, np.nan)
    end = np.flatnonzero(counts >= minimum)
    if not end.size:
        return out
    lengths = counts[end]
    width = int(lengths.max())
    if width <= 32 and np.all(lengths == width):
        # Most 30-second files need ten samples. Avoid building a tree for
        # these, while keeping each temporary window matrix under 4 MiB.
        windows = np.lib.stride_tricks.sliding_window_view(values, width)
        for i in range(0, end.size, 16384):
            index = end[i : i + 16384]
            out[index] = windows[index - width + 1].std(axis=1, ddof=ddof)
        return out

    # For each bit of each length, append one block to the left of the
    # accumulated suffix. The mean and M2 tables describe all contiguous
    # blocks of the current size, indexed by the block's first epoch.
    mean = values
    m2 = np.zeros_like(values)
    suffix_mean = np.zeros(end.size)
    suffix_m2 = np.zeros(end.size)
    size = 1
    while size <= width:
        selected = np.flatnonzero(lengths & size)
        if selected.size:
            previous = lengths[selected] & (size - 1)
            start = end[selected] + 1 - previous - size
            delta = mean[start] - suffix_mean[selected]
            fraction = size / (previous + size)
            suffix_mean[selected] += delta * fraction
            suffix_m2[selected] += m2[start] + delta**2 * (previous * fraction)
        if size * 2 > width:
            break
        delta = mean[size:] - mean[:-size]
        m2 = m2[:-size] + m2[size:] + (size / 2) * delta**2
        mean = mean[:-size] + 0.5 * delta
        size *= 2
    out[end] = np.sqrt(suffix_m2 / (lengths - ddof))
    return out


def roti(
    obs: xr.Dataset,
    *,
    nav: xr.Dataset | None = None,
    bands: tuple[int, int] | None = None,
    window_s: float = 300.0,
    min_samples: int | None = None,
    max_gap_s: float | None = None,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
    reject_half_cycle: bool = True,
    ddof: int = 0,
) -> xr.Dataset:
    """Compute the rate of slant TEC and its trailing standard deviation.

    The rate of TEC index (ROTI) follows Pi et al. (1997),
    https://doi.org/10.1029/97GL02273. Only changes in carrier phase
    enter this estimate. The constant ambiguity cancels within a track,
    so no absolute TEC calibration or pseudorange is required.

    Parameters
    ----------
    obs : xarray.Dataset
        RINEX observations in cycles. Load with ``useindicators=True`` to
        honor loss of lock and half-cycle flags. Input times must increase.
    nav : xarray.Dataset, optional
        Navigation messages supplying missing GLONASS frequency channels.
    bands : tuple of int, optional
        Require specific RINEX bands, for example ``(1, 2)`` for GPS L1/L2.
        The default uses one fixed pair per satellite, weighting adjacent
        coverage by TEC sensitivity. Pairs with less than 80 percent of
        the best available adjacent coverage are excluded.
    window_s : float, default 300
        Include rates ending in (time - window_s, time], within one arc.
    min_samples : int, optional
        Minimum number of rates, at least two. Defaults to the number at
        the median cadence, rounded up. Ten rates at 30-second sampling
        use eleven phase epochs. Select explicitly for irregular data.
    max_gap_s : float, optional
        Restart tracking after longer gaps. Default 1.5 times the median
        time step. Missing phases and power events also break tracks.
    slip_masks : mapping, optional
        Additional arc starts keyed by satellite with one Boolean per
        observation time. Use masks for the same signal pair.
    reject_half_cycle : bool, default True
        Exclude RINEX 3/4 measurements with possible half-cycle ambiguity.
    ddof : {0, 1}, default 0
        Use population (0) or sample (1) standard deviation.

    Returns
    -------
    xarray.Dataset
        Signed ``rot`` and nonnegative ``roti`` in TECU/min, rate count
        ``n_samples`` and phase ``arc_start``, all on (time, sv). Rates
        belong to the later epoch. Missing and unusable pairs give NaNs.
        The coordinates record the chosen signals and frequencies.

    Notes
    -----
    Unflagged slips, multipath, receiver noise and low elevations can
    raise ROTI. No amplitude clipping or elevation screening is applied.
    Compare records with the same cadence, bands and quality controls.
    """
    if (
        isinstance(window_s, bool)
        or not isinstance(window_s, Real)
        or not (0 < window_s < math.inf)
    ):
        raise ValueError("window_s must be positive and finite")
    if isinstance(ddof, bool) or not isinstance(ddof, Integral) or ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    steps = epoch_steps(obs)
    if min_samples is None:
        ratio = window_s / float(np.median(steps)) if steps.size else 0.0
        # A sampled floating-point axis can put the median a few ulps
        # below nominal cadence. An exact 5-minute window then seems
        # to need one extra rate. Round only those near-integer ratios.
        if not math.isfinite(ratio) or ratio >= 2**63:
            raise ValueError("window_s requires too many samples at this cadence")
        if math.isclose(ratio, round(ratio), rel_tol=1e-10):
            ratio = round(ratio)
        min_samples = max(2, math.ceil(ratio))
    elif isinstance(min_samples, bool) or not isinstance(min_samples, Integral) or min_samples < 2:
        raise ValueError("min_samples must be an integer of at least 2")
    masks = validated_slip_masks(obs, slip_masks)
    pairs = select_signals(
        obs, nav=nav, bands=bands, prefer_tec=True, reject_half_cycle=reject_half_cycle
    )
    first, second = (signal_values(obs, pairs, role) for role in ("l1", "l2"))
    arcs = phase_arcs(
        obs,
        pairs,
        max_gap_s=max_gap_s,
        reject_half_cycle=reject_half_cycle,
        phases=(first, second),
    )
    n = first.shape[0]
    left = _window_left(steps, float(window_s)) if n else np.empty(0, dtype=np.int64)
    end = np.arange(1, n + 1)
    # Reuse the two input buffers for rates and standard deviations.
    counts = np.zeros(first.shape, dtype=np.int64, order="F")
    for j, pair in enumerate(pairs):
        if pair.f1_hz is None or pair.f2_hz is None:
            first[:, j] = second[:, j] = np.nan
            arcs.start[:, j] = False
            continue
        if pair.sv in masks:
            arcs.start[:, j] |= masks[pair.sv] & arcs.valid[:, j]
        # Difference cycles before converting to metres to keep precision
        # when the undifferenced carrier ranges are tens of megametres.
        f1, f2 = pair.f1_hz, pair.f2_hz
        coefficient = _IONO * (1.0 / f2**2 - 1.0 / f1**2)
        change = np.diff(first[:, j]) * (_C / f1) - np.diff(second[:, j]) * (_C / f2)
        rate = first[:, j]
        rate[1:] = change * (60.0 / coefficient) / steps
        rate[~arcs.valid[:, j] | arcs.start[:, j]] = np.nan
        after_break = np.maximum.accumulate(np.where(np.isfinite(rate), 0, end))
        counts[:, j] = end - np.maximum(left, after_break)
        second[:, j] = _window_std(rate, counts[:, j], min_samples, ddof)

    result = xr.Dataset(
        coords={"time": obs.time.variable, "sv": np.array([p.sv for p in pairs], dtype=str)}
    )
    for key in ("time_residual_ps", "epoch_flag", "receiver_clock_offset"):
        if key in obs and obs[key].dims == ("time",):
            result.coords[key] = obs[key].variable
    for key in ("l1", "l2"):
        result.coords[key] = ("sv", np.array([getattr(p, key) or "" for p in pairs], dtype=str))
    for key in ("f1_hz", "f2_hz"):
        freq = np.array([getattr(p, key) for p in pairs], dtype=float)
        result.coords[key] = ("sv", freq, {"units": "Hz"})
    dims = ("time", "sv")
    result["rot"] = (dims, first, {"units": "TECU/min", "long_name": "Rate of slant TEC"})
    result["roti"] = (dims, second, {"units": "TECU/min", "long_name": "Rate of TEC index"})
    result["n_samples"] = (dims, counts)
    result["arc_start"] = (dims, arcs.start)
    result.attrs.update(window_s=float(window_s), min_samples=int(min_samples), ddof=int(ddof))
    for key in ("marker_name", "time_system", "interval", "filename"):
        if key in obs.attrs:
            result.attrs[key] = obs.attrs[key]
    return result
