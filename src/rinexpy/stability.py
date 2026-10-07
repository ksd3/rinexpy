"""Time and frequency stability from uniformly spaced clock offsets.

Riley & Howe (2008), NIST SP 1065, sections 5.2.2 to 5.2.6.
https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1065.pdf
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike


def _seconds_ns(seconds: float, label: str) -> int:
    """Require a positive duration representable at clock file precision."""
    ns = float(seconds) * 1e9
    if not 1 <= ns < 2**63 or abs(ns - round(ns)) > max(1e-5, 2 * np.spacing(ns)):
        raise ValueError(f"{label} must be positive and finite with nanosecond precision")
    return round(ns)


def _timeline(
    series: xr.DataArray | ArrayLike, sample_interval_s: float | None
) -> tuple[np.ndarray, int, np.ndarray]:
    """Build arc identifiers without expanding gaps into a uniform grid."""
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1 or x.size < 3:
        raise ValueError("provide a single clock series of at least three offsets in seconds")
    interval = (
        _seconds_ns(sample_interval_s, "sample_interval_s")
        if sample_interval_s is not None
        else None
    )
    starts = ~np.isfinite(x)
    if isinstance(series, xr.DataArray):
        if series.attrs.get("units", "s") not in ("s", "sec", "seconds"):
            raise ValueError("clock offsets must be in seconds")
        if "time" in series.coords:
            time = series.time.values
            if time.shape != x.shape or time.dtype.kind != "M" or np.isnat(time).any():
                raise ValueError("time must contain one valid datetime per offset")
            stamps = time.astype("datetime64[ns]")
            if np.any(stamps.astype(time.dtype) != time):
                raise ValueError("time must be representable as datetime64[ns]")
            steps = np.diff(stamps.view(np.int64))
            if (steps <= 0).any():
                raise ValueError("time must be strictly increasing")
            if interval is None:
                values, counts = np.unique(steps, return_counts=True)
                if np.count_nonzero(counts == counts.max()) != 1:
                    raise ValueError("ambiguous cadence, specify sample_interval_s")
                interval = int(values[counts.argmax()])
            starts[1:] |= steps != interval
        if "clock_break" in series.coords:
            if series.clock_break.shape != x.shape:
                raise ValueError("clock_break must have one flag per offset")
            starts |= series.clock_break.values.astype(bool)
        if "time_residual_ps" in series.coords and np.any(series.time_residual_ps.values != 0):
            raise ValueError("clock stability requires nanosecond-aligned sampling")
    if interval is None:
        raise ValueError("sample_interval_s is required without a time coordinate")
    return x, interval, np.cumsum(starts)


def _factors(taus: float | Iterable[float] | None, interval: int, size: int) -> np.ndarray:
    if taus is None:
        return 2 ** np.arange(((size - 1) // 2).bit_length(), dtype=np.int64)
    if isinstance(taus, (int, float, np.integer, np.floating)):
        taus = [float(taus)]
    factors = []
    for tau in taus:
        m, remainder = divmod(_seconds_ns(tau, "tau"), interval)
        if remainder:
            raise ValueError("taus must be integer multiples of the sample interval")
        factors.append(m)
    if not factors:
        raise ValueError("supply at least one averaging time")
    return np.unique(np.asarray(factors, dtype=np.int64))


def _sum_squares(values: np.ndarray) -> float:
    # Avoid BLAS thread pool startup on each averaging time.
    return float(np.einsum("i,i->", values, values))


def clock_stability(
    offsets_s: xr.DataArray | ArrayLike,
    taus: float | Iterable[float] | None = None,
    *,
    sample_interval_s: float | None = None,
) -> xr.Dataset:
    """Compute overlapping Allan, modified Allan, time and Hadamard deviation.

    Parameters
    ----------
    offsets_s:
        One-dimensional clock phase offsets in seconds, for example the
        result of :func:`rinexpy.receiver_clock_difference` or the bias of a
        single satellite. A datetime ``time`` coordinate, if present, must
        be strictly increasing. A true ``clock_break`` starts a new arc.
    taus:
        Averaging times in seconds, each a positive whole multiple of the
        sample spacing. Defaults to powers of two times the spacing up to
        the largest possible overlapping Allan window.
    sample_interval_s:
        Nominal sample spacing in seconds. Required for unlabelled input.
        Otherwise defaults to the most frequent spacing, with ties rejected.
        Set explicitly for sparse clocks or intentionally irregular sampling.

    Returns
    -------
    xarray.Dataset
        Sorted unique averaging times ``tau``. The fractional-frequency
        deviations ``oadev``, ``mdev`` and ``ohdev`` are dimensionless.
        Time deviation ``tdev`` is in seconds. Counts ``n_oadev``,
        ``n_mdev`` and ``n_ohdev`` report complete overlapping windows.
        Time deviation uses the modified Allan count. A missing estimate
        has count zero and value NaN.

    Notes
    -----
    Uses phase differences as in NIST SP 1065. A window must have finite
    samples at every nominal epoch, including those between lagged points.
    Gaps and flagged discontinuities split the series. Every valid window
    carries equal weight. No interpolation, drift removal, dead-time bias
    correction or confidence interval is applied. Overlapping windows are
    correlated. A high count alone does not establish clock accuracy.
    """
    x, interval, arcs = _timeline(offsets_s, sample_interval_s)
    factors = _factors(taus, interval, x.size)
    seconds = np.asarray([int(m) * interval / 1e9 for m in factors])
    estimates = np.full((3, len(factors)), np.nan)
    counts = np.zeros((3, len(factors)), dtype=np.int64)
    finite = np.isfinite(x)
    regular = finite.all() and arcs[0] == arcs[-1]
    if not regular:
        x = np.where(finite, x, 0.0)

    def continuous(span: int) -> np.ndarray:
        return finite[:-span] & (arcs[:-span] == arcs[span:])

    for i, factor in enumerate(factors):
        m = int(factor)
        if 2 * m >= len(x):
            break
        delta = x[m:] - x[:-m]
        second = delta[m:] - delta[:-m]
        if regular:
            counts[0, i] = second.size
        else:
            valid = continuous(2 * m)
            counts[0, i] = valid.sum()
            # Invalid jumps must not pollute later running sums.
            second[~valid] = 0.0
        if counts[0, i] == 0:
            continue
        tau = seconds[i]
        estimates[0, i] = np.sqrt(_sum_squares(second) / (2 * counts[0, i])) / tau

        if 3 * m < len(x):
            third = second[m:] - second[:-m]
            if not regular:
                third = third[continuous(3 * m)]
            counts[2, i] = third.size
            if third.size:
                estimates[2, i] = np.sqrt(_sum_squares(third) / (6 * third.size)) / tau

        if m == 1:
            estimates[1, i] = estimates[0, i]
            counts[1, i] = counts[0, i]
        elif 3 * m <= len(x):
            # Average m adjacent second differences in linear time.
            prefix = np.empty(second.size + 1)
            prefix[0] = 0.0
            np.cumsum(second, out=prefix[1:])
            sums = prefix[m:] - prefix[:-m]
            if not regular:
                sums = sums[continuous(3 * m - 1)]
            counts[1, i] = sums.size
            if sums.size:
                estimates[1, i] = np.sqrt(_sum_squares(sums) / (2 * sums.size)) / (m * tau)

    fields = {}
    for name, values, n in zip(("oadev", "mdev", "ohdev"), estimates, counts, strict=True):
        fields[name] = ("tau", values, {"units": "1"})
        fields[f"n_{name}"] = ("tau", n, {"long_name": f"Number of {name} windows"})
    fields["tdev"] = ("tau", seconds * estimates[1] / np.sqrt(3), {"units": "s"})
    return xr.Dataset(
        fields,
        coords={"tau": ("tau", seconds, {"units": "s"}), "averaging_factor": ("tau", factors)},
        attrs={"sample_interval_s": interval / 1e9, "n_samples": x.size},
    )


__all__ = ["clock_stability"]
