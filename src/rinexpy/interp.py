"""Batched Lagrange interpolation of SP3 satellite coordinates."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import xarray as xr

from . import _native


def interpolate_sp3(
    sp3: xr.Dataset,
    times: datetime | np.datetime64 | np.ndarray | xr.DataArray,
    *,
    order: int = 10,
    extrapolate: bool = True,
    max_gap: float | None = None,
) -> xr.Dataset:
    """Interpolate SP3 satellite positions to arbitrary epochs.

    Parameters
    ----------
    sp3:
        Orbit dataset with strictly increasing epochs and a ``position``
        variable on ``(time, sv, ECEF)``.
    times:
        One instant or a vector of queries in the product's time system.
    order:
        Lagrange polynomial order. A window of at most ``order + 1`` samples
        is centred on the first source epoch at or after each query.
    extrapolate:
        Keep the historical extrapolation behaviour outside coverage.
        Set to False for processing that requires measured orbit coverage.
        High-order extrapolation can be unstable.
    max_gap:
        Optional maximum spacing, in seconds, between adjacent source
        epochs anywhere in the interpolation window. Exact observations
        are returned even next to a gap.

    Returns
    -------
    xarray.Dataset
        Positions with the input units, satellite labels and component
        order. Scalar queries omit the time dimension. NaT and unavailable
        positions yield NaN.

    Raises
    ------
    ValueError
        For invalid dimensions, epochs, order or maximum gap.
    """
    source, position, span = _orbit_table(sp3, order, max_gap)
    queries = np.asarray(times, dtype="datetime64[ns]")
    if queries.ndim > 1:
        raise ValueError("times must be a scalar or one-dimensional")
    scalar = queries.ndim == 0
    queries = queries.reshape(-1)
    out = _interpolate_positions(
        source, position.values, queries, span, extrapolate=extrapolate, max_gap=max_gap
    )
    coords = {"sv": sp3["sv"], "ECEF": sp3["ECEF"]}
    if scalar:
        return xr.Dataset(
            {"position": (("sv", "ECEF"), out[0], position.attrs)},
            coords=coords,
            attrs={"time": str(queries[0])},
        )
    return xr.Dataset(
        {"position": (("time", "sv", "ECEF"), out, position.attrs)},
        coords={**coords, "time": queries},
    )


def _orbit_table(
    sp3: xr.Dataset, order: int, max_gap: float | None
) -> tuple[np.ndarray, xr.DataArray, int]:
    """Validate once before sampling all or selected satellite columns."""
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap < 0):
        raise ValueError("max_gap must be finite and nonnegative")
    source = sp3["time"].values.astype("datetime64[ns]", copy=False)
    if not source.size or np.isnat(source).any() or (source[1:] <= source[:-1]).any():
        raise ValueError("SP3 epochs must be nonempty and strictly increasing")
    position = sp3["position"]
    if position.dims != ("time", "sv", "ECEF"):
        position = position.transpose("time", "sv", "ECEF")
    if position.shape[2] != 3:
        raise ValueError("SP3 positions require three ECEF components")
    return source, position, min(int(order) + 1, source.size)


def _interpolate_positions(
    source: np.ndarray,
    values: np.ndarray,
    queries: np.ndarray,
    span: int,
    *,
    extrapolate: bool,
    max_gap: float | None,
) -> np.ndarray:
    """Sample a validated orbit table at a vector of datetime64[ns] epochs."""
    # Exact observations must survive missing neighbours. The interpolation
    # sum otherwise includes 0 * NaN and loses a perfectly valid coordinate.
    idx = np.searchsorted(source, queries)
    exact = (idx < source.size) & (source[idx.clip(max=source.size - 1)] == queries)
    pending = ~exact & ~np.isnat(queries)
    if not extrapolate:
        pending &= (queries >= source[0]) & (queries <= source[-1])
    if max_gap is not None:
        lo = (idx - span // 2).clip(0, source.size - span)
        large_gap = np.diff(source) / np.timedelta64(1, "s") > max_gap
        counts = np.r_[0, np.cumsum(large_gap)]
        pending &= counts[lo + span - 1] == counts[lo]

    # Remove the large common offset *before* converting nanoseconds
    # to double. At modern dates absolute ns lose ~8 bits in float64.
    origin = source.view("i8")[0]
    ticks = source.view("i8") - origin
    if exact.all():
        out = values[idx]
    elif _native.have_interpolate_sp3() and pending.any() and values.shape[1]:
        # Use the kernel's own output as the result. Set unused targets
        # to an in-range epoch before calling it (including NaT queries).
        target = np.where(pending, queries.view("i8"), origin) - origin
        out = _native.interpolate_sp3_lagrange(
            ticks, np.ascontiguousarray(values, dtype=np.float64), target, span
        )
        out[~(pending | exact)] = np.nan
        out[exact] = values[idx[exact]]
    else:
        out = np.full((queries.size, *values.shape[1:]), np.nan)
        out[exact] = values[idx[exact]]
        if pending.any() and values.shape[1]:
            starts = (idx[pending] - span // 2).clip(0, source.size - span)
            target = queries.view("i8")[pending] - origin
            _interpolate_blocks(ticks, values, starts, target, span, out, np.flatnonzero(pending))
    return out


def _interpolate_blocks(
    ticks: np.ndarray,
    positions: np.ndarray,
    starts: np.ndarray,
    target: np.ndarray,
    span: int,
    out: np.ndarray,
    rows: np.ndarray,
) -> None:
    """Vectorize over queries, bounding the gathered position array to ~4 MiB."""
    size = max(1, (4 * 1024**2) // (span * positions.shape[1] * 3 * 8))
    offsets = np.arange(span)
    for start in range(0, target.size, size):
        block = slice(start, start + size)
        indices = starts[block, None] + offsets
        nodes = ticks[indices]
        weights = np.ones(nodes.shape)
        # At each step j, factor the entire column of the Lagrange
        # product for all basis functions and all queries at once.
        for j in range(span):
            delta = nodes - nodes[:, j, None]
            numerator = target[block] - nodes[:, j]
            delta[:, j] = numerator  # diagonal factor equals one (no exact matches)
            weights *= numerator[:, None] / delta
        out[rows[block]] = np.einsum("ij,ijkl->ikl", weights, positions[indices])


__all__ = ["interpolate_sp3"]
