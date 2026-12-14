"""Batched Lagrange interpolation of SP3 satellite coordinates."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import xarray as xr

from . import _native
from .gpstime import _datetime_ns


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
        Explicit offsets normalize to UTC calendar readings without
        applying leap seconds. Times must fit exactly in datetime64[ns].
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
    queries = _datetime_ns(times, utc=True, allow_iso=True).view("datetime64[ns]")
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
    source = _datetime_ns(sp3["time"].values, utc=True, allow_iso=True).view("datetime64[ns]")
    if (
        source.ndim != 1
        or not source.size
        or np.isnat(source).any()
        or (source[1:] <= source[:-1]).any()
    ):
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
    if exact.all():
        return values[idx]
    pending = ~exact & ~np.isnat(queries)
    if not extrapolate:
        pending &= (queries >= source[0]) & (queries <= source[-1])
    if max_gap is not None:
        lo = (idx - span // 2).clip(0, source.size - span)
        # Source is sorted, so unsigned differences cover even a span
        # exceeding the signed timedelta64[ns] range.
        large_gap = np.diff(source.view(np.uint64)).astype(float) / 1e9 > max_gap
        counts = np.r_[0, np.cumsum(large_gap)]
        pending &= counts[lo + span - 1] == counts[lo]

    if not pending.any() or not values.shape[1]:
        out = np.full((queries.size, *values.shape[1:]), np.nan)
    else:
        ticks = source.view("i8")
        origin = ticks[0]
        # The original native kernel converts ticks to doubles before
        # differencing. Use it only when all relative ticks are exact.
        target = np.where(pending, queries.view("i8"), origin)
        width = max(int(ticks[-1]), int(target.max())) - min(int(origin), int(target.min()))
        if _native.have_interpolate_sp3() and width <= 2**53:
            out = _native.interpolate_sp3_lagrange(
                ticks - origin,
                np.require(values, dtype=np.float64, requirements=("C", "A")),
                target - origin,
                span,
            )
            out[~(pending | exact)] = np.nan
        else:
            out = np.full((queries.size, *values.shape[1:]), np.nan)
            starts = (idx[pending] - span // 2).clip(0, source.size - span)
            _interpolate_blocks(
                ticks,
                values,
                starts,
                target[pending],
                span,
                out,
                np.flatnonzero(pending),
                wide=width >= 2**63,
            )
    out[exact] = values[idx[exact]]
    return out


def _wide_delta(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Signed nanoseconds across more than 292 years, without wraparound."""
    return np.where(
        left >= right,
        (left - right).view(np.uint64).astype(float),
        -(right - left).view(np.uint64).astype(float),
    )


def _interpolate_blocks(
    ticks: np.ndarray,
    positions: np.ndarray,
    starts: np.ndarray,
    target: np.ndarray,
    span: int,
    out: np.ndarray,
    rows: np.ndarray,
    *,
    wide: bool,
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
            if wide:
                delta = _wide_delta(nodes, nodes[:, j, None])
                numerator = _wide_delta(target[block], nodes[:, j])
            else:
                delta = nodes - nodes[:, j, None]
                numerator = target[block] - nodes[:, j]
            delta[:, j] = numerator  # diagonal factor equals one (no exact matches)
            weights *= numerator[:, None] / delta
        out[rows[block]] = np.einsum("ij,ijkl->ikl", weights, positions[indices])


__all__ = ["interpolate_sp3"]
