"""Align station pressure with GPS observation times for PPP."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import xarray as xr

from .gpstime import _require_gps_time, utc_to_gpst


def _check_station(receiver: Mapping[Any, Any], meteorology: Mapping[Any, Any]) -> None:
    # A monument identifier is stronger than the site name, which may
    # include a monument suffix and country code in modern RINEX files.
    for key in ("marker_number", "marker_name"):
        a = str(receiver.get(key) or "").strip().upper()
        b = str(meteorology.get(key) or "").strip().upper()
        if a and b:
            if key == "marker_name":
                a, b = a[:4], b[:4]
            if a != b:
                raise ValueError(f"pressure_hpa {key} {b!r} disagrees with receiver {a!r}")
            return


def _gps_times(pressure: xr.DataArray, attrs: Mapping[Any, Any]) -> np.ndarray:
    """Get unique chronological nanosecond labels in GPS time."""
    if pressure.dims != ("time",) or "time" not in pressure.coords:
        raise ValueError("pressure_hpa requires a one-dimensional time series")
    times = pressure.time.values
    if times.dtype.kind != "M" or np.isnat(times).any():
        raise ValueError("pressure_hpa requires valid datetime64 coordinates")
    labels = times.astype("datetime64[ns]", copy=False)
    if not np.array_equal(labels.astype(times.dtype, copy=False), times):
        raise ValueError("pressure_hpa time outside datetime64[ns] range")
    scales = set()
    for metadata in (attrs, pressure.attrs, pressure.time.attrs):
        scale = str(metadata.get("time_system") or "").strip().upper()
        if scale and scale != "UTC":
            _require_gps_time(scale, "pressure_hpa")
            scale = "GPS"
        if scale:
            scales.add(scale)
    if len(scales) > 1:
        raise ValueError("conflicting pressure_hpa time systems")
    if "UTC" in scales:
        labels = np.asarray(utc_to_gpst(labels))
    if np.any(labels[1:] <= labels[:-1]):
        raise ValueError("pressure_hpa epochs must be strictly increasing")
    ticks = labels.view("i8")
    if ticks.size and int(ticks[-1]) - int(ticks[0]) > np.iinfo(np.int64).max:
        raise ValueError("pressure_hpa time span exceeds datetime64[ns] subtraction range")
    return ticks


def station_pressure(
    source: float | xr.Dataset | xr.DataArray,
    receiver: Mapping[Any, Any],
    epochs: np.ndarray,
    max_gap_s: float | None,
) -> np.ndarray:
    """Validate pressure in hPa, interpolate across short gaps and hold endpoints briefly."""
    if max_gap_s is not None and (not math.isfinite(max_gap_s) or max_gap_s < 0):
        raise ValueError("max_pressure_gap must be finite and non-negative")
    if isinstance(source, xr.Dataset):
        if "PR" not in source.data_vars:
            raise ValueError("pressure_hpa MET dataset requires barometric pressure PR")
        pressure = source["PR"]
    elif isinstance(source, xr.DataArray):
        pressure = source
    else:
        if max_gap_s is not None:
            raise ValueError("max_pressure_gap requires a pressure time series")
        if (
            isinstance(source, bool)
            or not isinstance(source, (float, int, np.floating, np.integer))
            or not 0 < source <= 2000
        ):
            raise ValueError("pressure_hpa must be station pressure in hPa or a MET series")
        return np.full(epochs.shape, float(source))

    _check_station(receiver, source.attrs)
    units = str(pressure.attrs.get("units", "hPa")).strip().lower()
    if units not in ("hpa", "mb", "mbar", "millibar", "millibars"):
        raise ValueError(f"pressure_hpa requires hPa or mbar, got {units!r}")
    if pressure.dtype.kind not in "iuf":
        raise ValueError("pressure_hpa requires real numeric station pressure")
    ticks = _gps_times(pressure, source.attrs)
    values = np.asarray(pressure.values, dtype=float)
    # Zero is a real missing-sensor flag in some IGS pressure records.
    # Compute the cadence before rejecting invalid readings so a gap
    # cannot increase its own interpolation limit.
    good = (values > 0) & (values <= 2000)
    if not good.any():
        raise ValueError("pressure_hpa has no valid station pressure samples")
    cadence = float(np.median(np.diff(ticks))) if ticks.size > 1 else 0.0
    limit = 3 * cadence if max_gap_s is None else max_gap_s * 1e9
    hold = min(cadence, limit)
    ticks = ticks[good]
    values = values[good]
    targets = epochs.view("i8")
    if targets.size and (
        int(ticks[0]) - int(targets[0]) > hold or int(targets[-1]) - int(ticks[-1]) > hold
    ):
        raise ValueError("pressure_hpa does not cover the observation window")
    indices = np.searchsorted(ticks, targets)
    left = np.maximum(indices - 1, 0)
    right = np.minimum(indices, len(ticks) - 1)
    interpolate = (left != right) & (targets != ticks[right])
    span = ticks[right] - ticks[left]
    if np.any(interpolate & (span > limit)):
        raise ValueError("pressure_hpa interpolation span exceeds max_pressure_gap")

    # Use local integer differences to preserve fine time offsets.
    result = values[right]
    lo, hi = left[interpolate], right[interpolate]
    fraction = (targets[interpolate] - ticks[lo]) / span[interpolate]
    result[interpolate] = values[lo] + fraction * (values[hi] - values[lo])
    return result
