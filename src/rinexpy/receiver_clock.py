"""Apply the receiver clock corrections in RINEX 4.02 section 4.3, Table 5."""

from __future__ import annotations

import re

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from ._signals import _frequencies, _labels, _values, epoch_steps
from .glonass import _slot_assignments

_C = 299_792_458.0
_FIELDS = re.compile(r"[CPLD][1-9][A-Z]?")
_OFFSET = "receiver_clock_offset"
_DRIFT = "receiver_clock_drift"
_APPLIED = "receiver_clock_offset_applied"


def _vector(obs: xr.Dataset, values: ArrayLike, name: str) -> np.ndarray:
    """Broadcast scalars and check alignment before discarding labels."""
    n = obs.sizes["time"]
    if isinstance(values, xr.DataArray) and values.ndim:
        if values.dims != ("time",) or not np.array_equal(values.time.values, obs.time.values):
            raise ValueError(f"{name} must match observation times")
        if "time_residual_ps" in values.coords or "time_residual_ps" in obs:
            zeros = np.zeros(n, dtype=int)
            if not np.array_equal(
                values.coords.get("time_residual_ps", zeros), obs.get("time_residual_ps", zeros)
            ):
                raise ValueError(f"{name} must match time_residual_ps")
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or a.shape not in ((), (n,)) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite seconds, scalar or one value per epoch")
    return np.broadcast_to(a, (n,)).astype(np.float64)


def _epochs(obs: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    if "time" not in obs.coords or obs.time.dtype.kind != "M":
        raise ValueError("clock correction requires datetime epochs")
    epoch_steps(obs)
    time = obs.time.values
    ns = time.astype("datetime64[ns]")
    if not np.array_equal(ns.astype(time.dtype), time):
        raise ValueError("observation time outside datetime64[ns] range")
    residual = obs.get("time_residual_ps", np.zeros(time.size, dtype=np.int64))
    return ns.view(np.int64), np.asarray(residual, dtype=np.int64)


def _shift_time(
    obs: xr.Dataset, ns: np.ndarray, residual: np.ndarray, seconds: np.ndarray
) -> xr.Dataset:
    # Split the correction before adding it to a modern absolute timestamp.
    # Combining them as floating-point seconds would lose sub-microsecond digits.
    if np.any(np.abs(seconds) >= 9e6):
        raise ValueError("receiver clock offset exceeds the picosecond range")
    offset = np.rint(seconds * 1e12).astype(np.int64)
    delta, ps = np.divmod(residual - offset, 1000)
    shifted = ns + delta
    if np.any((delta < 0) & (shifted >= ns) | (delta > 0) & (shifted <= ns)):
        raise ValueError("corrected time outside datetime64[ns] range")
    out = obs.assign_coords(time=("time", shifted.view("datetime64[ns]"), obs.time.attrs))
    if "time_residual_ps" in obs or ps.any():
        out.coords["time_residual_ps"] = ("time", ps.astype(np.int16), {"units": "ps"})
    intervals = epoch_steps(out)
    if intervals.size:
        out.attrs["interval"] = float(np.median(intervals))
    return out


def _measurements(
    obs: xr.Dataset,
    out: xr.Dataset,
    offset: np.ndarray,
    drift: np.ndarray | None,
    nav: xr.Dataset | None,
) -> None:
    svs = _labels(obs)
    version = float(obs.attrs.get("version", 3.0))
    slots = _slot_assignments(obs, [sv for sv in svs if sv.startswith("R")], nav)
    bands = [_frequencies(sv[:1], version, slots.get(sv)) for sv in svs]
    code_delta = offset[:, None] * _C
    for name, var in obs.data_vars.items():
        if not isinstance(name, str) or _FIELDS.fullmatch(name) is None:
            continue
        if name[0] == "D" and drift is None:
            continue
        raw = _values(obs, name)
        valid = np.isfinite(raw)
        if name[0] != "D":
            valid &= raw != 0
        delta = code_delta
        if name[0] in "LD":
            dt = drift if name[0] == "D" else offset
            assert dt is not None
            frequencies = np.asarray([b.get(name[1], 0.0) for b in bands])
            for j in np.flatnonzero(frequencies == 0):
                if np.any(valid[:, j] & (dt != 0)):
                    raise ValueError(f"missing carrier frequency for {svs[j]} {name}")
            delta = dt[:, None] * frequencies
        corrected = raw.astype(np.float64)
        np.subtract(corrected, delta, where=valid, out=corrected)
        if var.dims == ("sv", "time"):
            corrected = corrected.T
        elif var.dims == ("time",):
            corrected = corrected[:, 0]
        out[name] = (var.dims, corrected, var.attrs)


def apply_receiver_clock(
    obs: xr.Dataset,
    offsets_s: ArrayLike | None = None,
    *,
    drift_s_s: ArrayLike | None = None,
    nav: xr.Dataset | None = None,
    undo: bool = False,
) -> xr.Dataset:
    """Apply or reverse a known receiver offset to dates, code and phase.

    Parameters
    ----------
    obs
        RINEX-like observations with datetime epochs. A missing
        ``RCV CLOCK OFFS APPL`` flag means uncorrected.
    offsets_s
        Receiver time minus system time in seconds. Supply a scalar or
        one value per epoch. Defaults to ``receiver_clock_offset(time)``
        or the legacy ``time_offset`` attribute. Gaps require an explicit
        estimate. Labelled vectors must use the input observation times.
    drift_s_s
        Optional receiver clock rate in s/s for correcting Doppler.
        Defaults to the ``receiver_clock_drift`` coordinate if present.
        Otherwise Doppler stays unchanged. Clock jumps make numerical
        differentiation of the offsets unreliable.
    nav
        Optional GLONASS broadcasts for missing FDMA channel numbers.
    undo
        Add the corrections back to already corrected observations.

    Returns
    -------
    xarray.Dataset
        Corrected epochs to the nearest picosecond, pseudoranges in
        metres, phase in cycles and Doppler in Hz (RINEX 4.02, Table 5).
        Corrections are stored as coordinates. Changed measurements are
        computed eagerly and other arrays can share storage with the input.
        A RINEX file cannot retain the optional clock drift coordinate.

    Raises
    ------
    ValueError
        For repeated correction, missing offsets or frequencies, or if
        observations would merge or change order.
    """
    ns, ps = _epochs(obs)
    flag = obs.attrs.get(_APPLIED, 0)
    if flag not in (0, 1, "0", "1"):
        raise ValueError("receiver_clock_offset_applied must be 0 or 1")
    if bool(int(flag)) != undo:
        raise ValueError(
            "receiver clock has not been applied" if undo else "receiver clock already applied"
        )
    if offsets_s is None:
        offsets_s = obs.coords.get(_OFFSET, obs.attrs.get("time_offset"))
    if offsets_s is None:
        raise ValueError("missing receiver_clock_offset, supply offsets_s")
    if drift_s_s is None:
        drift_s_s = obs.coords.get(_DRIFT)
    offset = _vector(obs, offsets_s, _OFFSET)
    drift = _vector(obs, drift_s_s, _DRIFT) if drift_s_s is not None else None
    signed = -offset if undo else offset
    out = _shift_time(obs, ns, ps, signed)
    _measurements(obs, out, signed, -drift if undo and drift is not None else drift, nav)
    out.coords[_OFFSET] = ("time", offset, {"units": "s"})
    if drift is not None:
        out.coords[_DRIFT] = ("time", drift, {"units": "s/s"})
    out.attrs[_APPLIED] = int(not undo)
    out.attrs["time_offset"] = offset.tolist()
    return out


def align_receiver_clock(
    obs: xr.Dataset, interval_s: float, *, max_offset_s: float, nav: xr.Dataset | None = None
) -> xr.Dataset:
    """Correct small receiver time offsets relative to a known sampling grid.

    Parameters
    ----------
    obs
        Uncorrected observations whose nominal sampling times are known.
        Use :func:`apply_receiver_clock` instead if the file already
        contains receiver offsets.
    interval_s
        Grid spacing in seconds, in whole nanoseconds. The grid starts
        at 1980-01-06 00:00:00 in the observation time system.
    max_offset_s
        Largest permitted absolute offset in seconds, at most half an
        interval. Equidistant epochs and collisions always raise.
    nav
        Optional GLONASS navigation data to resolve missing channel numbers.

    Returns
    -------
    xarray.Dataset
        Observations on the nearest grid points with the corresponding
        range and phase corrections. Missing epochs stay missing.

    Notes
    -----
    Use only if off-grid labels come from the receiver clock. This cannot
    estimate the true acquisition instant of an asynchronously sampled
    receiver. In particular, do not use it to resample a moving receiver.
    """
    if not np.isfinite(interval_s) or not 0 < interval_s < 9e6:
        raise ValueError("interval_s must be a positive finite number of seconds below 9e6")
    step = round(interval_s * 1e9)
    if step <= 0 or not np.isclose(interval_s * 1e9, step, rtol=0, atol=1e-6):
        raise ValueError("interval_s must be a whole number of nanoseconds")
    if not 0 <= max_offset_s <= interval_s / 2:
        raise ValueError("max_offset_s must be nonnegative and at most half of interval_s")
    ns, ps = _epochs(obs)
    recorded = obs.coords.get(_OFFSET, obs.attrs.get("time_offset"))
    if recorded is not None and np.isfinite(recorded).any():
        raise ValueError("recorded offsets present, use apply_receiver_clock")
    origin = int(np.datetime64("1980-01-06", "ns").astype(np.int64))
    remainder = ((ns % step - origin % step) % step) * 1000 + ps
    period_ps = step * 1000
    half = period_ps // 2
    if np.any(remainder == half):
        raise ValueError("an observation is halfway between two grid points")
    delta = np.where(remainder > half, remainder - period_ps, remainder)
    if np.any(np.abs(delta) > max_offset_s * 1e12):
        raise ValueError(f"observed offset exceeds max_offset_s of {max_offset_s:g} seconds")
    return apply_receiver_clock(obs, delta / 1e12, nav=nav)
