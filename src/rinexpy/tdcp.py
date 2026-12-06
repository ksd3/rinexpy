"""GPS L1 displacements from time-differenced carrier phase (TDCP)."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from ._signals import (
    SignalPair,
    _values,
    epoch_steps,
    phase_arcs,
    signal_values,
    validated_slip_masks,
)
from .api import rinexnav, rinexobs
from .broadcast import BroadcastEphemeris
from .geodesy import ecef_to_lla, saastamoinen
from .gpstime import _require_gps_time
from .multifreq import LAMBDA_L1
from .positioning import _OMEGA_EARTH
from .spp import _L1, _audit_attrs, _lnav_index, _receive_frame, gps_transmit_states, spp_from_rinex

_C = 299_792_458.0
_Source = xr.Dataset | Path | str
_Selection = Literal["nearest", "available"]


def _receiver(
    obs: xr.Dataset,
    nav: BroadcastEphemeris,
    xyz: ArrayLike | None,
    selection: _Selection,
    max_age_s: float,
) -> np.ndarray:
    if xyz is None:
        result = spp_from_rinex(obs, nav, max_age_s=max_age_s, selection=selection)
        return result.position.values
    if isinstance(xyz, xr.DataArray):
        if xyz.ndim == 2:
            if xyz.dims != ("time", "ECEF") or not np.array_equal(xyz.time.values, obs.time.values):
                raise ValueError("receiver positions must align with observation times")
            zeros = np.zeros(obs.sizes["time"], dtype=np.int16)
            if not np.array_equal(
                obs.get("time_residual_ps", zeros), xyz.coords.get("time_residual_ps", zeros)
            ):
                raise ValueError("receiver positions must match time_residual_ps")
        if "ECEF" in xyz.coords and list(xyz.ECEF.values) != ["x", "y", "z"]:
            raise ValueError("expected receiver coordinates in x, y, z order")
        if xyz.attrs.get("units", "m") != "m":
            raise ValueError("receiver positions must be in metres")
    a = np.asarray(xyz, dtype=float)
    n = obs.sizes["time"]
    if a.shape == (3,):
        if not np.isfinite(a).all() or not a.any():
            raise ValueError("expected nonzero finite receiver coordinates")
        return np.broadcast_to(a, (n, 3))
    if a.shape != (n, 3) or np.isinf(a).any() or (a == 0).all(axis=1).any():
        raise ValueError("receiver_ecef_m must be one XYZ triplet or a (time, 3) track in metres")
    return a


def _l1_pairs(obs: xr.Dataset, code: str | None) -> list[SignalPair]:
    """Select the most continuous matched code and carrier on each satellite."""
    if code is not None and code not in _L1:
        raise ValueError("code must be a GPS L1 pseudorange")
    labels = obs.sv.values.tolist()
    best = np.zeros(len(labels), dtype=int)
    pairs = [SignalPair(sv) for sv in labels]
    matched = False
    for key in _L1 if code is None else (code,):
        phase = "L1" + key[2:]
        if any(k not in obs or "G" not in obs[k].attrs.get("systems", "G") for k in (key, phase)):
            continue
        matched = True
        pr, cp = _values(obs, key), _values(obs, phase)
        valid = np.isfinite(pr) & (pr > 0) & np.isfinite(cp) & (cp != 0)
        if phase + "lli" in obs and float(obs.attrs.get("version", 3)) >= 3:
            lli = _values(obs, phase + "lli")
            valid &= np.isnan(lli) | (lli % 4 < 2)
        count = (valid[1:] & valid[:-1]).sum(axis=0)
        for j in np.flatnonzero(count > best):
            pairs[j] = SignalPair(labels[j], p1=key, l1=phase, f1_hz=1575.42e6)
            best[j] = count[j]
    if not matched:
        raise ValueError("TDCP needs matching GPS L1 pseudorange and carrier phase")
    return pairs


def _directions(
    position: np.ndarray, receiver: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    line = receiver - _receive_frame(position, receiver)
    rho = np.linalg.norm(line, axis=-1)
    np.divide(line, rho[:, None], out=line, where=rho[:, None] != 0)
    elevation = np.rad2deg(np.arcsin(np.clip(-np.einsum("ij,ij->i", line, up), -1, 1)))
    # The rotated satellite itself depends on light time. Implicitly
    # differentiate the geometric range to include this small term.
    rate = line[:, 0] * receiver[:, 1] - line[:, 1] * receiver[:, 0]
    line /= (1 + (_OMEGA_EARTH / _C) * rate)[:, None]
    elevation[rho == 0] = np.nan
    return line, rho, elevation


def _frame(receiver: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat, lon, height = ecef_to_lla(*receiver.T)
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    up = np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))
    east = np.column_stack((-np.sin(lam), np.cos(lam), np.zeros_like(lam)))
    north = np.cross(up, east)
    return np.stack((east, north, up), axis=1), height


def _fit(
    design: np.ndarray, observed: np.ndarray, distances: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve unweighted displacement and clock in batches, retaining leverage."""
    a = np.where(active[..., None], design, 0.0)
    y = np.where(active, observed, 0.0)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    ranked = s[:, -1] > s[:, 0] * 1e-9
    inv = np.where(ranked[:, None], s, 1.0)
    gain = (vt.transpose(0, 2, 1) / inv[:, None, :]) @ u.transpose(0, 2, 1)
    solution = np.einsum("ijk,ik->ij", gain, y)
    # Linearization is at the receiver's initial position. Account for
    # range curvature on a long step without subtracting two large radii.
    along = np.einsum("ijk,ik->ij", a[..., :3], solution[:, :3])
    length2 = (solution[:, :3] ** 2).sum(axis=1)
    correction = (length2[:, None] - along**2) / np.where(active, 2 * distances, 1.0)
    y -= np.where(active, correction, 0.0)
    solution = np.einsum("ijk,ik->ij", gain, y)
    residual = y - np.einsum("ijk,ik->ij", a, solution)
    # R = I - A pinv(A). Its diagonal gives the residual variance
    # relative to equal independent phase-difference errors.
    leverage = np.einsum("ijk,ijk->ij", u, u)
    score = np.abs(residual) / np.sqrt(np.maximum(1 - leverage, 1e-12))
    return solution, residual, score, ranked


def _solve(
    lines: np.ndarray,
    changes: np.ndarray,
    ranges: np.ndarray,
    limit: float | None,
    exclusions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit only sufficiently observed epochs and retry flagged intervals."""
    active = np.isfinite(changes)
    used = np.zeros_like(active)
    excluded = np.zeros_like(active)
    n = len(active)
    status = np.full(n, "insufficient_satellites", dtype="U24")
    result = np.full((n, 4), np.nan)
    residuals = np.full_like(changes, np.nan)
    minimum = 4 if limit is None else 5
    eligible = np.flatnonzero(active.sum(axis=1) >= minimum)
    for start in range(0, len(eligible), 4096):
        rows = eligible[start : start + 4096]
        for attempt in range(exclusions + 1):
            a = np.ones((*active[rows].shape, 4))
            a[..., :3] = lines[rows]
            solution, residual, score, ranked = _fit(a, changes[rows], ranges[rows], active[rows])
            status[rows] = np.where(ranked, "residual_limit", "rank_deficient")
            accepted = ranked if limit is None else ranked & (score.max(axis=1) <= limit)
            good = rows[accepted]
            result[good] = solution[accepted]
            residuals[good] = np.where(active[good], residual[accepted], np.nan)
            used[good] = active[good]
            status[good] = "ok"
            if attempt == exclusions or accepted.all():
                break
            retry = ranked & ~accepted & (active[rows].sum(axis=1) > minimum)
            if not retry.any():
                break
            rows = rows[retry]
            worst = score[retry].argmax(axis=1)
            excluded[rows, worst] = True
            active[rows, worst] = False
    return result, residuals, used, excluded, status


def _changes(
    obs: xr.Dataset,
    nav: BroadcastEphemeris,
    pairs: list[SignalPair],
    receiver: np.ndarray,
    rotation: np.ndarray,
    height: np.ndarray,
    continuous: np.ndarray,
    lag: int,
    phase: np.ndarray,
    selection: _Selection,
    max_age_s: float,
    elevation_mask_deg: float,
    apply_tropo: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare the corrected phase changes on a common broadcast."""
    ranges = signal_values(obs, pairs, "p1")
    source = xr.Dataset({"C1": (("time", "sv"), ranges)}, coords={"time": obs.time, "sv": obs.sv})
    if "time_residual_ps" in obs:
        source.coords["time_residual_ps"] = obs.time_residual_ps
    data = gps_transmit_states(source, nav, selection=selection, max_age_s=max_age_s)
    tx = data.transmit_time.values
    usable = continuous.copy()
    usable[lag:] &= (tx[lag:] > tx[:-lag]) & np.isfinite(receiver[:-lag]).all(axis=1)[:, None]
    rows, cols = np.nonzero(usable)
    previous = rows - lag
    sv = obs.sv.values[cols]
    t0 = tx[previous, cols]
    t1 = tx[rows, cols]
    end = nav.state(sv, t1, selection_time=t0, selection=selection, max_age_s=max_age_s)
    bias = end["clock_bias_s"] - np.nan_to_num(end["tgd_s"], nan=0.0)
    # When the chosen message changed, recompute emission times with
    # the original clock before differencing satellite coordinates.
    valid = end["valid"] & np.isfinite(bias) & (np.abs(bias) < 1)
    shift = np.where(valid, bias - data.clock_bias_s.values[rows, cols], 0.0)
    changed = np.flatnonzero(shift != 0.0)
    if changed.size:
        r, c = rows[changed], cols[changed]
        flight_ns = ranges[r, c] * (1e9 / _C) + bias[changed] * 1e9
        if "time_residual_ps" in obs:
            flight_ns -= obs.time_residual_ps.values[r] * 1e-3
        corrected = obs.time.values[r].astype("datetime64[ns]") - np.rint(flight_ns).astype(
            "m8[ns]"
        )
        valid[changed] &= corrected > t0[changed]
        revised = nav.state(
            sv[changed],
            np.maximum(corrected, t0[changed]),
            selection_time=t0[changed],
            selection=selection,
            max_age_s=max_age_s,
        )
        valid[changed] &= revised["valid"]
        end["position_m"][changed] = revised["position_m"]
        bias[changed] = revised["clock_bias_s"] - np.nan_to_num(revised["tgd_s"], nan=0.0)
    # Both ranges use the position at the beginning of the interval.
    # The later receiver coordinate plays no role in estimating its motion.
    rx = receiver[previous]
    up = rotation[previous, 2]
    _, rho0, el0 = _directions(data.position.values[previous, cols], rx, up)
    line, rho1, el1 = _directions(end["position_m"], rx, up)
    valid &= (el0 >= elevation_mask_deg) & (el1 >= elevation_mask_deg)
    valid &= np.isfinite(bias) & (np.abs(bias) < 1)
    y = (phase[rows, cols] - phase[previous, cols]) * LAMBDA_L1
    y += _C * (bias - data.clock_bias_s.values[previous, cols]) - (rho1 - rho0)
    if apply_tropo and valid.any():
        # Hold atmospheric conditions fixed across the two endpoints.
        altitude = float(np.median(height[previous[valid]]))
        if not -1000 <= altitude <= 10000:
            raise ValueError("supply a terrestrial receiver position or set apply_tropo=False")
        dry0 = saastamoinen(el0[valid], altitude)
        dry1 = saastamoinen(el1[valid], altitude)
        y[valid] -= np.where((dry0 > 0) & (dry1 > 0), dry1 - dry0, np.nan)
    line_grid = np.full((*ranges.shape, 3), np.nan)
    changes, distances, elevation = (np.full(ranges.shape, np.nan) for _ in range(3))
    line_grid[rows, cols] = line
    changes[rows, cols] = np.where(valid, y, np.nan)
    distances[rows, cols] = rho1
    elevation[rows, cols] = np.minimum(el0, el1)
    return line_grid, changes, distances, elevation


def tdcp_from_rinex(
    obs: _Source,
    nav: _Source | BroadcastEphemeris,
    *,
    receiver_ecef_m: ArrayLike | None = None,
    code: str | None = None,
    lag: int = 1,
    max_gap_s: float | None = None,
    elevation_mask_deg: float = 10.0,
    max_age_s: float = 7200.0,
    selection: _Selection = "nearest",
    exclude_lnav_conflicts: bool = False,
    respect_health_updates: bool = False,
    max_residual_m: float | None = 0.10,
    max_exclusions: int = 1,
    apply_tropo: bool = True,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
) -> xr.Dataset:
    """Estimate displacement and mean velocity from GPS L1 phases.

    Parameters
    ----------
    obs, nav
        Observation and navigation RINEX paths or loaded datasets in GPS
        time. Load observations with ``useindicators=True`` for loss of lock
        and half-cycle flags. File inputs load these automatically. For
        repeated processing pass an LNAV :class:`BroadcastEphemeris` as ``nav``.
    receiver_ecef_m
        Approximate station XYZ or a (time, 3) receiver track in metres.
        If omitted, estimate the starting point of each interval from
        code via :func:`spp_from_rinex`. A static reference on a moving
        receiver can cause substantial velocity errors.
    code
        GPS L1 code, e.g. ``"C1C"``. By default choose the code and matching
        phase with the most adjacent valid samples for each satellite.
    lag
        Interval length in samples. For example, ``lag=5`` on a 5 Hz receiver
        gives overlapping one-second averages every 0.2 seconds. A break
        anywhere inside an interval invalidates that satellite. Longer
        differences can reduce noise but smooth rapid motion.
    max_gap_s
        Largest allowed adjacent time step even when lag exceeds one.
        Defaults to 1.5 times the median step.
    elevation_mask_deg
        Require both endpoint elevations to meet this mask. Atmospheric
        corrections require at least 3 degrees.
    max_age_s, selection
        Choose a healthy LNAV broadcast at the first transmission and
        check its age again at the second. Use ``"available"`` to exclude
        messages transmitted after the first endpoint.
    respect_health_updates
        Require ``selection="available"`` and retire earlier models after
        an unhealthy transmission. For a prebuilt index, enable this
        option when building the index.
    exclude_lnav_conflicts
        Apply the offline archive check described in :func:`gps_transmit_states`.
        This can use later messages even with ``selection="available"``.
    max_residual_m, max_exclusions
        Screen absolute residuals divided by the square root of one
        minus leverage. Retry after dropping the largest offender, up to
        the exclusion limit. Screening requires five satellites after
        exclusions. Set the threshold to None to allow an unchecked
        four-satellite solution.
    apply_tropo
        Model changing slant delay with Saastamoinen at the median
        receiver height and standard atmospheric conditions.
    slip_masks
        Optional per-satellite Boolean arrays marking the first epoch
        after a slip, aligned with the observations.

    Returns
    -------
    xarray.Dataset
        Each time labels the interval ending there. ECEF displacement
        and receiver clock change are estimated jointly. ECEF and local
        east, north, up velocities are means over the interval, in m/s.
        Failed intervals and the first ``lag`` observations have NaN estimates.
        Inspect ``status``, ``used``, ``excluded`` and ``residual_m``.

    Notes
    -----
    Uses a common broadcast for consecutive epochs following Freda et al.
    (2015), doi:10.1007/s10291-014-0425-1. Carrier ambiguity cancels on
    uninterrupted arcs. This is a single-frequency short-interval model.
    Rapid ionospheric variation, multipath, undetected slips and poor
    geometry can bias the estimate. Residual checks cannot identify all
    such events. Integrating the estimates accumulates error.
    """
    if not 0 <= elevation_mask_deg < 90:
        raise ValueError("elevation_mask_deg must be in [0, 90)")
    if max_residual_m is not None and (not np.isfinite(max_residual_m) or max_residual_m <= 0):
        raise ValueError("max_residual_m must be positive and finite or None")
    if (
        isinstance(max_exclusions, bool)
        or not isinstance(max_exclusions, (int, np.integer))
        or max_exclusions < 0
    ):
        raise ValueError("max_exclusions must be a nonnegative integer")
    with ExitStack() as stack:
        if not isinstance(obs, xr.Dataset):
            obs = stack.enter_context(
                rinexobs(obs, use="G", meas=["C1", "P1", "L1"], useindicators=True)
            )
        if not isinstance(nav, (xr.Dataset, BroadcastEphemeris)):
            nav = stack.enter_context(
                rinexnav(nav, use="G", records=Path(nav).suffix.lower() != ".nc")
            )
        _require_gps_time(obs.attrs.get("time_system"), "TDCP observations")
        if "time" not in obs.coords or obs.time.dtype.kind != "M":
            raise ValueError("TDCP requires datetime observation times")
        if "sv" not in obs.coords or obs.sv.dims != ("sv",) or not obs.get_index("sv").is_unique:
            raise ValueError("TDCP requires unique satellite labels")
        gps = [
            i
            for i, sv in enumerate(obs.sv.values)
            if str(sv).startswith("G") and len(str(sv)) == 3 and str(sv)[1:].isdigit()
        ]
        if not gps:
            raise ValueError("observation data have no GPS satellites")
        steps = epoch_steps(obs)
        if not steps.size:
            raise ValueError("TDCP requires at least two epochs")
        if (
            isinstance(lag, bool)
            or not isinstance(lag, (int, np.integer))
            or not 1 <= lag <= len(steps)
        ):
            raise ValueError("lag must be a positive integer smaller than the epoch count")
        lag = int(lag)
        masks = validated_slip_masks(obs, slip_masks)
        obs = obs.isel(sv=gps)
        pairs = _l1_pairs(obs, code)
        phase = signal_values(obs, pairs, "l1")
        gap = 1.5 * float(np.median(steps)) if max_gap_s is None else max_gap_s
        arcs = phase_arcs(obs, pairs, max_gap_s=gap, phases=(phase, phase))
        continuous = arcs.valid & ~arcs.start
        for j, pair in enumerate(pairs):
            if pair.sv in masks:
                continuous[:, j] &= ~masks[pair.sv]
        if "receiver_clock_reset" in obs:
            reset = obs.receiver_clock_reset
            if reset.dims != ("time",) or not np.isin(reset.values, [0, 1]).all():
                raise ValueError("receiver_clock_reset must be Boolean along time")
            continuous[reset.values.astype(bool)] = False
        if lag > 1:
            # Prefix counts make this linear even when the lag is large.
            breaks = np.cumsum(~continuous, axis=0)
            continuous[lag:] = breaks[lag:] == breaks[:-lag]
            continuous[:lag] = False
        nav = _lnav_index(nav, selection, exclude_lnav_conflicts, respect_health_updates)
        receiver = _receiver(obs, nav, receiver_ecef_m, selection, max_age_s)
        rotation, height = _frame(receiver)
        cutoff = max(3.0, elevation_mask_deg) if apply_tropo else elevation_mask_deg
        lines, changes, distances, elevation = _changes(
            obs,
            nav,
            pairs,
            receiver,
            rotation,
            height,
            continuous,
            lag,
            phase,
            selection,
            max_age_s,
            cutoff,
            apply_tropo,
        )
        time = obs.time.values
        svs = obs.sv.values
        extra = obs.coords.get("time_residual_ps")
    result, residual, used, excluded, status = _solve(
        lines, changes, distances, max_residual_m, max_exclusions
    )
    status[:lag] = "no_previous_epoch"
    status[lag:][~np.isfinite(receiver[:-lag]).all(axis=1)] = "no_receiver_position"
    gaps = np.cumsum(np.r_[False, steps > gap])
    status[lag:][gaps[lag:] != gaps[:-lag]] = "gap"
    # Subtract endpoints directly. Subtracting sums of floating point
    # intervals loses picosecond residuals towards the end of a long arc.
    ns = time.astype("datetime64[ns]", copy=False)
    interval = (ns[lag:] - ns[:-lag]).astype(np.float64)
    if extra is not None:
        ps = extra.values.astype(np.int64)
        interval += (ps[lag:] - ps[:-lag]) * 1e-3
    dt = np.full(len(time), np.nan)
    dt[lag:] = interval / 1e9
    velocity = result[:, :3] / dt[:, None]
    local = np.full_like(velocity, np.nan)
    local[lag:] = np.einsum("ijk,ik->ij", rotation[:-lag], velocity[lag:])
    dims = ("time", "sv")
    out = xr.Dataset(
        {
            "displacement_m": (("time", "ECEF"), result[:, :3], {"units": "m"}),
            "velocity_m_s": (("time", "ECEF"), velocity, {"units": "m/s"}),
            "velocity_enu_m_s": (("time", "ENU"), local, {"units": "m/s"}),
            "clock_change_s": ("time", result[:, 3] / _C, {"units": "s"}),
            "interval_s": ("time", dt, {"units": "s"}),
            "residual_m": (dims, residual, {"units": "m"}),
            "min_elevation_deg": (dims, elevation, {"units": "degrees"}),
            "continuous": (dims, continuous),
            "used": (dims, used),
            "excluded": (dims, excluded),
            "n_used": ("time", used.sum(axis=1)),
            "status": ("time", status),
        },
        coords={
            "time": time,
            "sv": svs,
            "ECEF": ["x", "y", "z"],
            "ENU": ["east", "north", "up"],
            "code_l1": ("sv", [p.p1 or "" for p in pairs]),
            "phase_l1": ("sv", [p.l1 or "" for p in pairs]),
        },
        attrs={
            "time_system": "GPS",
            "selection": selection,
            **_audit_attrs(nav),
            "max_gap_s": gap,
            "lag": lag,
            "effective_elevation_mask_deg": cutoff,
            "saastamoinen": int(apply_tropo),
            "max_exclusions": max_exclusions,
            "max_residual_m": max_residual_m if max_residual_m is not None else np.nan,
        },
    )
    if extra is not None:
        out.coords["time_residual_ps"] = extra.variable
    return out
