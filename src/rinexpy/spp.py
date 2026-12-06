"""Code-based GPS positioning from RINEX observations and broadcasts."""

from __future__ import annotations

import math
import re
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

from . import _native
from .api import rinexnav, rinexobs
from .broadcast import BroadcastEphemeris
from .geodesy import (
    _DOP_NAMES,
    _dop_block,
    _enu_rotation,
    _klobuchar_epoch,
    _mapping_days,
    _receiver_geometry,
    _troposphere_mask,
    _zenith_hydrostatic_delay,
    azimuth_elevation,
    niell_mapping,
    saastamoinen,
    standard_atmosphere,
)
from .gpstime import _require_gps_time
from .positioning import _OMEGA_EARTH, iono_free_pseudorange, spp_solve

_C = 299_792_458.0
_Code = str | tuple[str, str] | None
_Selection = Literal["nearest", "available"]
_L1 = ("C1C", "C1", "C1W", "P1", "C1P", "C1Y", "C1M", "C1S", "C1L", "C1X")
_L2 = ("C2W", "P2", "C2P", "C2Y", "C2C", "C2", "C2L", "C2S", "C2X", "C2M", "C2D")


def _gps_ranges(
    obs: xr.Dataset, dual_frequency: bool, codes: _Code
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose one code or pair per satellite by jointly usable coverage."""
    first: tuple[str, ...]
    second: tuple[str, ...]
    if codes is None:
        first = ("C1W", "P1", "C1P", *_L1[:2], *_L1[5:]) if dual_frequency else _L1
        second = _L2
    elif isinstance(codes, str) and not dual_frequency and codes in _L1:
        first, second = (codes,), ()
    elif (
        dual_frequency
        and isinstance(codes, tuple)
        and len(codes) == 2
        and codes[0] in _L1
        and codes[1] in _L2
    ):
        first, second = (codes[0],), (codes[1],)
    else:
        raise ValueError("codes must specify one GPS L1 code or an L1/L2 pair in dual mode")

    arrays = {}
    for name in (*first, *(second if dual_frequency else ())):
        if name not in obs.data_vars:
            continue
        var = obs[name]
        if "G" not in var.attrs.get("systems", "G"):
            continue
        values = var.transpose("time", "sv").values.astype(float, copy=False)
        arrays[name] = values, np.isfinite(values) & (values > 0)
    left = [code for code in first if code in arrays]
    right = [code for code in second if code in arrays] if dual_frequency else [""]
    if not left or not right:
        raise ValueError("observation data lack the requested GPS pseudorange codes")
    shape = (obs.sizes["time"], obs.sizes["sv"])
    ranges = np.full(shape, np.nan)
    l1, l2 = (np.full(shape[1], "", dtype="U3") for _ in range(2))
    best = np.zeros(shape[1], dtype=np.int64)
    for a in left:
        x, valid1 = arrays[a]
        for b in right:
            mask = valid1 & arrays[b][1] if b else valid1
            count = np.count_nonzero(mask, axis=0)
            update = count > best
            if not update.any():
                continue
            best[update] = count[update]
            l1[update], l2[update] = a, b
            pr = x[:, update]
            if b:
                pr = iono_free_pseudorange(pr, arrays[b][0][:, update])
            ranges[:, update] = np.where(mask[:, update], pr, np.nan)
    return ranges, l1, l2


def _lnav_index(
    nav: xr.Dataset | BroadcastEphemeris,
    selection: _Selection,
    exclude_lnav_conflicts: bool,
    respect_health_updates: bool,
) -> BroadcastEphemeris:
    """Share an LNAV index between stations and processing stages."""
    if selection != "available" and (
        respect_health_updates
        or (isinstance(nav, BroadcastEphemeris) and nav.respect_health_updates)
    ):
        raise ValueError('respect_health_updates requires selection="available"')
    if isinstance(nav, BroadcastEphemeris):
        if respect_health_updates and not nav.respect_health_updates:
            raise ValueError("rebuild the GPS index with respect_health_updates=True")
        if nav._message_type != "LNAV":
            raise ValueError("GPS positioning requires an LNAV index")
        if exclude_lnav_conflicts and nav.lnav_conflicts is None:
            raise ValueError("rebuild the GPS index with exclude_lnav_conflicts=True")
        return nav
    return BroadcastEphemeris(
        nav,
        exclude_lnav_conflicts=exclude_lnav_conflicts,
        respect_health_updates=respect_health_updates,
    )


def _audit_attrs(index: BroadcastEphemeris) -> dict[str, int]:
    """Count archive issues separately from exclusions in a particular fix."""
    attrs = {"respect_health_updates": 1} if index.respect_health_updates else {}
    if index.lnav_conflicts is None:
        return attrs
    return {
        **attrs,
        "lnav_conflicts": len(index.lnav_conflicts),
        "lnav_orbit_collisions": len(index.lnav_orbit_collisions or ()),
        "lnav_unchecked_count": index.lnav_unchecked_count or 0,
    }


def gps_transmit_states(
    obs: xr.Dataset,
    nav: xr.Dataset | BroadcastEphemeris,
    *,
    dual_frequency: bool = False,
    codes: _Code = None,
    max_age_s: float = 7200.0,
    selection: _Selection = "nearest",
    exclude_lnav_conflicts: bool = False,
    respect_health_updates: bool = False,
    receiver_ecef_m: tuple[float, float, float] | np.ndarray | None = None,
) -> xr.Dataset:
    """Match GPS ranges to healthy LNAV states at each signal's emission.

    Parameters
    ----------
    obs:
        GPS or mixed observation dataset in GPS time. Code values are
        metres and zero or negative values are treated as missing.
    nav:
        RINEX 2/3/4 navigation dataset, dense or ``records=True``,
        or a reusable GPS LNAV :class:`BroadcastEphemeris` index.
    dual_frequency:
        Combine L1 and L2 to remove the first-order ionospheric delay.
        This also cancels the broadcast group delay. It increases code noise.
    codes:
        A single L1 code such as ``"C1C"``, or an L1/L2 tuple such as
        ``("C1W", "C2W")`` in dual mode. By default use the code or pair
        with the most valid samples independently for each satellite.
    max_age_s, selection:
        Ephemeris age and lookup policy as in :meth:`BroadcastEphemeris.state`.
        Use ``selection="available"`` for causal message selection.
    respect_health_updates:
        Require ``selection="available"`` and retire earlier models after
        an unhealthy transmission. For a prebuilt index, enable this
        option when building the index.
    exclude_lnav_conflicts:
        Check all transmissions for contradictory issues and repeated orbits
        on different satellites. This offline check can use later messages
        even with ``selection="available"``. For a prebuilt index, enable the
        check when building it. An already screened index stays screened.
        The result attributes count conflicting issues, shared orbit models
        and unchecked rows in the entire archive.
    receiver_ecef_m:
        Optional fixed receiver XYZ in metres, such as ``obs.attrs["position"]``.
        Also compute satellite directions and distances in the reception
        frame. The receiver latitude and height refer to the WGS84 ellipsoid.

    Returns
    -------
    xarray.Dataset
        GPS columns with selected code labels, observed range, transmit
        time (GPST, rounded to ns), satellite ECEF position at transmission
        in metres, signal clock bias in seconds and clock-corrected range
        in metres. Missing products have NaN states and NaT times. For
        L1 the clock includes the broadcast group delay if available.
        Additional code-specific biases are not estimated. The coordinates
        in ``position`` are in the transmission frame. When a receiver is
        supplied, ``reception_frame_position``, ``azimuth_deg``, ``elevation_deg``
        and ``geometric_range_m`` include Earth rotation during signal flight.
        No elevation mask or atmospheric refraction correction is applied.

    Notes
    -----
    See ESA Navipedia, "Emission Time Computation", equation 4. First
    estimate the satellite clock at the measured transmission timestamp,
    then re-evaluate it and the orbit at the corrected GPS time. All valid
    pairs are evaluated in batches, skipping empty satellite/epoch cells.
    """
    for product, source in (("OBS", obs), ("NAV", nav)):
        _require_gps_time(source.attrs.get("time_system"), product)
    if obs.time.dims != ("time",) or obs.sv.dims != ("sv",) or obs.time.dtype.kind != "M":
        raise ValueError("expected time and satellite axes in observation data")
    if not obs.get_index("sv").is_unique:
        raise ValueError("observations require unique satellite labels")
    gps = [i for i, sv in enumerate(obs.sv.values) if re.fullmatch(r"G\d{2}", str(sv))]
    if not gps:
        raise ValueError("observation data have no GPS satellites")
    source = obs.isel(sv=gps)
    times = source.time.values.astype("datetime64[ns]", copy=False)
    if np.isnat(times).any():
        raise ValueError("observation times must be valid")
    labels = source.sv.values.astype(str)
    ranges, l1, l2 = _gps_ranges(source, dual_frequency, codes)
    # A malformed multi-billion-metre value must never wrap a timestamp.
    rows, cols = np.nonzero(np.isfinite(ranges) & (ranges > 0) & (ranges < _C))
    residual = np.zeros(times.size)
    if "time_residual_ps" in source.coords:
        residual = source.time_residual_ps.values * 1e-3
    measured_ns = ranges[rows, cols] * (1e9 / _C) - residual[rows]
    epoch = times[rows]
    sv = labels[cols]
    index = _lnav_index(nav, selection, exclude_lnav_conflicts, respect_health_updates)
    tx = epoch - np.rint(measured_ns).astype("timedelta64[ns]")
    for iteration in range(2):
        state = index.state(sv, tx, max_age_s=max_age_s, selection=selection)
        bias = state["clock_bias_s"]
        if not dual_frequency:
            bias = bias - np.nan_to_num(state["tgd_s"], nan=0.0)
        if iteration == 0:
            valid = state["valid"] & np.isfinite(bias) & (np.abs(bias) < 1)
            delay = measured_ns + np.where(valid, bias, 0.0) * 1e9
            tx = epoch - np.rint(delay).astype("timedelta64[ns]")
    valid &= state["valid"] & np.isfinite(bias) & (np.abs(bias) < 1)
    where = rows[valid], cols[valid]
    xyz = np.full((*ranges.shape, 3), np.nan)
    xyz[where] = state["position_m"][valid]
    clocks, age, tgd = (np.full(ranges.shape, np.nan) for _ in range(3))
    clocks[where] = bias[valid]
    age[where] = state["age_s"][valid]
    tgd[where] = state["tgd_s"][valid]
    transmission = np.full(ranges.shape, np.datetime64("NaT", "ns"))
    transmission[where] = tx[valid]
    dims = ("time", "sv")
    coords = {"time": source.time, "sv": labels, "ECEF": ["x", "y", "z"], "code_l1": ("sv", l1)}
    if dual_frequency:
        coords["code_l2"] = ("sv", l2)
    result = xr.Dataset(
        {
            "position": ((*dims, "ECEF"), xyz, {"units": "m"}),
            "transmit_time": (dims, transmission),
            "range_m": (dims, ranges, {"units": "m"}),
            "corrected_range_m": (dims, ranges + _C * clocks, {"units": "m"}),
            "clock_bias_s": (dims, clocks, {"units": "s"}),
            "age_s": (dims, age, {"units": "s"}),
            "tgd_s": (dims, tgd, {"units": "s"}),
            "valid": (dims, np.isfinite(clocks)),
        },
        coords=coords,
        attrs={
            "time_system": "GPS",
            "selection": selection,
            **_audit_attrs(index),
            "combination": "L1/L2" if dual_frequency else "L1",
        },
    )

    if receiver_ecef_m is not None:
        receiver = np.asarray(receiver_ecef_m, dtype=float)
        if receiver.shape != (3,) or not np.all(np.isfinite(receiver)) or not receiver.any():
            raise ValueError("receiver_ecef_m must contain nonzero, finite ECEF coordinates")
        projected = np.full_like(xyz, np.nan)
        projected[where] = _receive_frame(xyz[where], receiver)
        az, el = azimuth_elevation(receiver, projected)
        result["reception_frame_position"] = ((*dims, "ECEF"), projected, {"units": "m"})
        result["azimuth_deg"] = (dims, az, {"units": "degrees"})
        result["elevation_deg"] = (dims, el, {"units": "degrees"})
        distance = np.linalg.norm(projected - receiver, axis=-1)
        result["geometric_range_m"] = (dims, distance, {"units": "m"})
        result.attrs["receiver_ecef_m"] = receiver.tolist()
    return result


def _receive_frame(position: np.ndarray, receiver: np.ndarray) -> np.ndarray:
    """Rotate transmit-time ECEF to reception using geometric flight time.

    Supply satellite triples in metres with shape (n, 3) and either a
    fixed receiver (3,) or a receiver track (n, 3) in metres. Each row
    uses its own geometric flight time, excluding the receiver clock.
    """
    position = np.asarray(position, dtype=float)
    receiver = np.asarray(receiver, dtype=float)
    if position.ndim != 2 or position.shape[1] != 3 or receiver.shape not in ((3,), position.shape):
        raise ValueError("expected (n, 3) positions and a (3,) or (n, 3) receiver")
    if _native.receive_frame is not None and position.flags.aligned and receiver.flags.aligned:
        return _native.receive_frame(position, receiver)
    x, y, z = position.T
    rx, ry = receiver.T[:2]
    factor = _OMEGA_EARTH / _C
    # Correct the first geometric range for Earth rotation before
    # computing the final angle. This avoids an extra rotation per link.
    distance = np.linalg.norm(position - receiver, axis=-1)
    angle = factor * (distance + factor * (x * ry - y * rx))
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.column_stack((cosine * x + sine * y, -sine * x + cosine * y, z))


def _source_data(
    stack: ExitStack,
    obs: xr.Dataset | Path | str,
    nav: xr.Dataset | Path | str | BroadcastEphemeris,
    epoch: int | None,
    dual: bool,
) -> tuple[xr.Dataset, xr.Dataset | BroadcastEphemeris]:
    """Open only the needed product and close only files owned by the solver."""
    if not isinstance(obs, xr.Dataset):
        meas = ["C1", "P1", "C2", "P2"] if dual else ["C1", "P1"]
        obs = stack.enter_context(rinexobs(obs, use="G", meas=meas))
    if not isinstance(nav, (xr.Dataset, BroadcastEphemeris)):
        text = Path(nav).suffix.lower() != ".nc"
        nav = stack.enter_context(rinexnav(nav, use="G", records=text))
    if epoch is not None:
        if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)):
            raise ValueError("epoch must be an integer observation index")
        n = obs.sizes["time"]
        if not -n <= epoch < n:
            raise IndexError(f"epoch {epoch} outside the {n} observation epochs")
        obs = obs.isel(time=[epoch])
    return obs, nav


def _niell_standard(
    elevation: np.ndarray, latitude: float, height: float, day: float
) -> np.ndarray:
    """Map standard-atmosphere zenith hydrostatic and wet delays separately."""
    temperature, pressure, vapor = standard_atmosphere(height)
    zhd = _zenith_hydrostatic_delay(pressure, latitude, height)
    zwd = 0.002277 * (1255.0 / temperature + 0.05) * vapor
    dry, wet = niell_mapping(elevation, latitude, height, day)
    return dry * zhd + wet * zwd


def spp_from_rinex(
    obs: xr.Dataset | Path | str,
    nav: xr.Dataset | Path | str | BroadcastEphemeris,
    *,
    epoch: int | None = None,
    dual_frequency: bool = False,
    codes: _Code = None,
    elevation_mask_deg: float = 7.0,
    initial_guess: tuple[float, float, float] | None = None,
    max_age_s: float = 7200.0,
    selection: _Selection = "nearest",
    exclude_lnav_conflicts: bool = False,
    respect_health_updates: bool = False,
    apply_tropo: bool = True,
    tropo_mapping: Literal["saastamoinen", "niell"] = "saastamoinen",
    apply_klobuchar: bool | None = None,
    raim: bool = False,
    sigma_pr: float = 5.0,
    p_fa: float = 1e-4,
    max_exclusions: int = 2,
) -> xr.Dataset:
    """Solve independent GPS single-point positions from RINEX OBS and NAV.

    Parameters
    ----------
    obs, nav:
        Observation and navigation paths or loaded datasets in GPS time.
        Supports mixed files and compact navigation records. Requires
        healthy GPS LNAV messages covering the observation time. You can
        also supply a reusable LNAV :class:`BroadcastEphemeris` as ``nav``.
    epoch:
        Zero-based observation index. Negative indices count from the end.
        By default every epoch is solved independently, including on moving
        receivers. The time dimension is retained for a single result.
    dual_frequency, codes, max_age_s, selection:
        Code combination and ephemeris policy for :func:`gps_transmit_states`.
    respect_health_updates:
        Require ``selection="available"`` and retire earlier models after
        an unhealthy transmission. For a prebuilt index, enable this
        option when building the index.
    exclude_lnav_conflicts:
        Apply the offline archive check described in :func:`gps_transmit_states`.
        This can use later messages even with ``selection="available"``.
    elevation_mask_deg:
        Exclude satellites below this elevation after a preliminary fix.
        With tropospheric correction the effective cutoff is at least
        3 degrees. Near the horizon the classical slant approximation
        can give a negative delay of unbounded magnitude. The result
        attributes record both the requested and effective cutoffs.
    initial_guess:
        ECEF coordinates in metres to initialize the preliminary solve.
        Defaults to the RINEX approximate position, or the origin if absent.
    apply_tropo:
        Correct for the Saastamoinen slant delay in a standard atmosphere.
        This mode targets near-Earth receivers with coarse heights from
        -2 to 20 km. At high altitudes links with a nonpositive model
        delay are also dropped. Disable it above the atmosphere.
    tropo_mapping:
        Use the classical Saastamoinen slant formula by default. With
        ``"niell"``, map hydrostatic and wet zenith delays separately
        using Niell (1996), latitude and fractional GPS day of year.
        Both modes use standard atmospheric conditions. The preliminary
        ellipsoidal height approximates height above sea level for Niell.
        This option needs no weather file.
    apply_klobuchar:
        Use broadcast ionosphere coefficients. By default enabled for L1
        when a GPS alpha/beta header is available. True makes them mandatory.
        The dual-frequency combination already removes the first-order delay.
    raim, sigma_pr, p_fa, max_exclusions:
        Enable residual testing and exclusion as in :func:`spp_solve`.
        Requires at least five usable satellites. Specify the code noise
        in metres for the chosen combination. A loose preliminary test
        protects elevation and atmosphere estimates against gross errors.
        The final test uses the requested noise and exclusion limit.
        This is a diagnostic test.

    Returns
    -------
    xarray.Dataset
        ``position(time, ECEF)`` in metres, receiver clock bias in seconds,
        latitude and longitude in degrees, ellipsoidal height in metres,
        dilution of precision and post-fit residuals per satellite.
        Check ``status`` before use. Unsolved and failed RAIM epochs retain
        their time label and NaN positions. ``used`` and ``excluded``
        identify the fitted and rejected ranges in the last attempted fit.
        The ``code_l1`` and optional ``code_l2`` coordinates identify signals.
        Positions refer to the observed antenna, with no marker correction.

    Examples
    --------
    >>> import rinexpy as rp
    >>> fix = rp.spp_from_rinex("station.18o", "station.18n", epoch=0)  # doctest: +SKIP
    """
    if not 0 <= elevation_mask_deg < 90:
        raise ValueError("elevation_mask_deg must be between 0 and 90 degrees, excluding 90")
    effective_mask = _troposphere_mask(elevation_mask_deg, apply_tropo)
    if tropo_mapping not in ("saastamoinen", "niell"):
        raise ValueError("tropo_mapping must be 'saastamoinen' or 'niell'")
    if tropo_mapping == "niell" and not apply_tropo:
        raise ValueError("tropo_mapping='niell' requires apply_tropo=True")
    if dual_frequency and apply_klobuchar:
        raise ValueError("cannot apply Klobuchar to an ionosphere-free code combination")
    if raim and (
        not np.isfinite(sigma_pr)
        or sigma_pr <= 0
        or not 0 < p_fa < 1
        or not isinstance(max_exclusions, (int, np.integer))
        or isinstance(max_exclusions, bool)
        or max_exclusions < 0
    ):
        raise ValueError("invalid RAIM settings")
    with ExitStack() as stack:
        obs, nav = _source_data(stack, obs, nav, epoch, dual_frequency)
        if initial_guess is None:
            initial_guess = obs.attrs.get("position", (0.0, 0.0, 0.0))
        prior = np.asarray(initial_guess, dtype=float)
        if prior.shape != (3,) or not np.isfinite(prior).all():
            raise ValueError("initial_guess must contain three finite ECEF coordinates")
        coeffs = nav.attrs.get("ionospheric_corr_GPS")
        iono = None
        if not dual_frequency and apply_klobuchar is not False:
            if coeffs is not None:
                parameters = np.asarray(coeffs, dtype=float)
                if parameters.shape != (8,) or not np.isfinite(parameters).all():
                    raise ValueError("invalid GPS Klobuchar coefficients")
                iono = tuple(parameters[:4].tolist()), tuple(parameters[4:].tolist())
            elif apply_klobuchar:
                raise ValueError("navigation header has no GPS Klobuchar coefficients")
        data = gps_transmit_states(
            obs,
            nav,
            codes=codes,
            dual_frequency=dual_frequency,
            max_age_s=max_age_s,
            selection=selection,
            exclude_lnav_conflicts=exclude_lnav_conflicts,
            respect_health_updates=respect_health_updates,
        ).load()

    xyz = data.position.values
    corrected = data.corrected_range_m.values
    valid = data.valid.values
    n = data.sizes["time"]
    position = np.full((n, 3), np.nan)
    geodetic = np.full((n, 3), np.nan)
    clocks = np.full(n, np.nan)
    residuals = np.full_like(corrected, np.nan)
    used, excluded = (np.zeros_like(valid) for _ in range(2))
    angles, el = (np.full_like(corrected, np.nan) for _ in range(2))
    n_iter = np.zeros(n, dtype=np.int16)
    status = np.full(n, "insufficient_satellites", dtype="U24")
    dops = np.full((n, len(_DOP_NAMES)), np.nan)
    prior_xyz = tuple(prior)
    minimum = 5 if raim else 4
    times = data.time.values.astype("datetime64[ns]", copy=False)
    days = _mapping_days(times, vienna=False) if tropo_mapping == "niell" else None
    sow = (times - np.datetime64("1980-01-06", "ns")) / np.timedelta64(1, "s") % 604800
    for k in np.flatnonzero(valid.sum(axis=1) >= minimum):
        indices = valid[k].nonzero()[0]
        satellites = xyz[k, indices]
        pr = corrected[k, indices]
        try:
            rough = spp_solve(satellites, pr, initial_guess=prior_xyz)
            # A single code offset of one light-millisecond can put the
            # preliminary height hundreds of km above the station. Recover
            # the geometry first. Reconsider all ranges in the final fit.
            if raim and np.max(np.abs(rough["residuals"])) > 1_000:
                rough = spp_solve(
                    satellites,
                    pr,
                    initial_guess=prior_xyz,
                    raim=True,
                    sigma_pr=max(sigma_pr, 100.0),
                    p_fa=p_fa,
                    max_exclusions=max_exclusions,
                )
                if rough["raim_failed"]:
                    status[k] = "raim_failed"
                    excluded[k, indices[rough["excluded_svs"]]] = True
                    continue
            receiver = np.asarray(rough["position"])
            lla = rough["lla"]
            if not all(map(math.isfinite, lla)) or (apply_tropo and not -2000 <= lla[2] <= 20_000):
                status[k] = "invalid_coarse_fix"
                continue
            rotated = _receive_frame(satellites, receiver)
            # The coarse solve already produced geodetic coordinates.
            # Reuse them for atmospheric corrections and visibility only.
            frame = _enu_rotation(math.radians(lla[0]), math.radians(lla[1]))
            azimuth, elevation, _ = _receiver_geometry(receiver, rotated, frame)
            angles[k, indices] = azimuth
            el[k, indices] = elevation
            above = elevation >= effective_mask if effective_mask > 0 else elevation > 0
            keep = above.nonzero()[0]
            if keep.size < minimum:
                continue
            visible = elevation[keep]
            if apply_tropo:
                if days is None:
                    delay = saastamoinen(visible, lla[2])
                else:
                    delay = _niell_standard(visible, lla[0], lla[2], float(days[k]))
                # At aircraft heights pressure may fall below tan²(z)
                # even above the near-horizon cutoff.
                physical = np.isfinite(delay) & (delay > 0)
                if not physical.all():
                    keep = keep[physical]
                    if keep.size < minimum:
                        continue
                    visible, delay = visible[physical], delay[physical]
            indices = indices[keep]
            rotated = rotated[keep]
            pr = pr[keep]
            if apply_tropo:
                pr -= delay
            if iono is not None:
                pr -= _klobuchar_epoch(*iono, lla[0], lla[1], azimuth[keep], visible, float(sow[k]))
            sol = spp_solve(
                rotated,
                pr,
                initial_guess=rough["position"],
                raim=raim,
                sigma_pr=sigma_pr,
                p_fa=p_fa,
                max_exclusions=max_exclusions,
            )
        except RuntimeError:
            status[k] = "no_convergence"
            continue
        if raim:
            excluded[k, indices[sol["excluded_svs"]]] = True
            keep = np.asarray(sol["used_svs"])
            indices = indices[keep]
            rotated = rotated[keep]
        used[k, indices] = True
        residuals[k, indices] = sol["residuals"]
        n_iter[k] = sol["n_iter"]
        if sol.get("raim_failed", False):
            status[k] = "raim_failed"
            continue
        status[k] = "ok"
        position[k] = sol["position"]
        final_lla = sol["lla"]
        geodetic[k] = final_lla
        clocks[k] = sol["clock_bias"]
        # DOP uses the final position and retained satellites, including
        # any exclusions from RAIM. The visibility mask was applied above.
        frame = _enu_rotation(math.radians(final_lla[0]), math.radians(final_lla[1]))
        dops[k] = _dop_block(rotated, position[k], frame, -math.inf)

    dims = ("time", "sv")
    return xr.Dataset(
        {
            "position": (("time", "ECEF"), position, {"units": "m"}),
            "latitude_deg": ("time", geodetic[:, 0], {"units": "degrees_north"}),
            "longitude_deg": ("time", geodetic[:, 1], {"units": "degrees_east"}),
            "height_m": ("time", geodetic[:, 2], {"units": "m"}),
            "clock_bias_s": ("time", clocks, {"units": "s"}),
            "n_used": ("time", used.sum(axis=1)),
            "n_iter": ("time", n_iter),
            "status": ("time", status),
            "used": (dims, used),
            "excluded": (dims, excluded),
            "azimuth_deg": (dims, angles, {"units": "degrees"}),
            "elevation_deg": (dims, el, {"units": "degrees"}),
            "residual_m": (dims, residuals, {"units": "m"}),
            **{key: ("time", dops[:, i]) for i, key in enumerate(_DOP_NAMES)},
        },
        coords=data.coords,
        attrs={
            **data.attrs,
            "elevation_mask_deg": float(elevation_mask_deg),
            "effective_elevation_mask_deg": float(effective_mask),
            "klobuchar": int(iono is not None),
            "saastamoinen": int(apply_tropo),
            "tropo_mapping": tropo_mapping if apply_tropo else "none",
            "raim": int(raim),
        },
    )
