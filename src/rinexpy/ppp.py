"""Single-receiver Precise Point Positioning (PPP) driver.

This module is the roadmap-named entry point for cm-level static PPP:

    rinexpy.ppp.ppp_solve(obs, sp3, clk, ...)

It composes the existing building blocks:

- :func:`rinexpy.interp.interpolate_sp3` for precise satellite positions.
- :func:`rinexpy.clk.interpolate_clocks` for precise satellite clocks.
- :func:`rinexpy.geodesy.saastamoinen` for the wet+dry tropospheric
  slant delay.
- :class:`rinexpy.kalman.StaticPPPFilter` (a.k.a. ``GNSSFilter``) as
  the per-epoch sequential filter.

For each obs epoch, the driver:

1. Interpolates SP3 positions and CLK clocks to the epoch's timestamp.
2. Forms the dual-frequency iono-free code and phase combinations.
3. Computes per-SV slant tropospheric delay (Saastamoinen).
4. Feeds the iono-free observations to :meth:`StaticPPPFilter.update`.

The output is the final converged static position estimate plus a
per-epoch trace of position / clock bias values.

The default chooses a stable L1/L2 code and carrier combination per GPS
satellite, using joint measurement coverage. Pass
``obs_codes=("C1C", "C2W", "L1C", "L2W")`` to force one combination.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any, Literal

import numpy as np
import xarray as xr

from . import _native
from ._pressure import station_pressure
from ._signals import SignalPair, phase_arcs, select_signals, signal_values, validated_slip_masks
from .antex import _prepare_pcv, receiver_offset_enu
from .clk import interpolate_clocks
from .dcb import BiasIndex
from .geodesy import (
    _enu_rotation,
    _mapping_days,
    _receiver_geometry,
    _troposphere_mask,
    _zenith_hydrostatic_delay,
    ecef_to_lla,
    niell_mapping,
    phase_wind_up_correction,
    saastamoinen,
    standard_atmosphere,
    vmf1,
)
from .gpstime import GPS_EPOCH, _require_gps_time, gps_seconds_to_datetime, gpst_to_utc
from .gpt2w import askne_nordius_zwd, gpt2w, precipitable_water_vapor
from .interp import interpolate_sp3
from .kalman import StaticPPPFilter
from .kalman_ztd import StaticPPPFilterZTD
from .multifreq import F1, F2, LAMBDA_L1, LAMBDA_L2
from .otl import ocean_tide_loading_ecef
from .positioning import _OMEGA_EARTH, spp_solve
from .satellite_antenna import _nominal_sat_body_axes, _satellite_grid, _SatelliteGrid
from .sp3 import _xyz_order
from .tides import (
    ocean_pole_tide_displacement,
    pole_tide_displacement,
    solid_earth_tides,
    sun_position_ecef,
)

log = logging.getLogger(__name__)

_C = 299_792_458.0
_ALPHA_IF = F1**2 / (F1**2 - F2**2)
_BETA_IF = F2**2 / (F1**2 - F2**2)
# Both phases accrue the same wind-up in cycles. Applying each wavelength
# before the ionosphere-free combination gives c / (f1 + f2).
_WIND_UP_M_PER_CYCLE = _ALPHA_IF * LAMBDA_L1 - _BETA_IF * LAMBDA_L2

_Codes = tuple[str, str, str, str]


def _gps_signals(
    obs: xr.Dataset, requested: _Codes | None
) -> tuple[list[SignalPair], dict[str, _Codes]]:
    """Keep one code/phase choice per GPS satellite for the entire solution."""
    if requested is not None:
        if len(requested) != 4 or not all(key in obs.data_vars for key in requested):
            raise ValueError("obs_codes must identify four available code and phase variables")
        # A wrong wavelength can give a plausible-looking solution many
        # kilometres away. Keep custom array aliases, but validate names
        # with a RINEX measurement prefix (including indicator columns).
        expected = (r"C1[A-Z]?|P1", r"C2[A-Z]?|P2", r"L1[A-Z]?", r"L2[A-Z]?")
        for key, role in zip(requested, expected, strict=True):
            if re.fullmatch(r"[CLDSPXI][0-9][A-Z]?(?:lli|ssi)?", key) and not re.fullmatch(
                role, key
            ):
                raise ValueError(
                    "obs_codes must be GPS L1 code, L2 code, L1 phase, L2 phase in order"
                )
            systems = obs[key].attrs.get("systems")
            if systems and "G" not in systems:
                raise ValueError(f"obs_codes variable {key} is not declared for GPS")
        if len(set(requested)) != 4:
            raise ValueError("obs_codes must identify four distinct variables")
        p1, p2, l1, l2 = requested
        pairs = [SignalPair(str(sv), l1, l2, p1, p2, F1, F2) for sv in obs.sv.values]
    else:
        pairs = select_signals(obs, bands=(1, 2), require_code=True, allow_partial=True)
    choices: dict[str, _Codes] = {}
    for pair in pairs:
        if pair.p1 and pair.p2 and pair.l1 and pair.l2:
            choices[pair.sv] = (pair.p1, pair.p2, pair.l1, pair.l2)
    if not choices:
        raise ValueError("No usable L1/L2 obs-code quadruple in the dataset, supply obs_codes")
    return pairs, choices


def _iono_free_code(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return _ALPHA_IF * p1 - _BETA_IF * p2


def _combine_bands(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Consume private range matrices and pack contiguous ionosphere-free epochs."""
    first *= _ALPHA_IF
    second *= _BETA_IF
    return np.subtract(first, second, order="C")


def _combined_receiver_pcv(antenna: dict[str, Any]) -> dict[str, Any] | None:
    """Combine L1/L2 patterns before interpolation when their grids coincide.

    Both the bilinear interpolation and the ionosphere-free combination
    are linear in the pattern. Never assume shared axes in custom entries.
    """
    freqs = antenna.get("frequencies", {})
    first = freqs.get("G01")
    second = freqs.get("G02")
    if not first or not second:
        return None
    common = {}
    for key in ("zenith_deg", "azimuth_deg"):
        if not np.array_equal(first.get(key), second.get(key)):
            return None
        if key in first:
            common[key] = first[key]
    for key in ("noazi", "pcv"):
        a, b = first.get(key), second.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None or np.shape(a) != np.shape(b):
            return None
        common[key] = _iono_free_code(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return {"frequencies": {"IF": common}}


def _receiver_variations(
    antenna: dict[str, Any],
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Prepare the receiver PCV lookup for all epochs in one session."""
    combined = _combined_receiver_pcv(antenna)
    if combined is not None:
        return _prepare_pcv(combined, "IF")
    first = _prepare_pcv(antenna, "G01")
    second = _prepare_pcv(antenna, "G02")
    return lambda az, el: _iono_free_code(first(az, el), second(az, el))


_PRODUCT_BLOCK = 1024
_EMPTY_DELAY = np.empty(0)
_EMPTY_TRACKING = np.empty(0, dtype=bool)
_EMPTY_INDEX = np.empty(0, dtype=np.int32)
_EMPTY_TABLE = np.empty((0, 0))


def _antenna_effects(
    position: np.ndarray,
    station: np.ndarray,
    sun: np.ndarray,
    grid: _SatelliteGrid | None,
    k: int,
    axes: tuple[np.ndarray, np.ndarray] | None,
    previous: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return phase centres, nadir variations and additive wind-up cycles.

    Omitted corrections return empty vectors. The same body frame is used
    for the antenna eccentricity and circular polarization.
    """
    if _native.ppp_antenna_effects is not None:
        return _native.ppp_antenna_effects(
            position,
            station,
            sun,
            axes[0] if axes else _EMPTY_DELAY,
            axes[1] if axes else _EMPTY_DELAY,
            previous if axes else _EMPTY_DELAY,
            grid.indices[k] if grid else _EMPTY_INDEX,
            grid.pco if grid else _EMPTY_TABLE,
            grid.nadir if grid else _EMPTY_DELAY,
            grid.pcv if grid else _EMPTY_TABLE,
        )
    sx, sy = _nominal_sat_body_axes(position, sun)
    target = position
    pcv = cycles = _EMPTY_DELAY
    if grid is not None:
        offset, pcv, _ = grid.evaluate(grid.indices[k], position, station, sx, sy)
        target = target + offset
    if axes is not None:
        cycles = np.asarray(
            phase_wind_up_correction(sx, sy, *axes, target - station, previous_cycles=previous)
        )
    return target, pcv, cycles


def _transmit_positions(
    rx: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    *,
    measured_delay_s: np.ndarray | None = None,
    receiver_clock_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Move each orbit back by its own flight time and rotate to receive ECEF.

    An OBS timestamp is in the receiver's clock. Orbit motion between
    that label and emission includes receiver bias. Rotation of the Earth
    between emission and physical reception depends on flight time alone.
    Use a robust common clock for links without a usable code pair.
    Return satellite coordinates in m and the eccentricity correction to
    the GPS clock in seconds.
    """
    if _native.ppp_transmit_positions is not None:
        return _native.ppp_transmit_positions(
            rx,
            position,
            velocity,
            acceleration,
            _EMPTY_DELAY if measured_delay_s is None else measured_delay_s,
            receiver_clock_s,
        )
    corrected = position
    for step in range(3):
        dt = np.linalg.norm(corrected - rx, axis=1) / _C
        if step == 1 and measured_delay_s is not None:
            # ESA Navipedia, Emission Time Computation, eq. (4). Remove
            # geometric flight after the first motion and rotation update.
            # A single bad range must not move all satellite coordinates.
            offsets = measured_delay_s - dt
            valid = np.isfinite(offsets) & (np.abs(offsets) < 0.5)
            if valid.any():
                receiver_clock_s = float(np.median(offsets[valid]))
        if step == 0 and measured_delay_s is not None:
            # Starting from measured emission times also works at a
            # receiver clock reset, when the old filter clock is stale.
            valid = np.abs(measured_delay_s - dt) < 0.5
            delta = np.where(valid, measured_delay_s, dt + receiver_clock_s)[:, None]
        else:
            delta = (dt + receiver_clock_s)[:, None]
        transmit = position - delta * (velocity - 0.5 * delta * acceleration)
        angle = _OMEGA_EARTH * dt
        c, s = np.cos(angle), np.sin(angle)
        x, y, z = transmit.T
        corrected = np.column_stack((c * x + s * y, c * y - s * x, z))
    # The Earth's spin term vanishes in the dot product. Both vectors
    # must refer to the same instant and frame, prior to the above rotation.
    relativity = (-2.0 / _C**2) * np.einsum("ij,ij->i", transmit, velocity - delta * acceleration)
    return corrected, relativity


def _measured_delay(
    ranges: np.ndarray,
    clocks: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    relativity: bool,
) -> np.ndarray:
    """Estimate time from transmission to the receiver's biased observation tag."""
    # Code links OBS time to satellite time. Apply the satellite clock
    # sign before estimating the receiver bias.
    delay = ranges / _C + clocks
    if relativity:
        delay -= (2 / _C**2) * np.einsum("...j,...j->...", positions, velocities)
    return delay


def _aligned_products(
    sp3: xr.Dataset,
    clk: xr.Dataset | None,
    times: np.ndarray,
    labels: list[str],
    scale: float,
    ssr: Any | None,
    max_clock_gap: float | None,
    max_orbit_gap: float | None,
    *,
    receiver: StaticPPPFilter | StaticPPPFilterZTD,
    light_time: bool,
    relativity: bool,
    ranges: np.ndarray | None = None,
) -> Iterator[tuple[int, datetime, np.ndarray, np.ndarray]]:
    """Align product columns once, then interpolate in bounded time blocks."""
    t = sp3["time"].values
    selected = np.flatnonzero((times >= t[0]) & (times <= t[-1]))
    orbit = sp3[["position"]].reindex(sv=labels)
    # A zero position is SP3's missing-record marker. Mask it before
    # interpolation so it cannot drag neighbouring orbits toward Earth.
    xyz = orbit.position.transpose("time", "sv", "ECEF").values * scale
    xyz[(xyz == 0).all(axis=2)] = np.nan
    orbit["position"] = (("time", "sv", "ECEF"), xyz, {"units": "m"})
    for start in range(0, selected.size, _PRODUCT_BLOCK):
        indices = selected[start : start + _PRODUCT_BLOCK]
        epochs = times[indices]
        pos = interpolate_sp3(
            orbit, epochs, extrapolate=False, max_gap=max_orbit_gap
        ).position.values
        if clk is None:
            clocks = np.full(pos.shape[:2], np.nan)
        else:
            clocks = interpolate_clocks(clk, epochs, svs=labels, max_gap=max_clock_gap).values

        if ssr is not None or light_time or relativity:
            # Three orbit evaluations per epoch for *all* satellites,
            # instead of repeatedly interpolating every satellite per SV.
            # Prefer a backwards stencil as signal emission precedes arrival.
            # With one to two seconds of data, a full second need not
            # fit on either side. Halve the stencil for these short arcs.
            step_ms = 250 if t[-1] - t[0] < np.timedelta64(2, "s") else 500
            room = np.timedelta64(2 * step_ms, "ms")
            direction = np.where(epochs - room >= t[0], -1, 1)
            step = (direction * step_ms).astype("timedelta64[ms]")
            half = interpolate_sp3(
                orbit, epochs + step, extrapolate=False, max_gap=max_orbit_gap
            ).position.values
            full = interpolate_sp3(
                orbit, epochs + 2 * step, extrapolate=False, max_gap=max_orbit_gap
            ).position.values
            velocity = (4 * (half - pos) - (full - pos)) * direction[:, None, None]
            velocity *= 500 / step_ms
            acceleration = (1000 / step_ms) ** 2 * ((full - half) - (half - pos))

        # SSR may change the clocks and orbits on each step. Otherwise
        # the initial flight time estimate is independent of the filter
        # state and can be computed for this entire interpolation block.
        delays = None
        if light_time and ranges is not None and ssr is None:
            delays = _measured_delay(ranges[indices], clocks, pos, velocity, relativity)
        dates = epochs.astype("datetime64[us]").tolist()
        for i, k in enumerate(indices.tolist()):
            epoch = dates[i]
            if ssr is not None:
                sow = _epoch_seconds_of_week(epoch)
                for j, sv in enumerate(labels):
                    if not np.isfinite(pos[i, j]).all():
                        continue
                    if ssr.has_clock(sv):
                        clocks[i, j] += ssr.clock_correction_s(sv, sow)
                    pos[i, j] -= ssr.orbit_correction_ecef(sv, pos[i, j], velocity[i, j], sow)
            coordinates = pos[i]
            if light_time:
                delay = None if delays is None else delays[i]
                if ssr is not None and ranges is not None:
                    delay = _measured_delay(
                        ranges[k], clocks[i], coordinates, velocity[i], relativity
                    )
                coordinates, rel = _transmit_positions(
                    receiver.x[:3],
                    coordinates,
                    velocity[i],
                    acceleration[i],
                    measured_delay_s=delay,
                    receiver_clock_s=receiver.clock_bias_s,
                )
                if relativity:
                    clocks[i] += rel
            elif relativity:
                clocks[i] -= (2 / _C**2) * np.einsum("ij,ij->i", coordinates, velocity[i])
            yield k, epoch, coordinates, clocks[i]


def _station_height(height_m: float) -> bool:
    """Conservative guard for the ground receiver atmosphere and tide models."""
    return -2000.0 <= height_m <= 20000.0


def _coarse_position(
    products: Iterator[tuple[int, datetime, np.ndarray, np.ndarray]],
    code1: np.ndarray,
    code2: np.ndarray,
    *,
    screen_gross_errors: bool = True,
    require_station: bool = False,
    prior: tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """Validate a prior or bootstrap from independent dual-code geometry."""
    for k, _, xyz, clocks in products:
        p1, p2 = code1[k], code2[k]
        keep = (
            np.isfinite(xyz).all(axis=1)
            & np.isfinite(clocks)
            & np.isfinite(p1)
            & (p1 > 0)
            & np.isfinite(p2)
            & (p2 > 0)
        )
        if keep.sum() < (4 if prior is None else 6):
            continue
        ranges = _iono_free_code(p1[keep], p2[keep]) + _C * clocks[keep]
        if prior is not None:
            # Keep a plausible prior unless redundant observations
            # disagree as a group. A lone false lock should never force
            # a restart. Allow for signal motion in the coarse geometry.
            offsets = ranges - np.linalg.norm(xyz[keep] - prior, axis=1)
            gross = np.abs(offsets - np.median(offsets)) > 1000
            if 2 * np.count_nonzero(gross) < len(ranges):
                return prior
        try:
            result = spp_solve(xyz[keep], ranges, max_iter=20)
            # Before applying signal motion the fit can miss by hundreds
            # of metres. A multi-km inconsistency is unsafe as a seed.
            if screen_gross_errors and np.max(np.abs(result["residuals"])) > 1000:
                if len(ranges) < 6:
                    continue
                result = spp_solve(xyz[keep], ranges, max_iter=20, raim=True, sigma_pr=100.0)
                if result["raim_failed"]:
                    continue
        except RuntimeError:
            continue
        guess = result["position"]
        if not np.isfinite(guess).all():
            continue
        if require_station and not _station_height(result["lla"][2]):
            continue
        # A rank-deficient least-squares fit can "converge" along the
        # supported directions even though the position is indeterminate.
        los = xyz[keep] - guess
        distance = np.linalg.norm(los, axis=1)
        if (distance <= 0).any():
            continue
        design = np.column_stack((los / distance[:, None], np.ones(distance.size)))
        if np.linalg.matrix_rank(design) == 4:
            return guess
    if prior is not None:
        return prior
    raise ValueError(
        "initial position requires at least four independent GPS code pairs with clocks and orbits"
        + (" giving a plausible station height" if require_station else "")
    )


def _prefit(
    receiver: np.ndarray,
    orbit: np.ndarray,
    target: np.ndarray,
    elevation: np.ndarray,
    min_elevation: float,
    clocks: np.ndarray,
    tropo: np.ndarray,
    wet: np.ndarray,
    zwd: float,
    code: np.ndarray,
    phase: np.ndarray,
    ambiguities: np.ndarray,
    tracking: np.ndarray,
    start: np.ndarray,
    prior: float,
) -> tuple[np.ndarray, float, float, float]:
    """Mask one epoch and estimate clocks before the measurement update.

    Return four rows in metres (code, phase, code clock, phase clock),
    the bounds of the continuing phase clocks and the largest code clock
    change. All outlier decisions remain in the shared caller.
    """
    if _native.ppp_prefit is not None:
        return _native.ppp_prefit(
            receiver,
            orbit,
            target,
            elevation,
            min_elevation,
            clocks,
            tropo,
            wet,
            zwd,
            code,
            phase,
            ambiguities,
            tracking,
            start,
            prior,
        )
    masked = (
        ~np.isfinite(elevation)
        | (elevation < min_elevation)
        | ~np.isfinite(clocks)
        | ~np.isfinite(tropo)
        | ~np.isfinite(orbit).all(axis=1)
        | (orbit == 0).all(axis=1)
    )
    rows = np.empty((4, code.size))
    rows[0], rows[1] = code, phase
    rows[:2, masked] = np.nan
    # Test the raw orbit marker above but use the corrected phase centre
    # and station displacement when computing this geometric range.
    rho = np.linalg.norm(target - receiver, axis=1)
    correction = _C * clocks - rho - tropo
    if wet.size:
        correction -= np.where(masked, 0.0, wet) * zwd
    rows[2] = rows[0] + correction
    if tracking.size:
        rows[3] = rows[1] + correction - ambiguities
        rows[3, ~tracking | start] = np.nan
    else:
        rows[3].fill(np.nan)
    low = np.fmin.reduce(rows[3], initial=np.inf)
    high = np.fmax.reduce(rows[3], initial=-np.inf)
    change = np.fmax.reduce(np.abs(rows[2] - prior), initial=0.0)
    return rows, low, high, change


def _clock_consensus(values: np.ndarray, limit: float) -> float | None:
    """A common clock requires agreement on at least two independent links."""
    samples = values[np.isfinite(values)]
    if samples.size < 2:
        return None
    if samples.size == 2 and abs(samples[0] - samples[1]) > limit:
        return None
    center = np.median(samples)
    inliers = samples[np.abs(samples - center) <= limit]
    if inliers.size * 2 <= samples.size:
        return None
    return float(center if inliers.size == samples.size else np.median(inliers))


def _screen_clock_step(
    code_clock: np.ndarray, phase_clock: np.ndarray, prior: float, limit: float
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Separate receiver clock steps from code blunders and carrier breaks.

    Continuous, ambiguity-corrected phase supplies an independent reference
    when code is sparse. Count each satellite once in the mixed fallback.
    A single link cannot establish a clock step.
    """
    center = _clock_consensus(code_clock, limit)
    if center is None:
        center = _clock_consensus(phase_clock, limit)
    if center is None:
        center = _clock_consensus(np.where(np.isfinite(code_clock), code_clock, phase_clock), limit)
    if center is None:
        center = prior
    bad_code = np.abs(code_clock - center) > limit
    restart = np.abs(phase_clock - center) > limit
    return bad_code, restart, center if abs(center - prior) > limit else None


def ppp_solve(
    obs: xr.Dataset,
    sp3: xr.Dataset,
    clk: xr.Dataset | None = None,
    *,
    initial_position_ecef: tuple[float, float, float] | None = None,
    obs_codes: tuple[str, str, str, str] | None = None,
    sigma_code: float = 1.0,
    sigma_phase: float = 0.005,
    elevation_mask_deg: float = 7.0,
    max_epochs: int | None = None,
    max_clock_gap: float | None = None,
    max_orbit_gap: float | None = None,
    max_phase_gap: float | None = None,
    max_code_residual_m: float | None = 1000.0,
    max_phase_residual_m: float | None = 0.25,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
    apply_light_time: bool | None = None,
    apply_relativity: bool | None = None,
    apply_tropo: bool = True,
    estimate_zwd: bool = False,
    sigma_zwd_rate_m_per_sqrt_hr: float = 0.01,
    pressure_hpa: float | xr.Dataset | xr.DataArray | None = None,
    max_pressure_gap: float | None = None,
    antenna: dict[str, Any] | None = None,
    apply_marker_offset: bool = False,
    gpt2w_grid: dict[str, Any] | None = None,
    gpt2w_wet_model: Literal["saastamoinen", "askne_nordius"] = "saastamoinen",
    dcb_records: list[dict[str, Any]] | BiasIndex | None = None,
    station_id: str = "",
    apply_wind_up: bool = False,
    apply_solid_tides: bool = False,
    ocean_loading: dict[str, Any] | None = None,
    ocean_constituents: int = 11,
    pole_eop: xr.Dataset | None = None,
    ocean_pole_grid: xr.DataArray | None = None,
    pole_convention: str = "2018",
    satellite_antennas: Iterable[dict[str, Any]] | None = None,
    ssr: Any | None = None,
) -> dict[str, Any]:
    """Static-receiver PPP driver.

    Parameters
    ----------
    obs:
        RINEX-3 OBS xarray Dataset (as returned by
        :func:`rinexpy.rinexobs3`). Must contain ``time``, ``sv``, and
        at least one ``(code-L1, code-L2, phase-L1, phase-L2)``
        quadruple of GPS observation variables.
    sp3:
        SP3 dataset spanning the observation epochs. The loader marks
        coordinates in kilometres. For compatibility, unlabelled custom
        datasets are assumed to supply metres.
    clk:
        CLK dataset spanning the observation epochs. With SSR, supply
        the matching broadcast clock here or in the broadcast orbit
        grid's ``clock`` variable. SSR messages contain differences only.
    initial_position_ecef:
        Receiver position prior (m). Defaults to the observation header.
        With a missing or all-zero prior, initialize from an epoch with
        four independent clock-corrected dual-code observations. With a
        ground receiver model (troposphere or tides), use the same
        fallback for heights outside -2 to 20 km or if the initial
        redundant code measurements strongly contradict the prior. The
        consistency check needs six codes within the first 16 epochs and
        allows 1 km scatter for unmodelled motion. The height bounds guard
        against invalid inputs. They do not describe model accuracy.
        The result's ``initial_position_source`` reports ``header``,
        ``provided`` or ``code`` as appropriate.
    obs_codes:
        ``(code1, code2, phase1, phase2)`` to force on every GPS satellite.
        The default maximizes simultaneous L1/L2 phase and code coverage
        separately per satellite in the selected epochs. Where the four
        signals are declared but never complete, the filter can still
        use code-only or phase-only pairs. Matching tracking modes are
        preferred on ties. Both 2- and 3-character codes work.
        Custom aliases must represent GPS L1 and L2 code in metres and
        GPS L1 and L2 phase in cycles, respectively.
    sigma_code, sigma_phase:
        Iono-free code and phase 1-sigma measurement noise (m). Defaults
        1.0 m and 5 mm.
    elevation_mask_deg:
        Minimum elevation for an SV to be used. SVs below this are
        masked out per epoch. Default 7 degrees. With tropospheric
        modelling, nonnegative masks have an effective minimum of
        3 degrees. Near-horizon slant delay estimates are unreliable
        and can cause apparent clock or carrier jumps. Negative masks
        bypass the minimum for synthetic geometry and are unsuitable
        for atmospheric corrections on real observations.
    max_epochs:
        Cap on number of obs epochs to process (debugging knob).
        Default None (= every epoch).
    max_clock_gap, max_orbit_gap:
        Reject interpolation across clock or orbit gaps exceeding these
        limits in seconds. Exact samples are retained. Default unlimited.
    max_phase_gap:
        Maximum permitted time between carrier updates in seconds. Defaults
        to 1.5 times the median positive sample spacing. A missing phase,
        a receiver power failure or bit 0 of either phase lock indicator
        also resets the affected ambiguity. Read with ``useindicators=True``
        to include the lock indicators. Observations flagged with
        unresolved half cycles are omitted. Zero code and phase values
        are treated as missing, as permitted by RINEX.
    max_code_residual_m:
        Gross-error screen in metres. Compare clock estimates from
        corrected code with the median across visible satellites. After
        initialization, use continuous carrier tracks as a fallback when
        fewer than two codes agree. A common step larger than this limit
        resets the clock when supported by a strict majority of at least
        two satellites. Without agreement use the previous filter clock.
        At startup, skip an epoch with conflicting codes and no majority.
        Outlying code rejects both measurements. Inconsistent carrier
        measurements start new ambiguities and retain usable code.
        The 1000 m default targets gross acquisition errors. Set to None
        to disable both residual screens, including the loose initial
        position check. LLI, gap and explicit slip flags still apply.
    max_phase_residual_m:
        Maximum difference in metres between a continuing carrier's
        ambiguity-corrected clock and the median across tracked carriers.
        Larger differences start a new ambiguity while preserving code.
        With conflicting estimates and no majority, restart all competing
        tracks. A single continuous carrier cannot detect a discrepancy.
        The default 0.25 m is below the ionosphere-free effect of one
        cycle on either GPS band alone. Smaller or common slips can pass.
        This complements the lock flags and explicit slip detector.
        Set to None to keep only the coarser code and clock step check.
    slip_masks:
        Optional additional cycle-slip flags keyed by satellite, with
        one Boolean per input epoch, before any ``max_epochs`` limit.
        A true flag starts a new ambiguity for this satellite while
        retaining usable code. Receiver flags and gap checks still apply.
        For example, use ``qc.detect_slips(obs, bands=(1, 2), adaptive=True,
        as_mask=True)["slips_by_sv"]`` after checking the chosen signals
        and detector thresholds. Non-GPS entries are ignored.
    apply_light_time, apply_relativity:
        Correct satellite motion and Earth rotation during signal flight,
        and add the GPS orbit eccentricity term to satellite clock biases.
        Each defaults on for products tagged ``rinextype="sp3"`` by
        :func:`rinexpy.load_sp3` and off for untagged custom arrays.
        Disable corrections already applied to a product. These options
        need an orbit spanning at least one second. Satellite clock biases
        are interpolated at reception time. The light-time calculation uses
        the median receiver offset from dual-frequency code and geometry
        at each epoch, falling back to the last filter clock without codes.
        Outlying offsets of half a second or more are ignored.
    apply_tropo:
        Apply troposphere corrections. The default uses the
        Saastamoinen slant model. Seasonal Niell and VMF1 mapping
        functions use the fractional observation day in GPS time.
    estimate_zwd:
        Estimate a time-varying zenith wet delay jointly with the
        station coordinates. Requires ``apply_tropo=True`` and uses
        the Niell dry and wet mapping functions, or VMF1 with a supplied
        GPT2w grid. The hydrostatic delay uses supplied station pressure,
        GPT2w or a standard atmosphere, in that order. Height is approximated by the
        ellipsoidal height. Pressure errors can bias the estimated
        wet component.
    sigma_zwd_rate_m_per_sqrt_hr:
        Random walk of the estimated wet delay in metres per square
        root hour. Zero holds a single delay over the session.
    pressure_hpa:
        Optional measured pressure at the receiver for ``estimate_zwd=True``.
        Pass a scalar in hPa, a :func:`rinexpy.load_met` Dataset with
        ``PR``, or a time-indexed DataArray in hPa or mbar. Dataset
        identifiers are checked against the receiver when available.
        Times are GPS calendar readings unless tagged UTC. Values outside
        (0, 2000] hPa, including failed sensors reporting zero, are treated
        as missing in a series. Supply station-level pressure. A sea-level
        pressure must first be reduced to the site. Sensor heights in MET
        files can be ambiguous and are never applied automatically.
    max_pressure_gap:
        Maximum span in seconds for linear pressure interpolation. Defaults
        to three median reporting intervals. At either end a pressure is
        held for at most one reporting interval or this limit, whichever
        is shorter. Use zero for exact samples only. Insufficient coverage
        raises ValueError to avoid changing the pressure model mid-session.
    antenna:
        Optional ANTEX antenna entry (e.g. from
        :func:`rinexpy.antex.find_antenna`). When supplied, per-SV PCV
        corrections are subtracted from L1 / L2 code and phase before
        the iono-free combination.
    apply_marker_offset:
        Estimate coordinates at the station monument. Requires surveyed
        antenna height, east and north offsets in the RINEX header. If
        ``antenna`` is supplied, include its north-aligned GPS L1/L2
        phase centre offsets. With no calibration only the survey is
        applied. Defaults to False to preserve existing PCV-only usage.
    gpt2w_grid:
        Optional GPT2w grid (from :func:`rinexpy.load_gpt2w_grid`). When
        supplied, the tropospheric slant delay uses VMF1 mapping and
        GPT2w pressure for the hydrostatic component.
    gpt2w_wet_model:
        For a modelled wet component, ``"saastamoinen"`` (default) uses
        local temperature and vapour pressure. Choose ``"askne_nordius"``
        for the TU Wien climatological wet delay based on the column
        temperature and vapour decrease factor. The latter requires
        ``gpt2w_grid``, ``apply_tropo=True`` and ``estimate_zwd=False``.
    dcb_records:
        Optional list of Bias-SINEX records or a reusable
        :class:`rinexpy.BiasIndex` in GPS time. Satellite OSB and optional
        station OSB are subtracted from L1 and L2 pseudoranges before the
        ionosphere-free combination. Missing biases contribute zero.
        Check that the bias and clock products have compatible datums.
    station_id:
        4-character station code used for receiver-DCB lookup. Empty
        means satellite-only DCB.
    apply_wind_up:
        Correct carrier rotation across each tracking arc using the
        Wu et al. (1993) dipoles. Assumes GPS observation times, a
        level north-aligned receiver and nominal satellite yaw.
        Defaults to False. Eclipse and turn manoeuvres require a more
        detailed attitude model.
    apply_solid_tides:
        Estimate the tide-free position by modelling the solid-Earth
        motion of a fixed station. UTC instants are derived from the
        observed GPS labels. The shift uses the initial station estimate
        and :func:`rinexpy.solid_earth_tides`. It excludes ocean loading
        and pole tides. Each trace row records the modelled displacement
        in ``solid_tide_ecef_m``. Default False.
    ocean_loading:
        Optional BLQ entry for this receiver from ``read_blq(path)[site]``.
        Model the ocean load on the station independently of the solid
        Earth tide. Match the loading reference frame to the orbit products.
        Trace rows include the displacement vector in ``ocean_tide_ecef_m``.
    ocean_constituents:
        Use 11 direct constituents or 342 with the optional ocean extra.
        The latter requires GPS-era UTC times.
    pole_eop:
        UTC polar motion series from :func:`rinexpy.load_eop`. When
        supplied, add the solid pole tide, recorded as ``pole_tide_ecef_m``.
        This option affects station displacement only.
    ocean_pole_grid:
        Optional :func:`rinexpy.load_ocean_pole_grid` table. Requires
        ``pole_eop``. Adds the corresponding ocean pole load, recorded
        as ``ocean_pole_ecef_m``, separately from periodic BLQ loading.
    pole_convention:
        Match the reference solution with the ``"2018"`` secular pole
        (PPP default) or the older ``"2010"`` mean pole.
    satellite_antennas:
        Optional ANTEX entries from ``load_antex`` for the same reference
        frame as the precise centre-of-mass orbits and clocks. Apply GPS
        L1/L2 phase centre offsets and NOAZI nadir variations using the
        same nominal yaw as the wind-up model. Uncalibrated links are
        excluded, and a wholly missing calibration raises ValueError.
        Do not apply to broadcast or phase-centre orbits.
    ssr:
        Optional :class:`rinexpy.ssr.SSRCorrections` (or any object with
        the same ``orbit_correction_ecef``, ``clock_correction_s``,
        ``code_bias_m`` methods). Supply broadcast orbits and clocks for
        the issue of data to which these corrections refer. Do not stack
        SSR orbit or clock corrections on precise products. Check their
        reference point and validity at each observation. A single SSR
        snapshot is suitable only within its validity interval.

    Returns
    -------
    dict
        ``{"position": (x, y, z) ECEF in m, "lla": (lat, lon, alt),
        "clock_bias_s": float, "position_sigma_m": (sx, sy, sz),
        "n_epochs": int, "trace": list[dict], "obs_codes": tuple,
        "obs_codes_by_sv": dict, "filter": StaticPPPFilter | StaticPPPFilterZTD}``.
        ``obs_codes`` reports the first selected tuple for compatibility.
        ``elevation_mask_deg`` and ``effective_elevation_mask_deg``
        record the requested and applied elevation cutoffs.
        Consult ``obs_codes_by_sv`` for the exact per-satellite choices. Each entry
        of ``trace`` contains ``epoch``, ``position``, ``clock_bias_s`` and
        ``n_used`` (satellites contributing measurements), plus
        ``ambiguity_resets`` listing interrupted tracks and ``code_outliers``
        listing links rejected by the gross-error screen. ``phase_outliers``
        lists the tracks restarted by the carrier residual check. ``clock_reset``
        is true when a common step reinitialized the filter clock.
        Epochs without usable measurements are omitted. Use
        ``observation_index`` to find the original row on the OBS time
        axis. The GPS ``epoch`` is a Python datetime truncated to
        microseconds. Add ``epoch_residual_ps`` (0 to 999999 picoseconds)
        for its exact observation label. Prediction intervals include
        RINEX 4.02 picoseconds. Orbit and clock interpolation uses the
        nanosecond grid of the input time coordinate.

        With ``estimate_zwd=True``, the final result and each trace
        entry include ``zhd_m``, ``zwd_m``, ``ztd_m`` (hydrostatic, wet
        and total zenith delay) and ``zwd_sigma_m`` (formal wet delay
        standard deviation), all in metres. If measured pressures are
        supplied, ``pressure_hpa`` records the value used. With a GPT2w grid, both
        also include ``weighted_mean_temperature_k`` and ``pwv_mm``,
        the precipitable water inferred from the estimated wet delay
        and the modelled atmospheric column temperature. Early epochs
        may be biased while the filter converges. Negative wet delays
        or invalid temperatures give NaN for ``pwv_mm``. For field work,
        check pressure and temperature against local meteorology.

    Raises
    ------
    ValueError
        If no valid observation-code quadruple is available in ``obs``,
        if the SP3 / CLK time ranges do not overlap the obs window,
        if products have duplicate satellite labels or an explicit
        non-GPS time system, if no initial position can be determined,
        or if the solution diverges. The static solver rejects nonfinite
        estimates and excursions beyond 100 km from the initial estimate.
        Untagged times are assumed to be GPS time.
    """
    if gpt2w_wet_model not in ("saastamoinen", "askne_nordius"):
        raise ValueError("gpt2w_wet_model must be 'saastamoinen' or 'askne_nordius'")
    if gpt2w_wet_model == "askne_nordius" and (
        gpt2w_grid is None or not apply_tropo or estimate_zwd
    ):
        raise ValueError(
            "askne_nordius requires gpt2w_grid, apply_tropo=True and estimate_zwd=False"
        )
    if max_code_residual_m is not None and (
        not np.isfinite(max_code_residual_m) or max_code_residual_m <= 0
    ):
        raise ValueError("max_code_residual_m must be positive and finite or None")
    if max_phase_residual_m is not None and (
        not np.isfinite(max_phase_residual_m) or max_phase_residual_m <= 0
    ):
        raise ValueError("max_phase_residual_m must be positive and finite or None")
    if not np.isfinite(elevation_mask_deg) or not -90 <= elevation_mask_deg <= 90:
        raise ValueError("elevation_mask_deg must be finite and between -90 and 90 degrees")
    effective_mask = _troposphere_mask(elevation_mask_deg, apply_tropo)
    kind = str(sp3.attrs.get("orbit_type", "")).strip().upper()
    if satellite_antennas is not None and (ssr is not None or kind == "BCT"):
        raise ValueError("satellite_antennas requires precise centre-of-mass orbits")
    if ssr is not None:
        if kind and kind != "BCT":
            raise ValueError("SSR requires a matching broadcast orbit, not a precise SP3 product")
        if clk is None and "clock" in sp3:
            clock = sp3["clock"]
            if clock.attrs.get("units") == "us":
                clock = clock.where(abs(clock) < 999999.999999)
            clk = clock.to_dataset(name="bias")
    if clk is None:
        raise ValueError("PPP requires CLK or matching broadcast clock values with SSR")
    for name, product in (("OBS", obs), ("SP3", sp3), ("CLK", clk)):
        if product is not None:
            _require_gps_time(product.attrs.get("time_system"), name)
            if not product.get_index("sv").is_unique:
                raise ValueError(f"{name} requires unique satellite labels")
    sp3 = _xyz_order(sp3)
    if sp3.sizes["time"] == 0:
        raise ValueError("empty SP3 orbit time axis")

    # Restrict to GPS SVs - the iono-free L1/L2 frequencies above are
    # GPS-specific. Multi-GNSS PPP is a separate module.
    sv_labels = [str(s) for s in obs.sv.values]
    gps_mask = np.array([s.startswith("G") for s in sv_labels], dtype=bool)
    gps_indices = np.where(gps_mask)[0]
    if gps_indices.size == 0:
        raise ValueError("No GPS satellites in obs Dataset")
    gps_svs = [sv_labels[i] for i in gps_indices]
    n_sv = gps_indices.size

    source = "provided"
    if initial_position_ecef is None:
        source = "header"
        approx = obs.attrs.get("position")
        if approx is None:
            approx = obs.attrs.get("approx_position")
        try:
            header_position = np.asarray(approx, dtype=float)
        except (TypeError, ValueError, OverflowError):
            header_position = np.empty(0)
        if header_position.shape == (3,) and np.isfinite(header_position).all():
            initial_position_ecef = tuple(header_position.tolist())
        else:
            initial_position_ecef = (0.0, 0.0, 0.0)

    units = sp3["position"].attrs.get("units", "m")
    if units not in ("m", "km"):
        raise ValueError(f"unsupported SP3 position units: {units!r}")
    scale = 1000.0 if units == "km" else 1.0
    tagged = sp3.attrs.get("rinextype") == "sp3"
    if apply_light_time is None:
        apply_light_time = tagged
    if apply_relativity is None:
        apply_relativity = tagged
    if (apply_light_time or apply_relativity) and (
        sp3.time.values[-1] - sp3.time.values[0] < np.timedelta64(1, "s")
    ):
        raise ValueError("signal corrections require at least one second of SP3 orbit coverage")

    prior = np.asarray(initial_position_ecef, dtype=float)
    if prior.shape != (3,) or not np.isfinite(prior).all():
        raise ValueError("initial position must contain three finite ECEF coordinates")
    flt: StaticPPPFilter | StaticPPPFilterZTD
    if estimate_zwd:
        if not apply_tropo:
            raise ValueError("estimate_zwd requires apply_tropo=True")
        flt = StaticPPPFilterZTD(
            n_sv,
            initial_position_ecef,
            sigma_code=sigma_code,
            sigma_phase=sigma_phase,
            sigma_zwd_rate_m_per_sqrt_hr=sigma_zwd_rate_m_per_sqrt_hr,
        )
    else:
        flt = StaticPPPFilter(
            n_sv,
            initial_position_ecef,
            sigma_code=sigma_code,
            sigma_phase=sigma_phase,
        )

    if max_epochs is not None and max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    # A slice keeps all unused observation variables as views. GPS is
    # usually a single run of columns even in a mixed-system dataset.
    first, stop = int(gps_indices[0]), int(gps_indices[-1]) + 1
    columns = slice(first, stop) if stop - first == n_sv else gps_indices
    subset = obs.isel(time=slice(max_epochs), sv=columns)
    pairs, choices = _gps_signals(subset, obs_codes)
    c1, c2, l1, l2 = (signal_values(subset, pairs, role) for role in ("p1", "p2", "l1", "l2"))
    times = subset.time.values.astype("datetime64[ns]", copy=False)
    if np.isnat(times).any() or (times[1:] < times[:-1]).any():
        raise ValueError("observation times must be valid and in chronological order")
    pressures = None
    if pressure_hpa is not None:
        if not estimate_zwd:
            raise ValueError("pressure_hpa requires estimate_zwd=True")
        pressures = station_pressure(pressure_hpa, obs.attrs, times, max_pressure_gap)
    elif max_pressure_gap is not None:
        raise ValueError("max_pressure_gap requires pressure_hpa")
    if max_phase_gap is not None and (max_phase_gap <= 0 or not np.isfinite(max_phase_gap)):
        raise ValueError("max_phase_gap must be positive and finite")
    arcs = phase_arcs(subset, pairs, max_gap_s=max_phase_gap, phases=(l1, l2))
    masks = validated_slip_masks(obs, slip_masks, satellites=gps_svs)
    for j, label in enumerate(gps_svs):
        if label in masks:
            arcs.start[:, j] |= masks[label][: len(times)]
    valid = np.ascontiguousarray(arcs.valid)
    starts = np.ascontiguousarray(arcs.start)
    del arcs
    bias_keys = [
        (j, sv, choices[sv][0], choices[sv][1]) for j, sv in enumerate(gps_svs) if sv in choices
    ]
    if dcb_records is not None:
        index = dcb_records if isinstance(dcb_records, BiasIndex) else BiasIndex(dcb_records)
        _require_gps_time(index.time_system, "Bias-SINEX")
        # Bias-SINEX 1.00 §6.1, eq. 3c: subtract the OSB from the observable.
        for j, sv, code1_name, code2_name in bias_keys:
            c1[:, j] -= index.osb_m(times, prn=sv, obs_code=code1_name, station=station_id)
            c2[:, j] -= index.osb_m(times, prn=sv, obs_code=code2_name, station=station_id)
    if ocean_loading is None and ocean_constituents != 11:
        raise ValueError("ocean_constituents requires ocean_loading")
    if ocean_pole_grid is not None and pole_eop is None:
        raise ValueError("ocean_pole_grid requires pole_eop")
    if pole_eop is not None and pole_eop.attrs.get("time_system", "UTC") != "UTC":
        raise ValueError("pole_eop requires Earth orientation in UTC")
    ground = apply_tropo or apply_solid_tides or ocean_loading is not None or pole_eop is not None
    plausible = bool(prior.any()) and (not ground or _station_height(ecef_to_lla(*prior)[2]))
    if not plausible or (ground and max_code_residual_m is not None and n_sv >= 6):
        # The coarse pass runs without elevation masking. Once initialized,
        # the real pass starts over, now using the correct receiver frame
        # for flight time and elevation in the very first update.
        approximate = _aligned_products(
            sp3,
            clk,
            times[:16] if plausible else times,
            gps_svs,
            scale,
            ssr,
            max_clock_gap,
            max_orbit_gap,
            receiver=flt,
            light_time=False,
            relativity=False,
        )
        start = _coarse_position(
            approximate,
            c1,
            c2,
            screen_gross_errors=max_code_residual_m is not None,
            require_station=ground,
            prior=initial_position_ecef if plausible else None,
        )
        del approximate
        if not plausible or not np.array_equal(prior, start):
            source = "code"
        flt.x[:3] = start

    # Convert phase cycles to metres before applying the IF coefficients.
    # signal_values returns private arrays. Consume them once and retain
    # per-band code only when SSR can change the bias during the session.
    l1 *= LAMBDA_L1
    l2 *= LAMBDA_L2
    l1[~valid] = np.nan
    phases = _combine_bands(l1, l2)
    del l1, l2
    ranges: np.ndarray | None
    if ssr is None:
        ranges = _combine_bands(c1, c2)
        del c1, c2
    else:
        ranges = _iono_free_code(c1, c2) if apply_light_time else None
    anchor = flt.position
    offset_enu = None
    if apply_marker_offset:
        if antenna is None:
            offset_enu = receiver_offset_enu(obs)
        else:
            offset_enu = _iono_free_code(
                receiver_offset_enu(obs, antenna, "G01"),
                receiver_offset_enu(obs, antenna, "G02"),
            )
    variations = _receiver_variations(antenna) if antenna is not None else None
    satellites = None
    if satellite_antennas is not None:
        satellites = _satellite_grid(satellite_antennas, times, gps_svs)
        if not satellites.indices.any():
            raise ValueError("no applicable GPS satellite antenna calibration")
    tide_parts: dict[str, np.ndarray] = {}
    solar = None
    need_sun = apply_solid_tides or apply_wind_up or satellites is not None
    if need_sun or ocean_loading is not None or pole_eop is not None:
        utc = gpst_to_utc(times)
        if need_sun:
            sun_positions = sun_position_ecef(utc)
            if apply_solid_tides:
                tide_parts["solid_tide_ecef_m"] = solid_earth_tides(
                    flt.position, utc, sun_ecef_m=sun_positions
                )
            if apply_wind_up or satellites is not None:
                solar = sun_positions / np.linalg.norm(sun_positions, axis=1, keepdims=True)
        if ocean_loading is not None:
            tide_parts["ocean_tide_ecef_m"] = ocean_tide_loading_ecef(
                ocean_loading, flt.position, utc, constituents=ocean_constituents
            )
        if pole_eop is not None:
            tide_parts["pole_tide_ecef_m"] = pole_tide_displacement(
                flt.position, pole_eop, utc, convention=pole_convention
            )
            if ocean_pole_grid is not None:
                tide_parts["ocean_pole_ecef_m"] = ocean_pole_tide_displacement(
                    flt.position, pole_eop, utc, grid=ocean_pole_grid, convention=pole_convention
                )
    tides = None
    for delta in tide_parts.values():
        tides = delta if tides is None else tides + delta
    mapping_days = None
    if apply_tropo and (estimate_zwd or gpt2w_grid is not None):
        mapping_days = _mapping_days(times, vienna=gpt2w_grid is not None)
    tracking = np.zeros(n_sv, dtype=bool)
    initial_clock_variance = flt.P[3, 3]
    last_index = -1
    trace: list[dict[str, Any]] = []
    ticks = times.view("i8").tolist()
    # phase_arcs validated the optional picosecond residuals and order.
    # Combine differences, as absolute picoseconds would overflow int64.
    ps = None
    if "time_residual_ps" in subset:
        ps = subset["time_residual_ps"].values.astype("i8", copy=False).tolist()
    wind_up_cycles = np.zeros(n_sv)
    for k, epoch, sv_ecef, sat_clock_s in _aligned_products(
        sp3,
        clk,
        times,
        gps_svs,
        scale,
        ssr,
        max_clock_gap,
        max_orbit_gap,
        receiver=flt,
        light_time=apply_light_time,
        relativity=apply_relativity,
        ranges=ranges,
    ):
        # Keep a stationary state. The same range is obtained by moving
        # every satellite by minus the tidal offset of the receiver.
        position = flt.position
        rx_guess = flt.x[:3]
        lat, lon, alt = ecef_to_lla(*position)
        if ground and not _station_height(alt):
            raise ValueError(f"static PPP solution diverged before {epoch}: invalid station height")
        rotation = _enu_rotation(math.radians(lat), math.radians(lon))
        target = sv_ecef
        sat_pcv = _EMPTY_DELAY
        if solar is not None:
            station = rx_guess if tides is None else rx_guess + tides[k]
            axes = None
            if apply_wind_up:
                wind_up_cycles[starts[k]] = 0.0
                # Receiver antenna axes are north and west in the same
                # local frame used for the elevation mask and atmosphere.
                axes = _rx_antenna_axes(rx_guess, rotation=rotation)
            target, sat_pcv, wind_up_cycles = _antenna_effects(
                sv_ecef, station, solar[k], satellites, k, axes, wind_up_cycles
            )
        range_targets = target if tides is None else target - tides[k]
        azi_deg, elev_deg, projection = _receiver_geometry(
            rx_guess, range_targets, rotation, offset_enu
        )

        # SSR code bias: subtracts a per-(sv, obs_code) bias from each
        # band's pseudorange (RTCM 1059-style; sign convention is
        # pr_precise = pr_raw + bias, so subtracting cancels it back).
        if ssr is not None:
            pr1, pr2 = c1[k], c2[k]
            for j, sv, code1_name, code2_name in bias_keys:
                pr1[j] -= ssr.code_bias_m(sv, code1_name)
                pr2[j] -= ssr.code_bias_m(sv, code2_name)
            pr_if = _iono_free_code(pr1, pr2)
        else:
            assert ranges is not None
            pr_if = ranges[k]
        ph_if = phases[k]

        if sat_pcv.size:
            pr_if -= sat_pcv
            ph_if -= sat_pcv

        if apply_wind_up:
            # No continuation across a visibility gap, even when a
            # prediction was available at an unobserved satellite.
            wind_up_cycles[~(valid[k] & (elev_deg > 0))] = 0.0
            ph_if += _WIND_UP_M_PER_CYCLE * wind_up_cycles

        # The antenna is closer to the satellite by the projection
        # of its ENU displacement. Undo that shortening and subtract the
        # directional variation (ANTEX 2.0, equations 2 and 4).
        if projection is not None:
            pr_if += projection
            ph_if += projection
        if variations is not None:
            pcv = variations(azi_deg, elev_deg)
            pr_if -= pcv
            ph_if -= pcv

        # Estimate the full wet delay, never a duplicate of the wet
        # component already included in an a priori slant correction.
        wet_mapping = None
        column_temperature = None
        zhd = 0.0
        if mapping_days is not None:
            doy = float(mapping_days[k])
            model_zwd = 0.0
            if gpt2w_grid is not None:
                w = gpt2w(gpt2w_grid, lat, lon, epoch, altitude_m=alt)
                pressure = w["pressure_hpa"] if pressures is None else pressures[k]
                if estimate_zwd:
                    column_temperature = w.get("weighted_mean_temperature_k")
                elif gpt2w_wet_model == "askne_nordius":
                    model_zwd = float(
                        askne_nordius_zwd(
                            w["e_hpa"],
                            w["weighted_mean_temperature_k"],
                            w["water_vapor_decrease_factor"],
                        )
                    )
                    if not math.isfinite(model_zwd):
                        raise ValueError(f"invalid GPT2w wet delay profile at {epoch}")
                else:
                    model_zwd = 0.002277 * (1255.0 / w["temperature_k"] + 0.05) * w["e_hpa"]
                m_h, wet_mapping = vmf1(w["a_h"], w["a_w"], elev_deg, lat, alt, doy)
            else:
                pressure = standard_atmosphere(alt)[1] if pressures is None else pressures[k]
                m_h, wet_mapping = niell_mapping(elev_deg, lat, alt, doy)
            zhd = _zenith_hydrostatic_delay(pressure, lat, alt)
            tropo_m = m_h * zhd
            if not estimate_zwd:
                tropo_m += wet_mapping * model_zwd
        elif apply_tropo:
            tropo_m = saastamoinen(elev_deg, alt)
        else:
            tropo_m = np.zeros(n_sv)
        if effective_mask < 0 and not estimate_zwd:
            # Negative elevation masks are useful for synthetic geometry.
            tropo_m[elev_deg <= 0] = 0.0
        elif apply_tropo and mapping_days is None:
            # At high altitudes the classical slant pressure term may
            # change sign even for elevations above the cutoff.
            tropo_m[tropo_m <= 0] = np.nan

        prior_clock = flt.x[3]
        if isinstance(flt, StaticPPPFilterZTD):
            assert wet_mapping is not None
            wet, zwd = wet_mapping, flt.zwd_m
        else:
            wet, zwd = _EMPTY_DELAY, 0.0
        consecutive = k == last_index + 1
        rows, low, high, code_change = _prefit(
            rx_guess,
            sv_ecef,
            range_targets,
            elev_deg,
            effective_mask,
            sat_clock_s,
            tropo_m,
            wet,
            zwd,
            pr_if,
            ph_if,
            flt.ambiguities_m,
            tracking if consecutive else _EMPTY_TRACKING,
            starts[k],
            prior_clock,
        )
        pr_if, ph_if, code_clock, phase_clock = rows
        outliers: list[str] = []
        phase_outliers: list[str] = []
        clock_reset = False
        if last_index < 0 or max_code_residual_m is not None:
            bad = None
            if last_index < 0:
                samples = code_clock[np.isfinite(code_clock)]
                if samples.size:
                    if max_code_residual_m is not None and samples.size >= 2:
                        center = _clock_consensus(code_clock, max_code_residual_m)
                        if center is None:
                            # No temporal reference can separate incompatible
                            # codes before the first usable epoch.
                            continue
                        bad = np.abs(code_clock - center) > max_code_residual_m
                        flt.x[3] = center
                    else:
                        flt.x[3] = float(np.median(samples))
            elif max_code_residual_m is not None:
                # Skip median and consensus work on ordinary clock motion.
                half = 0.5 * max_code_residual_m
                if low < prior_clock - half or high > prior_clock + half or code_change > half:
                    bad, restart, new_clock = _screen_clock_step(
                        code_clock, phase_clock, prior_clock, max_code_residual_m
                    )
                    starts[k] |= restart
                    phase_clock[bad | restart] = np.nan
                    if new_clock is not None:
                        # A clock discontinuity breaks the correlation with
                        # the pre-step state, even at subsecond sample rates.
                        flt.x[3] = new_clock
                        flt.P[3, :] = 0
                        flt.P[:, 3] = 0
                        flt.P[3, 3] = initial_clock_variance
                        clock_reset = True
                if (
                    max_phase_residual_m is not None
                    and high - low > max_phase_residual_m
                    and np.count_nonzero(np.isfinite(phase_clock)) > 1
                ):
                    phase_center = _clock_consensus(phase_clock, max_phase_residual_m)
                    if phase_center is None:
                        restart = np.isfinite(phase_clock)
                    else:
                        restart = np.abs(phase_clock - phase_center) > max_phase_residual_m
                    starts[k] |= restart
                    phase_outliers = [gps_svs[j] for j in np.flatnonzero(restart)]
            if bad is not None:
                outliers = [gps_svs[j] for j in np.flatnonzero(bad)]
                pr_if[bad] = np.nan
                ph_if[bad] = np.nan

        active_phase = np.isfinite(ph_if)
        n_used = np.count_nonzero(np.isfinite(pr_if) | active_phase)
        if not n_used:
            continue

        dt = 0.0
        if last_index >= 0:
            elapsed_ns = ticks[k] - ticks[last_index]
            dt = (
                elapsed_ns / 1e9
                if ps is None
                else (elapsed_ns * 1000 + ps[k] - ps[last_index]) / 1e12
            )
        # A phase ambiguity only remains valid on one continuous arc.
        # Reset at the first missing phase as well as on an explicit slip.
        lost = tracking & (starts[k] | ~active_phase) if consecutive else tracking
        reset = lost.nonzero()[0]
        if reset.size:
            flt.reset_ambiguities(reset)
        tracking = active_phase
        last_index = k
        flt.predict(dt=dt)
        delays: dict[str, float] = {}
        if isinstance(flt, StaticPPPFilterZTD):
            assert wet_mapping is not None
            flt.update(
                range_targets, sat_clock_s, pr_if, ph_if, wet_mapping, tropo_apriori_m=tropo_m
            )
            delays = {
                "zhd_m": zhd,
                "zwd_m": flt.zwd_m,
                "ztd_m": zhd + flt.zwd_m,
                "zwd_sigma_m": flt.zwd_sigma_m,
            }
            if pressures is not None:
                delays["pressure_hpa"] = float(pressures[k])
            if column_temperature is not None:
                delays["weighted_mean_temperature_k"] = column_temperature
                delays["pwv_mm"] = float(precipitable_water_vapor(flt.zwd_m, column_temperature))
        else:
            flt.update(range_targets, sat_clock_s, pr_if, ph_if, tropo_m=tropo_m)

        # A static station cannot move 100 km from a checked initial
        # estimate. Catch a runaway update even on the final epoch.
        position, clock_bias = flt.position, flt.clock_bias_s
        if not math.dist(position, anchor) <= 100_000 or not math.isfinite(clock_bias):
            raise ValueError(f"static PPP solution diverged at {epoch}")
        trace.append(
            {
                "epoch": epoch,
                "epoch_residual_ps": (ticks[k] % 1000) * 1000 + (0 if ps is None else ps[k]),
                "observation_index": k,
                **delays,
                "n_used": int(n_used),
                "code_outliers": outliers,
                "phase_outliers": phase_outliers,
                "clock_reset": clock_reset,
                "ambiguity_resets": [gps_svs[j] for j in reset],
                "position": position,
                "clock_bias_s": clock_bias,
            }
        )

        for name, displacement in tide_parts.items():
            trace[-1][name] = tuple(displacement[k])

    if not trace:
        raise ValueError("no usable observations with overlapping SP3 orbit and CLK or SSR clock")
    pos = flt.position
    sigma = flt.position_sigma
    lla = ecef_to_lla(*pos)
    if ground and not _station_height(lla[2]):
        raise ValueError("static PPP solution diverged: invalid final station height")
    return {
        "initial_position_source": source,
        "elevation_mask_deg": float(elevation_mask_deg),
        "effective_elevation_mask_deg": effective_mask,
        "position": tuple(float(x) for x in pos),
        "lla": lla,
        "clock_bias_s": float(flt.clock_bias_s),
        "position_sigma_m": tuple(float(x) for x in sigma),
        "n_epochs": len(trace),
        **delays,
        "trace": trace,
        "obs_codes": next(iter(choices.values())),
        "obs_codes_by_sv": choices,
        "filter": flt,
    }


def _epoch_seconds_of_week(epoch: datetime) -> float:
    """GPS seconds-of-week for ``epoch``. SSR messages tag time as a
    second-of-week count (DF385), so corrections need the same domain
    for the polynomial-extrapolation dt."""
    # Python: Monday=0; GPS week starts Sunday 00:00 UTC. Shift to make
    # Sunday=0.
    weekday = (epoch.weekday() + 1) % 7
    return (
        weekday * 86400.0
        + epoch.hour * 3600.0
        + epoch.minute * 60.0
        + epoch.second
        + epoch.microsecond * 1e-6
    )


def _sun_ecef_unit(epoch: datetime) -> np.ndarray:
    """Approximate Sun direction at an epoch labelled in GPS time."""
    utc = gps_seconds_to_datetime((epoch - GPS_EPOCH).total_seconds())
    sun = sun_position_ecef(utc)
    return sun / np.linalg.norm(sun)


def _rx_antenna_axes(
    rx_ecef: np.ndarray, *, rotation: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Receiver reference axes in ECEF, x north and y west."""
    if rotation is None:
        lat, lon, _ = ecef_to_lla(*rx_ecef)
        rotation = _enu_rotation(math.radians(lat), math.radians(lon))
    return rotation[1], -rotation[0]


__all__ = ["ppp_solve"]
