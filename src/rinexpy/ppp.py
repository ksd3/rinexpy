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
import re
from collections.abc import Iterator, Mapping
from datetime import datetime
from typing import Any

import numpy as np
import xarray as xr

from ._signals import SignalPair, phase_arcs, select_signals, signal_values
from .antex import _pcv_array, receiver_offset_enu
from .clk import interpolate_clocks
from .dcb import get_bias
from .geodesy import (
    azimuth_elevation,
    ecef_to_lla,
    niell_mapping,
    phase_wind_up_correction,
    saastamoinen,
    standard_atmosphere,
    vmf1,
)
from .gpt2w import gpt2w
from .interp import interpolate_sp3
from .kalman import StaticPPPFilter
from .kalman_ztd import StaticPPPFilterZTD
from .multifreq import F1, F2, LAMBDA_L1, LAMBDA_L2
from .positioning import _OMEGA_EARTH, spp_solve

log = logging.getLogger(__name__)

_C = 299_792_458.0
_ALPHA_IF = F1**2 / (F1**2 - F2**2)
_BETA_IF = F2**2 / (F1**2 - F2**2)
#: Iono-free L1/L2 carrier wavelength in meters. The IF combination
#: ``alpha * L1 - beta * L2`` carries an effective wavelength of
#: ``c / (alpha * f1 - beta * f2)``, used to convert cycles of wind-up
#: into a phase-observable correction in meters.
_LAMBDA_IF_M = _C / (_ALPHA_IF * F1 - _BETA_IF * F2)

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


def _iono_free_phase(phi1_m: np.ndarray, phi2_m: np.ndarray) -> np.ndarray:
    return _ALPHA_IF * phi1_m - _BETA_IF * phi2_m


_PRODUCT_BLOCK = 1024


def _transmit_positions(
    rx: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Move each orbit back by its own flight time and rotate to receive ECEF.

    A local quadratic suffices for the sub-0.1 s GPS flight time. Three
    fixed-point steps update the geometric range, independent of receiver
    clock bias. Return satellite coordinates in m and the eccentricity
    correction to the GPS clock in seconds.
    """
    corrected = position
    for _ in range(3):
        dt = np.linalg.norm(corrected - rx, axis=1) / _C
        delta = dt[:, None]
        transmit = position - delta * (velocity - 0.5 * delta * acceleration)
        angle = _OMEGA_EARTH * dt
        c, s = np.cos(angle), np.sin(angle)
        x, y, z = transmit.T
        corrected = np.column_stack((c * x + s * y, c * y - s * x, z))
    # The Earth's spin term vanishes in the dot product. Both vectors
    # must refer to the same instant and frame, prior to the above rotation.
    relativity = (-2.0 / _C**2) * np.einsum("ij,ij->i", transmit, velocity - delta * acceleration)
    return corrected, relativity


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
            direction = np.where(epochs - np.timedelta64(1, "s") >= t[0], -1, 1)
            step = (direction * 500).astype("timedelta64[ms]")
            half = interpolate_sp3(
                orbit, epochs + step, extrapolate=False, max_gap=max_orbit_gap
            ).position.values
            full = interpolate_sp3(
                orbit, epochs + 2 * step, extrapolate=False, max_gap=max_orbit_gap
            ).position.values
            velocity = (4 * (half - pos) - (full - pos)) * direction[:, None, None]
            acceleration = 4 * ((full - half) - (half - pos))

        for i, k in enumerate(indices):
            epoch = _as_datetime(epochs[i])
            if ssr is not None:
                sow = _epoch_seconds_of_week(epoch)
                for j, sv in enumerate(labels):
                    if not np.isfinite(pos[i, j]).all():
                        continue
                    if ssr.has_clock(sv):
                        base = clocks[i, j] if clk is not None else 0.0
                        clocks[i, j] = base - ssr.clock_correction_s(sv, sow)
                    pos[i, j] -= ssr.orbit_correction_ecef(sv, pos[i, j], velocity[i, j], sow)
            coordinates = pos[i]
            if light_time:
                coordinates, rel = _transmit_positions(
                    np.asarray(receiver.position), coordinates, velocity[i], acceleration[i]
                )
                if relativity:
                    clocks[i] += rel
            elif relativity:
                clocks[i] -= (2 / _C**2) * np.einsum("ij,ij->i", coordinates, velocity[i])
            yield int(k), epoch, coordinates, clocks[i]


def _coarse_position(
    products: Iterator[tuple[int, datetime, np.ndarray, np.ndarray]],
    code1: np.ndarray,
    code2: np.ndarray,
) -> tuple[float, float, float]:
    """Bootstrap from the first epoch with independent dual-code geometry."""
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
        if keep.sum() < 4:
            continue
        ranges = _iono_free_code(p1[keep], p2[keep]) + _C * clocks[keep]
        try:
            result = spp_solve(xyz[keep], ranges, max_iter=20)
        except RuntimeError:
            continue
        guess = result["position"]
        if not np.isfinite(guess).all():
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
    raise ValueError(
        "initial position requires at least four independent GPS code pairs with clocks and orbits"
    )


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
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
    apply_light_time: bool | None = None,
    apply_relativity: bool | None = None,
    apply_tropo: bool = True,
    estimate_zwd: bool = False,
    sigma_zwd_rate_m_per_sqrt_hr: float = 0.01,
    antenna: dict[str, Any] | None = None,
    apply_marker_offset: bool = False,
    gpt2w_grid: dict[str, Any] | None = None,
    dcb_records: list[dict[str, Any]] | None = None,
    station_id: str = "",
    apply_wind_up: bool = False,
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
        CLK xarray Dataset spanning the obs epochs. May be ``None`` if
        an SSR correction set is supplied that includes clock messages -
        in that case the SSR clock takes the place of CLK.
    initial_position_ecef:
        Receiver position prior (m). Defaults to the observation header.
        With a missing or all-zero prior, initialize from the first
        epoch with four independent clock-corrected dual-code observations.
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
        masked out per-epoch. Default 7 deg.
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
        need an orbit spanning at least one second. Clock biases are
        interpolated at reception time.
    apply_tropo:
        Apply troposphere corrections. The default uses the
        Saastamoinen slant model.
    estimate_zwd:
        Estimate a time-varying zenith wet delay jointly with the
        station coordinates. Requires ``apply_tropo=True`` and uses
        the Niell dry and wet mapping functions, or VMF1 with a supplied
        GPT2w grid. The hydrostatic delay uses surface pressure from
        GPT2w or a standard atmosphere. Height is approximated by the
        ellipsoidal height. Pressure errors can bias the estimated
        wet component.
    sigma_zwd_rate_m_per_sqrt_hr:
        Random walk of the estimated wet delay in metres per square
        root hour. Zero holds a single delay over the session.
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
        supplied, the tropospheric slant delay uses VMF1 mapping over a
        GPT2w-derived (ZHD, ZWD) split instead of plain Saastamoinen.
    dcb_records:
        Optional list of SINEX bias records (from
        :func:`rinexpy.dcb.read_bsx`). When supplied, per-SV satellite
        OSB and (if ``station_id`` is non-empty) receiver OSB are added
        to L1 / L2 pseudoranges before the iono-free combination.
    station_id:
        4-character station code used for receiver-DCB lookup. Empty
        means satellite-only DCB.
    apply_wind_up:
        Track per-SV carrier-phase wind-up across epochs (Wu et al.
        1993) and subtract from the iono-free phase. Default False
        because synthetic data typically lacks wind-up; turn on for
        real data.
    ssr:
        Optional :class:`rinexpy.ssr.SSRCorrections` (or any object with
        the same ``orbit_correction_ecef``, ``clock_correction_s``,
        ``code_bias_m`` methods). When supplied, per-epoch SSR orbit
        corrections shift the SP3 satellite positions, SSR clocks
        replace CLK lookups for SVs with an SSR clock entry, and SSR
        code biases are subtracted from each band's pseudorange.

    Returns
    -------
    dict
        ``{"position": (x, y, z) ECEF in m, "lla": (lat, lon, alt),
        "clock_bias_s": float, "position_sigma_m": (sx, sy, sz),
        "n_epochs": int, "trace": list[dict], "obs_codes": tuple,
        "obs_codes_by_sv": dict, "filter": StaticPPPFilter | StaticPPPFilterZTD}``.
        ``obs_codes`` reports the first selected tuple for compatibility.
        Consult ``obs_codes_by_sv`` for the exact per-satellite choices. Each entry
        of ``trace`` contains ``epoch``, ``position``, ``clock_bias_s`` and
        ``n_used`` (satellites contributing measurements), plus
        ``ambiguity_resets`` listing interrupted tracks. Epochs without
        any usable measurements are omitted.

        With ``estimate_zwd=True``, the final result and each trace
        entry include ``zhd_m``, ``zwd_m``, ``ztd_m`` (hydrostatic, wet
        and total zenith delay) and ``zwd_sigma_m`` (formal wet delay
        standard deviation), all in metres.

    Raises
    ------
    ValueError
        If no valid observation-code quadruple is available in ``obs``,
        if the SP3 / CLK time ranges do not overlap the obs window,
        or if no initial station position can be determined.
    """
    if clk is None and ssr is None:
        raise ValueError("PPP requires CLK or SSR clock corrections")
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

    if initial_position_ecef is None:
        approx = obs.attrs.get("position")
        if approx is None:
            approx = obs.attrs.get("approx_position")
        if approx is not None and len(approx) == 3:
            initial_position_ecef = (float(approx[0]), float(approx[1]), float(approx[2]))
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
    subset = obs.isel(time=slice(max_epochs), sv=gps_indices)
    pairs, choices = _gps_signals(subset, obs_codes)
    c1, c2, l1, l2 = (signal_values(subset, pairs, role) for role in ("p1", "p2", "l1", "l2"))
    times = subset.time.values.astype("datetime64[ns]", copy=False)
    if np.isnat(times).any() or (times[1:] < times[:-1]).any():
        raise ValueError("observation times must be valid and in chronological order")
    if max_phase_gap is not None and (max_phase_gap <= 0 or not np.isfinite(max_phase_gap)):
        raise ValueError("max_phase_gap must be positive and finite")
    arcs = phase_arcs(subset, pairs, max_gap_s=max_phase_gap, phases=(l1, l2))
    if slip_masks is not None:
        unknown = set(slip_masks).difference(sv_labels)
        if unknown:
            raise ValueError(f"slip_masks for unknown satellites: {sorted(unknown)}")
        for j, label in enumerate(gps_svs):
            if label not in slip_masks:
                continue
            mask = slip_masks[label]
            if isinstance(mask, xr.DataArray) and (
                mask.dims != ("time",) or not np.array_equal(mask.time.values, obs.time.values)
            ):
                raise ValueError(f"slip_masks for {label} must be aligned with observation times")
            flags = np.asarray(mask)
            if flags.dtype.kind != "b" or flags.shape != (obs.sizes["time"],):
                raise ValueError(f"slip_masks for {label} must provide one Boolean per input epoch")
            arcs.start[:, j] |= flags[: len(times)]
    bias_keys = [
        (j, sv, choices[sv][0], choices[sv][1]) for j, sv in enumerate(gps_svs) if sv in choices
    ]
    if not prior.any():
        # The coarse pass runs without elevation masking. Once initialized,
        # the real pass starts over, now using the correct receiver frame
        # for flight time and elevation in the very first update.
        approximate = _aligned_products(
            sp3,
            clk,
            times,
            gps_svs,
            scale,
            ssr,
            max_clock_gap,
            max_orbit_gap,
            receiver=flt,
            light_time=False,
            relativity=False,
        )
        flt.x[:3] = _coarse_position(approximate, c1, c2)
        del approximate
    offset_enu = None
    if apply_marker_offset:
        if antenna is None:
            offset_enu = receiver_offset_enu(obs)
        else:
            offset_enu = _iono_free_code(
                receiver_offset_enu(obs, antenna, "G01"),
                receiver_offset_enu(obs, antenna, "G02"),
            )
    tracking = np.zeros(n_sv, dtype=bool)
    last_index = -1
    trace: list[dict[str, Any]] = []
    last_time: np.datetime64 | None = None
    wind_up_cycles: dict[int, float] = {}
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
    ):
        # Per-band raw observations (m).
        pr1 = c1[k].astype(float)
        pr2 = c2[k].astype(float)
        ph1_m = np.multiply(l1[k], LAMBDA_L1, dtype=float)
        ph2_m = np.multiply(l2[k], LAMBDA_L2, dtype=float)

        # RINEX 3.05/4.02 section 6.7 permits zeros for missing
        # observations. Exclude them before biases turn them nonzero.
        pr1[pr1 <= 0] = np.nan
        pr2[pr2 <= 0] = np.nan
        ph1_m[~arcs.valid[k]] = np.nan

        # Geometry at the current iterate.
        rx_guess = np.array(flt.position)
        try:
            lat, lon, alt = ecef_to_lla(*flt.position)
        except (ValueError, ZeroDivisionError):
            lat = lon = alt = 0.0
        azi_deg, elev_deg = azimuth_elevation(rx_guess, sv_ecef)

        # SSR code bias: subtracts a per-(sv, obs_code) bias from each
        # band's pseudorange (RTCM 1059-style; sign convention is
        # pr_precise = pr_raw + bias, so subtracting cancels it back).
        if ssr is not None:
            for j, sv, code1_name, code2_name in bias_keys:
                pr1[j] -= ssr.code_bias_m(sv, code1_name)
                pr2[j] -= ssr.code_bias_m(sv, code2_name)

        # DCB: add satellite (and optional receiver) OSB to each band.
        if dcb_records is not None:
            for j, sv, code1_name, code2_name in bias_keys:
                b_sv1 = get_bias(dcb_records, prn=sv, obs1=code1_name, epoch=epoch) or 0.0
                b_sv2 = get_bias(dcb_records, prn=sv, obs1=code2_name, epoch=epoch) or 0.0
                pr1[j] += b_sv1
                pr2[j] += b_sv2
                if station_id:
                    b_rx1 = (
                        get_bias(dcb_records, station=station_id, obs1=code1_name, epoch=epoch)
                        or 0.0
                    )
                    b_rx2 = (
                        get_bias(dcb_records, station=station_id, obs1=code2_name, epoch=epoch)
                        or 0.0
                    )
                    pr1[j] += b_rx1
                    pr2[j] += b_rx2

        # Phase wind-up: rotates only the phase observable.
        if apply_wind_up:
            sun_unit = _sun_ecef_unit(epoch)
            rx_x, rx_y = _rx_antenna_axes(rx_guess)
            for j in range(n_sv):
                if not np.isfinite(elev_deg[j]) or elev_deg[j] <= 0:
                    continue
                sat_x, sat_y = _nominal_sat_body_axes(sv_ecef[j], sun_unit)
                los = sv_ecef[j] - rx_guess
                wind_up_cycles[j] = phase_wind_up_correction(
                    sat_x,
                    sat_y,
                    rx_x,
                    rx_y,
                    los,
                    previous_cycles=wind_up_cycles.get(j, 0.0),
                )
            # Wind-up affects only the phase observation; apply to each
            # band, then the iono-free combination carries the correction.
            for j in range(n_sv):
                wu_m_l1 = wind_up_cycles.get(j, 0.0) * LAMBDA_L1
                wu_m_l2 = wind_up_cycles.get(j, 0.0) * LAMBDA_L2
                ph1_m[j] -= wu_m_l1
                ph2_m[j] -= wu_m_l2

        # Iono-free code (m) and phase (m).
        pr_if = _iono_free_code(pr1, pr2)
        ph_if = _iono_free_phase(ph1_m, ph2_m)

        # The antenna is closer to the satellite by the projection
        # of its ENU displacement. Undo that shortening and subtract the
        # directional variation (ANTEX 2.0, equations 2 and 4).
        if offset_enu is not None:
            az, el = np.deg2rad(azi_deg), np.deg2rad(elev_deg)
            east, north, up = offset_enu
            projection = (east * np.sin(az) + north * np.cos(az)) * np.cos(el) + up * np.sin(el)
            pr_if += projection
            ph_if += projection
        if antenna is not None:
            pcv = _iono_free_code(
                _pcv_array(antenna, "G01", azi_deg, elev_deg),
                _pcv_array(antenna, "G02", azi_deg, elev_deg),
            )
            pr_if -= pcv
            ph_if -= pcv

        # Estimate the full wet delay, never a duplicate of the wet
        # component already included in an a priori slant correction.
        wet_mapping = None
        zhd = 0.0
        if apply_tropo and (estimate_zwd or gpt2w_grid is not None):
            doy = epoch.timetuple().tm_yday
            model_zwd = 0.0
            if gpt2w_grid is not None:
                w = gpt2w(gpt2w_grid, lat, lon, epoch, altitude_m=alt)
                pressure = w["pressure_hpa"]
                model_zwd = 0.002277 * (1255.0 / w["temperature_k"] + 0.05) * w["e_hpa"]
                m_h, wet_mapping = vmf1(w["a_h"], w["a_w"], elev_deg, lat, alt, doy)
            else:
                pressure = standard_atmosphere(alt)[1]
                m_h, wet_mapping = niell_mapping(elev_deg, lat, alt, doy)
            cos_2lat = np.cos(2 * np.deg2rad(lat))
            zhd = float(0.0022768 * pressure / (1.0 - 0.00266 * cos_2lat - 0.00028e-3 * alt))
            tropo_m = m_h * zhd
            if not estimate_zwd:
                tropo_m += wet_mapping * model_zwd
        elif apply_tropo:
            tropo_m = saastamoinen(elev_deg, alt)
        else:
            tropo_m = np.zeros(n_sv)
        if not estimate_zwd:
            # Negative elevation masks are useful for synthetic geometry.
            tropo_m[elev_deg <= 0] = 0.0

        masked = (
            ~np.isfinite(elev_deg)
            | (elev_deg < elevation_mask_deg)
            | ~np.isfinite(sat_clock_s)
            | ~np.isfinite(tropo_m)
            | ~np.isfinite(sv_ecef).all(axis=1)
            | (sv_ecef == 0).all(axis=1)
        )
        pr_if[masked] = np.nan
        ph_if[masked] = np.nan

        usable = np.isfinite(pr_if) | np.isfinite(ph_if)
        if not usable.any():
            continue

        dt = 0.0 if last_time is None else float((times[k] - last_time) / np.timedelta64(1, "s"))
        # A phase ambiguity only remains valid on one continuous arc.
        # Reset at the first missing phase as well as on an explicit slip.
        active_phase = np.isfinite(ph_if)
        if k > last_index + 1:
            reset = np.flatnonzero(tracking)
        else:
            reset = np.flatnonzero(tracking & (arcs.start[k] | ~active_phase))
        if reset.size:
            flt.reset_ambiguities(reset)
        tracking = active_phase
        last_index = k
        flt.predict(dt=dt)
        delays: dict[str, float] = {}
        if isinstance(flt, StaticPPPFilterZTD):
            assert wet_mapping is not None
            flt.update(sv_ecef, sat_clock_s, pr_if, ph_if, wet_mapping, tropo_apriori_m=tropo_m)
            delays = {
                "zhd_m": zhd,
                "zwd_m": flt.zwd_m,
                "ztd_m": zhd + flt.zwd_m,
                "zwd_sigma_m": flt.zwd_sigma_m,
            }
        else:
            flt.update(sv_ecef, sat_clock_s, pr_if, ph_if, tropo_m=tropo_m)

        last_time = times[k]
        trace.append(
            {
                "epoch": epoch,
                **delays,
                "n_used": int(usable.sum()),
                "ambiguity_resets": [gps_svs[j] for j in reset],
                "position": flt.position,
                "clock_bias_s": flt.clock_bias_s,
            }
        )

    if not trace:
        raise ValueError("no usable observations with overlapping SP3 orbit and CLK or SSR clock")
    pos = flt.position
    sigma = flt.position_sigma
    try:
        lla = ecef_to_lla(*pos)
    except (ValueError, ZeroDivisionError):
        lla = (float("nan"),) * 3
    return {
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


def _as_datetime(t) -> datetime:
    """Coerce a numpy datetime64 / datetime / xarray scalar to datetime."""
    if isinstance(t, datetime):
        return t
    return np.datetime64(t, "us").astype(object)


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
    """Approximate ECEF unit vector pointing at the sun. Degree-level
    accuracy is sufficient for wind-up (the underlying signal varies
    slowly with sun geometry).

    Uses the standard low-precision solar coordinates from the
    Astronomical Almanac (Meeus 1998), then rotates ECI->ECEF by GMST.
    """
    j2000 = datetime(2000, 1, 1, 12, 0, 0)
    d = (epoch - j2000).total_seconds() / 86400.0
    L = (280.46 + 0.9856474 * d) % 360.0
    g = (357.528 + 0.9856003 * d) % 360.0
    lam = L + 1.915 * np.sin(np.deg2rad(g)) + 0.020 * np.sin(np.deg2rad(2 * g))
    eps = 23.439 - 0.0000004 * d
    sin_lam = np.sin(np.deg2rad(lam))
    cos_lam = np.cos(np.deg2rad(lam))
    sin_eps = np.sin(np.deg2rad(eps))
    cos_eps = np.cos(np.deg2rad(eps))
    eci = np.array([cos_lam, cos_eps * sin_lam, sin_eps * sin_lam])
    gmst_h = (18.697374558 + 24.06570982441908 * d) % 24.0
    gmst = gmst_h * np.pi / 12.0
    cg, sg = np.cos(gmst), np.sin(gmst)
    return np.array(
        [
            cg * eci[0] + sg * eci[1],
            -sg * eci[0] + cg * eci[1],
            eci[2],
        ]
    )


def _nominal_sat_body_axes(
    sat_pos: np.ndarray, sun_unit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (e_x, e_y) of the nominal-yaw satellite body frame in ECEF.

    Body z points to Earth, y is along the solar-panel axis (perpendicular
    to both Earth-direction and sun-direction), x completes the
    right-handed frame.
    """
    e_z = -sat_pos / np.linalg.norm(sat_pos)
    cross = np.cross(e_z, sun_unit)
    norm = np.linalg.norm(cross)
    if norm == 0.0:
        # Sun is exactly along body z; fall back to an arbitrary tangent.
        ref = np.array([0.0, 0.0, 1.0])
        cross = np.cross(e_z, ref)
        norm = np.linalg.norm(cross)
    e_y = cross / norm
    e_x = np.cross(e_y, e_z)
    return e_x, e_y


def _rx_antenna_axes(rx_ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Receiver antenna axes (east, north) in ECEF for a level-mounted
    geodetic antenna. East = x_hat, North = y_hat per Wu et al."""
    try:
        lat, lon, _ = ecef_to_lla(*rx_ecef)
    except (ValueError, ZeroDivisionError):
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    lr, gr = np.deg2rad(lat), np.deg2rad(lon)
    sl, cl = np.sin(lr), np.cos(lr)
    sg, cg = np.sin(gr), np.cos(gr)
    east = np.array([-sg, cg, 0.0])
    north = np.array([-sl * cg, -sl * sg, cl])
    return east, north


__all__ = ["ppp_solve"]
