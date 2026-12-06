"""Short-baseline GPS L1 trajectories from paired RINEX observations."""

from __future__ import annotations

import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from ._rtk import _xyz
from ._signals import SignalPair, _values, epoch_steps, phase_arcs, signal_values
from .antex import _pcv_array, load_antex, receiver_antenna, receiver_offset_enu
from .api import rinexnav, rinexobs
from .broadcast import BroadcastEphemeris
from .geodesy import ecef_to_lla, saastamoinen
from .gpstime import _require_gps_time
from .multifreq import LAMBDA_L1
from .rtk import SequentialRTK
from .spp import _L1, _audit_attrs, _lnav_index, gps_transmit_states

_Source = xr.Dataset | Path | str
_Selection = Literal["nearest", "available"]
_C = 299_792_458.0


def _observations(stack: ExitStack, source: _Source) -> xr.Dataset:
    if not isinstance(source, xr.Dataset):
        source = stack.enter_context(
            rinexobs(source, use="G", meas=["C1", "P1", "L1"], useindicators=True)
        )
    _require_gps_time(source.attrs.get("time_system"), "RTK observations")
    if "time" not in source.coords or source.time.dtype.kind != "M":
        raise ValueError("RTK observations require datetime epochs")
    epoch_steps(source)
    if (
        "sv" not in source.coords
        or source.sv.dims != ("sv",)
        or not source.get_index("sv").is_unique
    ):
        raise ValueError("RTK observations require unique satellite labels")
    return source


def _epochs(obs: xr.Dataset) -> np.ndarray:
    """Keep 4.02 timestamps exact even for multiple epochs within a nanosecond."""
    ns = obs.time.values.astype("datetime64[ns]")
    ps = obs.get("time_residual_ps")
    fine = ps.values.astype(np.int16) if ps is not None else np.zeros(len(ns), dtype=np.int16)
    return np.rec.fromarrays([ns, fine], dtype=[("ns", "datetime64[ns]"), ("ps", "i2")])


def _signals(obs: xr.Dataset) -> dict[str, tuple[str, str]]:
    """Use exact tracking codes for RINEX 3/4 and legacy L1 aliases for RINEX 2."""
    result: dict[str, tuple[str, str]] = {}
    for code in _L1:
        phase = "L1" + code[2:]
        if all(
            name in obs.data_vars and "G" in obs[name].attrs.get("systems", "G")
            for name in (code, phase)
        ):
            family = {"C1": "C1C", "P1": "C1P"}.get(code, code)
            result.setdefault(family, (code, phase))
    return result


def _pairs(
    rover: xr.Dataset,
    base: xr.Dataset,
    ir: np.ndarray,
    ib: np.ndarray,
    code: str | None,
) -> tuple[list[SignalPair], list[SignalPair]]:
    """Use one matched code and phase per satellite for the whole track."""
    r, b = _signals(rover), _signals(base)
    requested = {"C1": "C1C", "P1": "C1P"}.get(code, code) if code is not None else None
    shared = [name for name in r if name in b and requested in (None, name)]
    if not shared:
        raise ValueError("no matching GPS L1 code and carrier-phase signals at rover and base")
    labels = rover.sv.values.tolist()
    selected = np.zeros(len(labels), dtype=int)
    best = np.zeros(len(labels), dtype=int)
    for i, family in enumerate(shared):
        valid = np.ones((len(ir), len(labels)), dtype=bool)
        for obs, rows, names in ((rover, ir, r[family]), (base, ib, b[family])):
            pr = _values(obs, names[0])[rows]
            phase = _values(obs, names[1])[rows]
            valid &= np.isfinite(pr) & (pr > 0) & np.isfinite(phase) & (phase != 0)
            lli = names[1] + "lli"
            if lli in obs and float(obs.attrs.get("version", 3)) >= 3:
                flags = _values(obs, lli)[rows]
                valid &= np.isnan(flags) | ((flags % 4) < 2)
        count = valid.sum(axis=0)
        update = count > best
        selected[update] = i
        best[update] = count[update]

    def build(signals):
        return [
            SignalPair(sv=label, p1=signals[shared[k]][0], l1=signals[shared[k]][1])
            for label, k in zip(labels, selected, strict=True)
        ]

    return build(r), build(b)


def _antenna_models(
    rover: xr.Dataset, base: xr.Dataset, antex: Path | str | list[dict[str, Any]] | None
) -> tuple[dict | None, dict | None]:
    if antex is None:
        return None, None
    if isinstance(antex, (Path, str)):
        models = [obs.attrs.get("antenna", "")[20:40].strip() for obs in (rover, base)]
        antex = load_antex(antex, models=models)
    left, right = receiver_antenna(antex, rover), receiver_antenna(antex, base)
    if left is None or right is None:
        raise ValueError("ANTEX needs a matching antenna and radome for both rover and base")
    return left, right


@dataclass(slots=True)
class _Station:
    code: np.ndarray
    phase: np.ndarray
    satellites: np.ndarray
    clock: np.ndarray
    elevation: np.ndarray
    usable: np.ndarray
    slips: np.ndarray


def _station(
    obs: xr.Dataset,
    nav: BroadcastEphemeris,
    pairs: list[SignalPair],
    rows: np.ndarray,
    position: np.ndarray,
    antenna: dict | None,
    *,
    apply_offsets: bool,
    apply_tropo: bool,
    max_age_s: float,
    selection: _Selection,
    max_gap_s: float | None,
) -> _Station:
    code = signal_values(obs, pairs, "p1")[rows]
    phase = signal_values(obs, pairs, "l1")[rows]
    arcs = phase_arcs(obs, pairs, max_gap_s=max_gap_s)
    # An intervening loss of lock at the faster receiver must also break
    # the pair's arc even if it occurred between synchronized observations.
    arc_id = np.cumsum(arcs.start, axis=0)[rows]
    slips = arcs.loss_of_lock[rows] | arcs.power_failure[rows]
    slips[1:] |= (arc_id[1:] != arc_id[:-1]) & arcs.valid[rows[:-1]]
    matched = obs.isel(time=rows)
    # The orbit calculation needs a single L1 code matrix. Its actual
    # per-satellite tracking labels are preserved on the output track.
    ranges = xr.Dataset(
        {"C1": (("time", "sv"), code)},
        coords={"time": matched.time, "sv": matched.sv},
    )
    if "time_residual_ps" in matched:
        ranges.coords["time_residual_ps"] = matched.time_residual_ps
    state = gps_transmit_states(
        ranges, nav, codes="C1", receiver_ecef_m=position, max_age_s=max_age_s, selection=selection
    )
    elevation = state.elevation_deg.values
    correction = np.zeros_like(code)
    if apply_offsets and ("antenna_delta_hen" in obs.attrs or antenna is not None):
        east, north, up = receiver_offset_enu(obs, antenna, "G01" if antenna else None)
        azimuth = state.azimuth_deg.values
        az, el = np.deg2rad(azimuth), np.deg2rad(elevation)
        correction += (east * np.sin(az) + north * np.cos(az)) * np.cos(el) + up * np.sin(el)
        if antenna is not None:
            correction -= _pcv_array(antenna, "G01", azimuth, elevation)
    if apply_tropo:
        altitude = ecef_to_lla(*position)[2]
        correction -= saastamoinen(np.maximum(elevation, 3.0), altitude)
    return _Station(
        code + correction,
        phase + correction / LAMBDA_L1,
        state.reception_frame_position.values,
        state.clock_bias_s.values,
        elevation,
        arcs.valid[rows] & state.valid.values,
        slips,
    )


def _solve(
    rover: _Station,
    base: _Station,
    xyz: np.ndarray,
    times: np.ndarray,
    labels: np.ndarray,
    tracker: SequentialRTK,
    elevation_mask_deg: float,
    outputs: dict[str, np.ndarray],
) -> None:
    # Each receiver's code implies its own emission time. Even colocated
    # stations can have different clock offsets and thus different satellite
    # coordinates. Express both ranges in the rover's satellite geometry.
    rover_at_base = np.linalg.norm(rover.satellites - xyz, axis=-1)
    base_at_base = np.linalg.norm(base.satellites - xyz, axis=-1)
    correction = _C * (rover.clock - base.clock) + (base_at_base - rover_at_base)
    code = rover.code + correction
    phase = rover.phase + correction / LAMBDA_L1
    valid = (
        rover.usable
        & base.usable
        & np.isfinite(correction)
        & (rover.elevation >= elevation_mask_deg)
        & (base.elevation >= elevation_mask_deg)
    )
    flagged = rover.slips | base.slips
    columns = {sv: i for i, sv in enumerate(labels)}
    for i, row in enumerate(times):
        keep = valid[i]
        if np.count_nonzero(keep) < 5:
            outputs["status"][row] = "insufficient_satellites"
            tracker.reset()
            continue
        try:
            result = tracker.update(
                labels[keep],
                code[i, keep],
                base.code[i, keep],
                phase[i, keep],
                base.phase[i, keep],
                rover.satellites[i, keep],
                cycle_slips=labels[flagged[i]],
            )
        except (RuntimeError, np.linalg.LinAlgError):
            outputs["status"][row] = "fit_failed"
            tracker.reset()
            continue

        status = (
            "fixed"
            if result["fixed_accepted"]
            else "partial"
            if result["partial_fixed"]
            else "float"
        )
        outputs["status"][row] = status
        outputs["position"][row] = result["rover_position"]
        outputs["position_sigma"][row] = np.sqrt(
            np.maximum(0, result["position_covariance"].diagonal())
        )
        for field in (
            "baseline",
            "ratio",
            "n_fixed",
            "carry_over_count",
            "reference_sv",
            "aborted",
        ):
            outputs[field][row] = result[field]
        if result["log_likelihood_ratio"] is not None:
            outputs["log_likelihood_ratio"][row] = result["log_likelihood_ratio"]
        outputs["used"][row] = keep
        for sv in result["slipped_svs"]:
            outputs["slipped"][row, columns[sv]] = True
        ref = columns[result["reference_sv"]]
        others = [columns[sv] for sv in result["other_svs"]]
        outputs["float_ambiguity"][row, ref] = 0
        outputs["float_ambiguity"][row, others] = result["ambiguities"]
        if result["n_fixed"]:
            outputs["integer_ambiguity"][row, ref] = 0
        outputs["integer_ambiguity"][row, others] = result["integer_ambiguities"]


def _allocate(n: int, m: int) -> dict[str, np.ndarray]:
    return {
        "position": np.full((n, 3), np.nan),
        "position_sigma": np.full((n, 3), np.nan),
        "baseline": np.full((n, 3), np.nan),
        "status": np.full(n, "no_base_epoch", dtype="U24"),
        "reference_sv": np.full(n, "", dtype="U3"),
        "ratio": np.full(n, np.nan),
        "log_likelihood_ratio": np.full(n, np.nan),
        "n_fixed": np.zeros(n, dtype=np.int32),
        "carry_over_count": np.zeros(n, dtype=np.int32),
        "aborted": np.zeros(n, dtype=bool),
        "used": np.zeros((n, m), dtype=bool),
        "slipped": np.zeros((n, m), dtype=bool),
        "float_ambiguity": np.full((n, m), np.nan),
        "integer_ambiguity": np.full((n, m), np.nan),
    }


def _track(
    obs: xr.Dataset,
    output: dict[str, np.ndarray],
    labels: np.ndarray,
    rover_pairs: list[SignalPair],
    base_pairs: list[SignalPair],
    attrs: dict,
) -> xr.Dataset:
    lat, lon, height = ecef_to_lla(*output["position"].T)
    output.update(latitude_deg=lat, longitude_deg=lon, height_m=height)
    output["n_used"] = output["used"].sum(axis=1)
    coords: dict[str, Any] = {"time": obs.time.values, "sv": labels, "ECEF": ["x", "y", "z"]}
    if "time_residual_ps" in obs:
        coords["time_residual_ps"] = ("time", obs.time_residual_ps.values, {"units": "ps"})
    for prefix, pairs in (("rover", rover_pairs), ("base", base_pairs)):
        coords[prefix + "_code"] = ("sv", [p.p1 for p in pairs])
        coords[prefix + "_phase"] = ("sv", [p.l1 for p in pairs])
    fields: dict[str, Any] = {}
    for key, values in output.items():
        if key in ("position", "baseline", "position_sigma"):
            fields[key] = (("time", "ECEF"), values, {"units": "m"})
        elif values.ndim == 2:
            unit = {"units": "cycles"} if key.endswith("ambiguity") else {}
            fields[key] = (("time", "sv"), values, unit)
        else:
            unit = {"units": "degrees"} if key.endswith("_deg") else {}
            if key == "height_m":
                unit = {"units": "m"}
            fields[key] = (("time",), values, unit)
    return xr.Dataset(fields, coords=coords, attrs=attrs)


def rtk_from_rinex(
    rover: _Source,
    base: _Source,
    nav: _Source | BroadcastEphemeris,
    *,
    base_position_ecef: tuple[float, float, float] | np.ndarray | None = None,
    epoch: int | None = None,
    code: str | None = None,
    elevation_mask_deg: float = 10.0,
    selection: _Selection = "nearest",
    exclude_lnav_conflicts: bool = False,
    respect_health_updates: bool = False,
    max_age_s: float = 7200.0,
    max_gap_s: float | None = None,
    sigma_pr: float = 0.5,
    sigma_phase: float = 0.005,
    ratio_threshold: float = 3.0,
    min_likelihood_ratio: float = 10_000.0,
    min_lock_to_fix: int = 2,
    partial_history: bool = False,
    apply_tropo: bool = True,
    apply_offsets: bool = True,
    antex: Path | str | list[dict[str, Any]] | None = None,
) -> xr.Dataset:
    """Estimate short GPS L1 baselines from rover OBS, base OBS and broadcast NAV.

    Supply paths or loaded datasets in GPS time. The two receivers must
    share exact observation labels including any picosecond remainders.
    Unequal sampling rates are supported. Missing base epochs remain on
    the rover axis as `no_base_epoch`. Supply observations loaded with
    `useindicators=True` to retain receiver loss-of-lock flags. Files are
    opened with indicators automatically.

    Parameters
    ----------
    rover, base, nav:
        RINEX paths or loaded datasets in GPS time. Both stations can
        share a reusable LNAV :class:`BroadcastEphemeris` as ``nav``.
    base_position_ecef:
        Surveyed base XYZ in metres. Defaults to the base RINEX header,
        which is often approximate. Its absolute error propagates to
        the rover coordinates. The rover header is used only for signal
        geometry, antenna offsets and atmospheric corrections.
    epoch:
        Optional zero-based rover index, with negatives counting from the end.
        Processes preceding synchronized observations to establish lock,
        returning the requested epoch with a length-one time dimension.
    code:
        GPS L1 code such as `"C1C"`. By default each satellite keeps the
        same matched signal with the greatest joint code and phase coverage.
        Legacy `C1/L1` and `P1/L1` are treated as C/A and P respectively.
    elevation_mask_deg, selection, max_age_s:
        Require both links above the elevation mask. The ephemeris policy
        and age limit follow :func:`rinexpy.gps_transmit_states`. Each
        receiver's transmission time, satellite clock and Earth rotation
        are evaluated independently before differencing.
    respect_health_updates:
        Require ``selection="available"`` and retire earlier models after
        an unhealthy transmission. For a prebuilt index, enable this
        option when building the index.
    exclude_lnav_conflicts:
        Apply the offline archive check described in :func:`gps_transmit_states`.
        This can use later messages even with ``selection="available"``.
    max_gap_s:
        Break carrier arcs after a gap at either station. The default
        is 1.5 times each receiver's median sampling interval.
    sigma_pr, sigma_phase:
        Independent code and phase noise per receiver, both in metres.
    ratio_threshold, min_likelihood_ratio, min_lock_to_fix:
        Passed to :class:`rinexpy.rtk.SequentialRTK`. This driver defaults
        to an additional 10,000 likelihood ratio between the best and
        second integer hypotheses. Set it to 1 for ratio-only full fixing.
        The stricter gate can reduce fixed coverage. Neither gate guarantees
        correct integers. Multipath, unmodelled atmosphere, time-correlated
        errors and underestimated noise can all produce false fixes.
    partial_history:
        When fixing only a subset, also condition the position on past
        float estimates of the other continuous ambiguities. This helps
        with independent range noise but can propagate a changing
        differential atmospheric bias along longer baselines.
    apply_tropo:
        Remove differential Saastamoinen delay using approximate heights
        and a standard atmosphere. The correction uses at least 3 degrees.
    apply_offsets, antex:
        By default project the surveyed antenna H/E/N offset at each site
        when present. A missing offset is assumed zero. An optional ANTEX
        path or calibration list requires both station models, radomes
        and surveyed offsets. It adds GPS L1 receiver phase centre offsets
        and variations assuming level, north-aligned antennas. Without
        calibration, differential phase centre biases remain.

    Returns
    -------
    xarray.Dataset
        ECEF `position`, rover-minus-base `baseline` and conditional
        `position_sigma` in metres. `status` is `fixed` for a complete
        integer set, `partial` for a subset, `float` otherwise, or a
        failure reason with NaN position. `n_fixed` counts independent
        constrained differences. Ambiguities are relative to `reference_sv`.
        `ratio` is zero when the solver reused previous integers without
        a fresh search. `slipped` identifies affected rows used by the fit.
        The reported uncertainties assume selected integers are correct,
        a known base and independent receiver noise. This short-baseline
        model does not estimate differential ionospheric delay.
    """
    if not 0 <= elevation_mask_deg < 90:
        raise ValueError("elevation_mask_deg must be in [0, 90)")
    if selection not in ("nearest", "available") or not np.isfinite(max_age_s) or max_age_s < 0:
        raise ValueError("invalid navigation selection or max_age_s")
    if antex is not None and not apply_offsets:
        raise ValueError("ANTEX corrections require apply_offsets=True")
    with ExitStack() as stack:
        left = _observations(stack, rover)
        right = _observations(stack, base)
        if not isinstance(nav, (xr.Dataset, BroadcastEphemeris)):
            nav = stack.enter_context(
                rinexnav(nav, use="G", records=Path(nav).suffix.lower() != ".nc")
            )
        _require_gps_time(nav.attrs.get("time_system"), "RTK navigation")
        nav = _lnav_index(nav, selection, exclude_lnav_conflicts, respect_health_updates)
        if base_position_ecef is None:
            base_position_ecef = right.attrs.get("position")
        xyz = _xyz(base_position_ecef, "base_position_ecef")
        if not xyz.any():
            raise ValueError("base_position_ecef must be nonzero")
        guess = _xyz(left.attrs.get("position", xyz), "rover approximate position")
        if not guess.any():
            guess = xyz
        tracker = SequentialRTK(
            tuple(xyz.tolist()),
            wavelength=LAMBDA_L1,
            sigma_pr=sigma_pr,
            sigma_phase=sigma_phase,
            ratio_threshold=ratio_threshold,
            min_likelihood_ratio=min_likelihood_ratio,
            min_lock_to_fix=min_lock_to_fix,
            partial_history=partial_history,
        )

        labels, jr, jb = np.intersect1d(left.sv.values, right.sv.values, return_indices=True)
        gps = np.array([bool(re.fullmatch(r"G\d{2}", str(sv))) for sv in labels], dtype=bool)
        labels = labels[gps]
        if not labels.size:
            raise ValueError("observations share no GPS satellites")
        left, right = left.isel(sv=jr[gps]), right.isel(sv=jb[gps])
        _, ir, ib = np.intersect1d(
            _epochs(left), _epochs(right), assume_unique=True, return_indices=True
        )
        n = left.sizes["time"]
        if epoch is not None:
            if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)):
                raise ValueError("epoch must be an integer rover observation index")
            if not -n <= epoch < n:
                raise IndexError(f"epoch {epoch} outside the {n} rover observations")
            n = int(epoch) % n + 1
        rover_pairs, base_pairs = _pairs(left, right, ir, ib, code)
        selected = ir < n
        ir, ib = ir[selected], ib[selected]
        antennas = _antenna_models(left, right, antex)
        outputs = _allocate(n, len(labels))
        if ir.size:
            r, b = (
                _station(
                    obs,
                    nav,
                    pairs,
                    rows,
                    position,
                    antenna,
                    apply_offsets=apply_offsets,
                    apply_tropo=apply_tropo,
                    max_age_s=max_age_s,
                    selection=selection,
                    max_gap_s=max_gap_s,
                )
                for obs, pairs, rows, position, antenna in (
                    (left, rover_pairs, ir, guess, antennas[0]),
                    (right, base_pairs, ib, xyz, antennas[1]),
                )
            )
            _solve(r, b, xyz, ir, labels, tracker, elevation_mask_deg, outputs)
        attrs = {
            "time_system": "GPS",
            "base_position_ecef": xyz.tolist(),
            "selection": selection,
            **_audit_attrs(nav),
            "wavelength": LAMBDA_L1,
            "sigma_pr": sigma_pr,
            "sigma_phase": sigma_phase,
            "ratio_threshold": ratio_threshold,
            "min_likelihood_ratio": min_likelihood_ratio,
            "min_lock_to_fix": min_lock_to_fix,
            "partial_history": int(partial_history),
            "apply_tropo": int(apply_tropo),
            "apply_offsets": int(apply_offsets),
            "antex": int(antex is not None),
        }
        track = _track(left.isel(time=slice(n)), outputs, labels, rover_pairs, base_pairs, attrs)
        return track if epoch is None else track.isel(time=[n - 1])


__all__ = ["rtk_from_rinex"]
