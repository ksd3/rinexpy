"""Compare broadcast states with an independent, uniformly sampled GPS-time SP3.

Example products for 9 April 2024 (save both files locally):

- https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2024/100/BRD400DLR_S_20241000000_01D_MN.rnx.gz
- https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2024/COD0MGXFIN_20241000000_01D_05M_ORB.SP3.gz

Run with ``uv run python benchmarks/check_broadcast_sp3.py BRD400...gz COD0...gz``.
The first input is a RINEX 4 NAV file. The second is a GPS-time SP3 orbit.
The script does no downloads. It retains every clock-epoch broadcast for
shared satellites, including repeated messages and unhealthy rows. At
arbitrary epochs it uses the state selector's default health policy.
GLONASS queries convert the precise product's GPST grid to UTC using the
NAV leap-second count (or --gps-utc). Use products from a single UTC
offset interval.

The rates use centered differences of nine precise orbit positions. Range
rate is geometric at a fixed ECEF site, before satellite clock and signal
light-time corrections. Broadcast positions can refer to antenna phase
centers while precise products can refer to centers of mass. No satellite
antenna offset, terrestrial frame or subsecond timescale adjustment is
applied. Differences are product comparisons, not strict numerical errors.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

from rinexpy import BroadcastEphemeris, interpolate_sp3, keplerian2ecef, load_sp3, rinexheader
from rinexpy.broadcast import GlonassEphemeris
from rinexpy.nav4 import rinexnav4

_SITE_M = np.array([-1268265.0, -4725384.0, 4075610.0])


def _rate(samples: np.ndarray, step_s: float) -> np.ndarray:
    """Eighth-order centered first derivative, excluding four epochs at each end."""
    result = np.zeros_like(samples[4:-4])
    for distance, weight in enumerate((672, -168, 32, -3), 1):
        before = samples[4 - distance : len(samples) - 4 - distance]
        after = samples[4 + distance : len(samples) - 4 + distance]
        result += weight * (after - before)
    return result / (840 * step_s)


def _summary(label: str, errors: np.ndarray) -> None:
    finite = errors[np.isfinite(errors)]
    if finite.size:
        p50, p95, maximum = np.percentile(finite, [50, 95, 100])
        print(f"{label:36} {finite.size:7,d} {p50:10.4f} {p95:10.4f} {maximum:11.4f}")


def _clock_epochs(nav: xr.Dataset, sp3: xr.Dataset, step_s: float, gps_utc: int) -> None:
    """Check positions at Toc, using GPS/GAL/QZS labels as GPST to integer seconds."""
    labels = nav.sv.values
    xyz = np.stack(keplerian2ecef(nav), axis=1)
    # RINEX 3.05 sections 4.1.2-4.1.5 specify the respective time systems.
    for system, offset in (("G", 0), ("R", gps_utc), ("E", 0), ("C", 14), ("J", 0)):
        mask = (labels.astype("U1") == system) & np.isin(labels, sp3.sv.values)
        if not mask.any():
            continue
        gps_times = nav.time.values[mask] + np.timedelta64(offset, "s")
        dates, i = np.unique(gps_times, return_inverse=True)
        satellites, j = np.unique(labels[mask], return_inverse=True)
        precise = interpolate_sp3(sp3.sel(sv=satellites), dates, extrapolate=False, max_gap=step_s)
        matched = precise.position.values[i, j] * 1000
        errors = np.linalg.norm(xyz[mask] - matched, axis=1)
        _summary(f"{system} at broadcast clock epoch [m]", errors)


def _compare_states(
    label: str,
    state: dict[str, np.ndarray],
    positions_m: np.ndarray,
    step_s: float,
    labels: np.ndarray,
    times: np.ndarray,
) -> None:
    errors = np.linalg.norm(state["position_m"] - positions_m, axis=-1)
    if not np.isfinite(errors).any():
        return
    velocity = state["velocity_m_per_s"][4:-4]
    los = state["position_m"][4:-4] - _SITE_M
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    radial = np.sum(los * velocity, axis=-1)
    ranges = np.linalg.norm(positions_m - _SITE_M, axis=-1)
    _summary(label + " XYZ [m]", errors[4:-4])
    _summary(
        label + " velocity [mm/s]",
        np.linalg.norm(velocity - _rate(positions_m, step_s), axis=-1) * 1000,
    )
    _summary(label + " range rate [mm/s]", np.abs(radial - _rate(ranges, step_s)) * 1000)
    i, j = np.unravel_index(np.nanargmax(errors), errors.shape)
    print(f"  Full-span maximum {errors[i, j]:.3f} m at {labels[j]} {times[i]} GPST")


def _states(nav: xr.Dataset, sp3: xr.Dataset, step_s: float, gps_utc: int) -> None:
    """Check GPS and GLONASS at the SP3 product's regularly sampled epochs."""
    policies: tuple[Literal["nearest", "available"], ...] = ("nearest", "available")
    for system in ("G", "R"):
        subset = sp3.isel(sv=sp3.sv.values.astype("U1") == system)
        if not subset.sizes["sv"]:
            continue
        labels, times = subset.sv.values, subset.time.values
        positions = subset.position.values * 1000

        if system == "R":
            fdma = GlonassEphemeris(nav)
            utc = times[:, None] - np.timedelta64(gps_utc, "s")
            for policy in policies:
                state = fdma.state(labels, utc, selection=policy)
                _compare_states(f"FDMA {policy}", state, positions, step_s, labels, times)
        else:
            messages: tuple[Literal["LNAV", "CNAV", "CNV2"], ...] = ("LNAV", "CNAV", "CNV2")
            for message in messages:
                gps = BroadcastEphemeris(nav, message_type=message)
                for policy in policies:
                    state = gps.state(labels, times[:, None], selection=policy, velocity=True)
                    _compare_states(f"{message} {policy}", state, positions, step_s, labels, times)


def _conflicting_uploads(nav: xr.Dataset) -> None:
    """Identify repeated GPS issues with different numerical parameters."""
    if "IODE" not in nav:
        return
    seen: dict[tuple[str, np.datetime64, float], int] = {}
    gps = (nav.sv.values.astype("U1") == "G") & (nav.message_type.values == "LNAV")
    fields = {key: nav[key].values for key in nav.data_vars if key != "TransTime"}
    for row in np.flatnonzero(gps):
        key = nav.sv.values[row], nav.time.values[row], fields["IODE"][row]
        first = seen.setdefault(key, int(row))
        if first == row:
            continue
        changed = [
            f"{name} {column[first]:.12g} -> {column[row]:.12g}"
            for name, column in fields.items()
            if column[first] != column[row]
            and not (np.isnan(column[first]) and np.isnan(column[row]))
        ]
        if changed:
            print(f"  Conflicting {key[0]} {key[1]} IODE {key[2]:g}  {', '.join(changed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nav", type=Path)
    parser.add_argument("sp3", type=Path)
    parser.add_argument(
        "--gps-utc", type=int, help="GPS minus UTC seconds, overriding the NAV header"
    )
    args = parser.parse_args()
    nav = rinexnav4(args.nav, records=True)
    sp3 = load_sp3(args.sp3, mask_missing=True)
    if sp3.attrs.get("time_system") != "GPS":
        parser.error("SP3 must explicitly use GPS time")
    steps = np.diff(sp3.time.values) / np.timedelta64(1, "s")
    if len(steps) < 8 or steps[0] <= 0 or not np.all(steps == steps[0]):
        parser.error("SP3 must have at least nine equally spaced, increasing epochs")
    if not np.intersect1d(nav.sv.values, sp3.sv.values).size:
        parser.error("input products have no satellite in common")
    offset = args.gps_utc
    if offset is None:
        leap = str(rinexheader(args.nav).get("LEAP SECONDS", ""))[:6].strip()
        if not leap and "R" in nav.attrs["svtype"]:
            parser.error("supply --gps-utc for GLONASS when the header lacks LEAP SECONDS")
        offset = int(leap or 0)
    if nav.time.values.min() > sp3.time.values[-1] or (
        nav.time.values.max() + np.timedelta64(max(14, offset), "s") < sp3.time.values[0]
    ):
        parser.error("input products do not overlap in time")
    print(f"{'Comparison':36} {'Rows':>7} {'Median':>10} {'p95':>10} {'Max':>11}")
    _clock_epochs(nav, sp3, steps[0], offset)
    _states(nav, sp3, steps[0], offset)
    _conflicting_uploads(nav)


if __name__ == "__main__":
    main()
