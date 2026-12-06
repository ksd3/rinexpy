"""Check GPS LNAV and CNAV range errors against final SP3 orbits and clocks.

One day of Cases A to D in Montenbruck and Steigenberger (2025), Table 2 and
Eqs. (1)-(4), GPS Solutions 29:33. Use BRD4 RINEX 4 records from both
sides of midnight because file dates describe reference epochs and a
message may first be transmitted on another day.

    uv run python benchmarks/check_gps_sisre.py \
        COD0MGXFIN_20241000000_01D_05M_ORB.SP3.gz \
        igs20_2290.atx igs20_2303.atx BRD400DLR_S_2024*.rnx.gz \
        --case all --dcb CAS0OPSRAP_20241000000_01D_01D_DCB.BIA.gz

Download the three adjacent days and two ANTEX models. Use either
reference SP3 file. The publication used CODE MGEX final products.
Omit --case and --dcb to check only Case B.

https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2024/099/BRD400DLR_S_20240990000_01D_MN.rnx.gz
https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2024/100/BRD400DLR_S_20241000000_01D_MN.rnx.gz
https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2024/101/BRD400DLR_S_20241010000_01D_MN.rnx.gz
https://files.igs.org/pub/station/general/pcv_archive/igs20_2290.atx
https://files.igs.org/pub/station/general/pcv_archive/igs20_2303.atx
https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2024/COD0MGXFIN_20241000000_01D_05M_ORB.SP3.gz
https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSFIN_20241000000_01D_15M_ORB.SP3.gz
https://igs.bkg.bund.de/root_ftp/IGS/products/2309/CAS0OPSRAP_20241000000_01D_01D_DCB.BIA.gz

Conventions and limitations
---------------------------
Assume WGS84(G2296) and IGS20 are aligned through ITRF2020. No Helmert
fit is made. The example covers their overlapping dates. Use GPS time
and a single final SP3 day with center-of-mass positions. Drop any extra
epoch at the next midnight. Exclude SP3 predictions, flagged maneuvers
and clock events from the corresponding measurements.

The GPS control segment adopted igs20_2290.atx for ionosphere-free
L1/L2 phase center offsets in January 2024. Use the precise ANTEX
catalogue's dates and PRNs to find the corresponding spacecraft (SVN)
in this older antenna model. Remove its ECEF offset from the broadcast
antenna position. Both clocks refer to antenna models.
Check the broadcast and precise offsets agree, so the same clock
reference change cancels in their difference. Use nominal yaw steering,
ignoring yaw turns, eclipses, phase variations and polar motion. Verify
the appropriate ANTEX files for other products or dates.

Use the L1/L2 P(Y) clock reference. Case B (LNAV) needs no TGD change.
Case A uses L1 C/A with LNAV and only TGD. Case C uses CNAV L1 C/A
with TGD and inter-signal correction. Case D combines CNAV L1 C/A
and L2C (M+L). Compare against satellite DSBs from CAS, using C1C,
C2X, C1W and C2W. No atmosphere or receiver terms enter these errors.
Cases C and D cover only satellites transmitting eligible CNAV records.

The periodic relativistic term is already included in broadcast_state.
Add it to the precise clock, then remove the epoch mean clock difference.
Use the paper's two-degree weights on all finite differences, including
outliers. The default selects latest eligible, healthy transmissions
within two hours of Toe. This emulates availability in the archive.
Individual receivers may decode different messages. Results measure
agreement with the chosen reference, with no claim of absolute accuracy
or reproduction of the paper's monthly statistics.

https://doi.org/10.1007/s10291-024-01793-6
https://earth-info.nga.mil/index.php?action=gnss&dir=gnss
https://igs.org/wg/reference-frame/
https://files.igs.org/pub/resource/pubs/GuidetoUsingIGSProducts.pdf#page=17
https://www.gps.gov/sites/default/files/2025-07/IS-GPS-200N.pdf#page=194
https://files.igs.org/pub/data/format/sinex_bias_100.pdf#page=16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy.multifreq import F1, F2

_C = 299_792_458.0
_GPS = ("BLOCK IIA", "BLOCK IIF", "BLOCK IIIA", "BLOCK IIR-A", "BLOCK IIR-B", "BLOCK IIR-M")
_Antennas = list[dict[str, Any]]
_Selection = Literal["available", "nearest"]
_DIMS = ("time", "sv")
_Case = Literal["A", "B", "C", "D"]
_SIGNALS: dict[_Case, str] = {
    "A": "LNAV L1 C/A",
    "B": "LNAV L1/L2 P(Y)",
    "C": "CNAV L1 C/A",
    "D": "CNAV L1 C/A + L2C",
}


def _message(case: _Case) -> Literal["LNAV", "CNAV"]:
    return "CNAV" if case in ("C", "D") else "LNAV"


def _relativity(times: np.ndarray, position_m: np.ndarray) -> np.ndarray:
    """IGS Guide Eq. (27) in seconds, -2 r.v / c² = -d(|r|²)/dt / c².

    The radius is invariant to Earth rotation. Differentiate its square
    with a degree-eight local polynomial. Shift the stencil near the
    endpoints. Any missing orbit sample invalidates the whole stencil.
    """
    steps = np.diff(times.astype("datetime64[ns]")).astype(np.int64)
    if times.size < 9 or not 0 < steps[0] <= 900_000_000_000 or np.any(steps != steps[0]):
        raise ValueError("need at least nine regularly spaced epochs at 15 minutes or finer")
    x = np.arange(9)
    # The weights reproduce the first derivative of 1, x, ..., x^8
    # at zero when shifted by the location of the evaluation epoch.
    weights = np.array(
        [np.linalg.solve(np.vander(x - i, increasing=True).T, np.eye(9)[1]) for i in x]
    )
    row = np.arange(times.size)
    start = np.clip(row - 4, 0, times.size - 9)
    squared = np.sum(position_m * position_m, axis=-1)
    delta = squared[start[:, None] + x] - squared[:, None]
    slope = np.einsum("ij,ijk->ik", weights[row - start], delta)
    return -slope / (steps[0] * 1e-9 * _C**2)


def _assignments(broadcast: _Antennas, precise: _Antennas) -> _Antennas:
    """Assign a fixed per-vehicle antenna model to the current PRN schedule.

    For instance, SVN G049 was reassigned to G01 in April 2024 after
    SVN G063. The earlier ANTEX includes the correct G049 calibration
    under historical PRNs. Only transfer offsets if unique for the SVN.
    """
    models: dict[str, dict[str, Any]] = {}
    signatures: dict[str, tuple[float, ...]] = {}
    for entry in broadcast:
        svn = entry.get("svn")
        bands = entry["frequencies"]
        if not svn or "G01" not in bands or "G02" not in bands:
            continue
        signature = tuple(
            bands[band][field] for band in ("G01", "G02") for field in ("north", "east", "up")
        )
        if svn in signatures and signatures[svn] != signature:
            raise ValueError(f"{svn} has time-dependent offsets in the fixed antenna model")
        signatures[svn] = signature
        models[svn] = entry

    entries = []
    for current in precise:
        model = models.get(current.get("svn", ""))
        if model is None:
            continue
        if model.get("cospar") and current.get("cospar") and current["cospar"] != model["cospar"]:
            raise ValueError(f"inconsistent COSPAR identifiers for {current['svn']}")
        entries.append({**current, "frequencies": model["frequencies"]})
    return entries


def _antenna_offset(ref: xr.Dataset, broadcast: _Antennas, precise: _Antennas) -> np.ndarray:
    """Common L1/L2 ECEF phase center offset from the center of mass."""
    # A terrestrial location is needed for the receiver-specific PCV
    # output. The offset used here is independent of that location.
    offsets = [
        rp.gps_antenna_corrections(ref, models, [6378137, 0, 0]).offset_ecef_m.values
        for models in (_assignments(broadcast, precise), precise)
    ]
    common = np.isfinite(offsets[0]).all(axis=-1) & np.isfinite(offsets[1]).all(axis=-1)
    if not np.allclose(offsets[0][common], offsets[1][common], rtol=0, atol=1e-9):
        raise ValueError("different antenna offsets require an explicit clock reference change")
    return np.where(common[..., None], offsets[0], np.nan)


def _reference(product: xr.Dataset) -> tuple[xr.Dataset, np.ndarray]:
    """Take a GPS day and add periodic relativity to the precise clocks."""
    if product.attrs.get("coord_sys") != "IGS20" or product.attrs.get("time_system") != "GPS":
        raise ValueError("expected IGS20 positions in GPS time")
    if product.position.attrs.get("units") != "km" or product.clock.attrs.get("units") != "us":
        raise ValueError("expected SP3 positions in km and clocks in us")
    times = product.time.values
    if (
        not times.size
        or not product.sizes["sv"]
        or not np.all(np.char.startswith(product.sv.values.astype(str), "G"))
    ):
        raise ValueError("expected SP3 epochs and GPS satellites")
    day = times[0].astype("datetime64[D]")
    if not np.datetime64("2024-01-07") <= day < np.datetime64("2025-02-02"):
        raise ValueError("this example assumes the overlapping WGS84(G2296) and IGS20 period")
    boundary = day + np.timedelta64(1, "D")
    if times[-1] > boundary:
        raise ValueError("expected a single SP3 day")
    ref = product.isel(time=slice(None, -1 if times[-1] == boundary else None)).sortby("sv")
    ref = ref.copy(deep=False)
    orbit_ok = ~(ref.orbit_predicted | ref.orbit_maneuver) & (ref.position != 0).any("ECEF")
    ref["position"] = ref.position.where(orbit_ok).transpose(*_DIMS, "ECEF")
    rel = _relativity(ref.time.values, ref.position.values * 1000)
    missing = (ref.clock >= 999999) & (ref.clock < 1000000)
    clocks = (
        ref.clock.where(~(ref.clock_predicted | ref.clock_event | missing)).transpose(*_DIMS).values
    )
    ref["clock"] = _DIMS, clocks * 1e-6 + rel, {"units": "s"}
    return ref, rel


def _conflicts(nav: xr.Dataset) -> list[str]:
    """Report contradictory issues and satellite identification problems."""
    audit = rp.BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    reports = [
        f"{item.sv} {item.toc} IODE {item.iode}, IODC {item.iodc}, "
        f"transmissions {', '.join(map(str, item.transmission_times))}, "
        f"differing {', '.join(item.fields)}"
        for item in audit.lnav_conflicts or ()
    ]
    for group in audit.lnav_orbit_collisions or ():
        copies = zip(group.satellites, group.toe, group.transmission_times, strict=True)
        details = [f"{sv} Toe {toe} transmitted {tx}" for sv, toe, tx in copies]
        reports.append(f"identical orbital parameters for {', '.join(details)}")
    return reports


def _delays(
    case: _Case,
    state: dict[str, np.ndarray],
    ref: xr.Dataset,
    dcb: rp.BiasIndex | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Broadcast and precise signal delays in seconds relative to L1/L2 P(Y).

    IS-GPS-200N §§20.3.3.3.3.2 and 30.3.3.3.1.1.1-2 give the broadcast
    clock corrections. Bias-SINEX 1.00 Eqs. (7), (11) and (13) relate
    signed differential delays to ionosphere-free reference clocks.
    """
    if case == "B":
        zeros = np.zeros_like(state["clock_bias_s"])
        return zeros, zeros
    if dcb is None or dcb.time_system not in ("G", "GPS", "GPST"):
        raise ValueError("cases A, C and D need satellite DSBs in GPS time")

    def difference(first: str, second: str) -> np.ndarray:
        # Missing Bias-SINEX epochs and signals must stay NaN. A measured
        # zero is a valid correction. Receiver biases do not enter SISRE.
        return (
            np.column_stack(
                [
                    dcb.values(ref.time.values, prn=sv, obs1=first, obs2=second)
                    for sv in ref.sv.values
                ]
            )
            / _C
        )

    k1 = F1**2 / (F1**2 - F2**2)
    k2 = 1 - k1
    bce = state["tgd_s"]
    l1 = difference("C1C", "C1W")
    if case == "D":
        # Change both components of the dual-frequency clock datum.
        # The published L2 differential is in the opposite order.
        bce = bce - k1 * state["isc_l1ca_s"] - k2 * state["isc_l2c_s"]
        precise = k1 * l1 - k2 * difference("C2W", "C2X")
    else:
        if case == "C":
            bce = bce - state["isc_l1ca_s"]
        precise = l1 + k2 * difference("C1W", "C2W")
    return bce, precise


def evaluate(
    nav: xr.Dataset,
    product: xr.Dataset,
    broadcast_antex: _Antennas,
    precise_antex: _Antennas,
    *,
    selection: _Selection = "available",
    case: _Case = "B",
    exclude_lnav_conflicts: bool = False,
    respect_health_updates: bool = False,
    dcb: rp.BiasIndex | None = None,
) -> xr.Dataset:
    """Return the requested case on the supplied daily GPS SP3 grid in metres."""
    if case not in _SIGNALS:
        raise ValueError("expected case A, B, C or D")
    ref, rel = _reference(product)
    offset = _antenna_offset(ref, broadcast_antex, precise_antex)
    eph = rp.BroadcastEphemeris(
        nav,
        message_type=_message(case),
        exclude_lnav_conflicts=exclude_lnav_conflicts and _message(case) == "LNAV",
        respect_health_updates=respect_health_updates,
        cnav_health_bands=("L1", "L2") if case == "D" else None,
    )
    state = eph.state(
        ref.sv.values,
        ref.time.values[:, None],
        selection=selection,
        healthy_only=True,
        max_age_s=7200,
        velocity=True,
    )
    valid = state["valid"]
    calibrated = np.isfinite(offset).all(axis=-1)
    positions = state["position_m"] - offset
    broadcast_delay, precise_delay = _delays(case, state, ref, dcb)
    precise_clock = ref.clock.values
    ref["clock"] = _DIMS, precise_clock - precise_delay, {"units": "s"}
    clock = np.where(calibrated, state["clock_bias_s"] - broadcast_delay, np.nan)
    candidate = xr.Dataset(
        {
            "position": ((*_DIMS, "ECEF"), positions, {"units": "m"}),
            "clock": (_DIMS, clock, {"units": "s"}),
        },
        coords={"time": ref.time, "sv": ref.sv, "ECEF": ["x", "y", "z"]},
        # WGS84(G2296) is assumed aligned to IGS20 in this date interval.
        attrs={"coord_sys": "IGS20", "time_system": "GPS", "agency": _SIGNALS[case]},
    )
    diff = rp.compare_orbits(ref, candidate, align_clock="constellation")
    errors = rp.sisre(diff, weights="gps_2deg")
    result = xr.merge([diff, errors])
    result.attrs.update(
        case=case,
        selection=selection,
        respect_health_updates=int(respect_health_updates),
        excluded_lnav_issues=len(eph.lnav_conflicts or ()),
        excluded_lnav_collisions=len(eph.lnav_orbit_collisions or ()),
        frame_assumption="WGS84(G2296) aligned with IGS20",
    )
    # Compare the precise finite difference with the independent analytic
    # broadcast velocity. Agreement depends on orbit quality.
    dot = np.sum(state["position_m"] * state["velocity_m_per_s"], axis=-1)
    check = -2 * dot / _C - rel * _C
    result["relativity_check"] = _DIMS, check, {"units": "m"}
    result["age_s"] = _DIMS, state["age_s"], {"units": "s"}
    result["broadcast_available"] = _DIMS, valid
    result["reference_available"] = _DIMS, np.isfinite(ref.position.values).all(axis=-1)
    result["calibrated"] = _DIMS, calibrated
    result["clock_available"] = _DIMS, np.isfinite(precise_clock)
    result["broadcast_delay"] = _DIMS, broadcast_delay, {"units": "s"}
    result["precise_delay"] = _DIMS, precise_delay, {"units": "s"}
    return result


_REASONS = {
    "no_broadcast": "no eligible healthy broadcast within two hours",
    "no_reference": "missing or flagged SP3 orbit",
    "no_antenna": "missing antenna calibration or attitude",
    "no_clock": "missing SP3 clock, clock flag or relativity stencil",
    "no_tgd_isc": "missing broadcast TGD or ISC",
    "no_dsb": "missing precise signal bias",
    "no_datum_frame": "insufficient clock datum or orbit frame",
}


def skip_counts(result: xr.Dataset) -> dict[str, int]:
    """Count each absent combined sample once, under its first exclusion."""
    remaining = np.ones(result.sisre.shape, bool)
    skipped = {}
    for field, good in (
        ("no_broadcast", result.broadcast_available.values),
        ("no_reference", result.reference_available.values),
        ("no_antenna", result.calibrated.values),
        ("no_clock", result.clock_available.values),
        ("no_tgd_isc", np.isfinite(result.broadcast_delay.values)),
        ("no_dsb", np.isfinite(result.precise_delay.values)),
        ("no_datum_frame", np.isfinite(result.sisre.values)),
    ):
        skipped[field] = int(np.sum(remaining & ~good))
        remaining &= good
    return skipped


def _report(result: xr.Dataset) -> None:
    n = result.sisre.size
    case = result.attrs["case"]
    print(f"Case {case}  {_SIGNALS[case]}")
    print(
        f"{n:,} samples, {result.attrs['frame_assumption']}, selection={result.attrs['selection']}"
    )
    if result.attrs.get("respect_health_updates"):
        print("Older broadcasts expire when a transmission fails the health checks.")
    missing = result.sv.values[~result.broadcast_available.values.any(axis=0)]
    if missing.size:
        print("No eligible broadcasts for", " ".join(missing))
    for field, count in skip_counts(result).items():
        print(f"  {count:6,} skipped for {_REASONS[field]}")
    used = np.isfinite(result.sisre.values)
    for name in (
        "radial",
        "along_track",
        "cross_track",
        "clock_difference",
        "relativity_check",
        "orbit_only",
        "sisre",
    ):
        values = result[name].values
        finite = values[np.isfinite(values)]
        if finite.size:
            print(f"  {name:18} {finite.size:6,} valid, RMS {np.sqrt(np.mean(finite**2)):.6f} m")
    if not used.any():
        raise ValueError("no usable SISRE samples")
    values = result.sisre.values
    i, j = np.unravel_index(np.nanargmax(values), values.shape)
    print(
        f"  SISRE p95 {np.nanpercentile(values, 95):.6f} m, max {values[i, j]:.6f} m "
        f"at {result.sv.values[j]} {result.time.values[i]} GPST"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("broadcast_antex", type=Path)
    parser.add_argument("precise_antex", type=Path)
    parser.add_argument("navigation", type=Path, nargs="+")
    parser.add_argument(
        "--exclude-lnav-conflicts",
        action="store_true",
        help="offline exclusion of all contradictory copies of an LNAV issue",
    )
    parser.add_argument(
        "--respect-health-updates",
        action="store_true",
        help="stop using a prior healthy message after a health failure",
    )
    parser.add_argument("--case", choices=[*_SIGNALS, "all"], default="B")
    parser.add_argument("--dcb", type=Path, help="CAS differential biases for cases A, C and D")
    parser.add_argument(
        "--selection",
        choices=("available", "nearest"),
        default="available",
        help="nearest is an offline diagnostic and can use future messages",
    )
    args = parser.parse_args()
    if args.respect_health_updates and args.selection != "available":
        parser.error("--respect-health-updates requires --selection available")
    if args.case != "B" and args.dcb is None:
        parser.error("provide --dcb for cases A, C and D")
    dcb = rp.BiasIndex(rp.read_bsx(args.dcb)) if args.dcb else None
    cases: list[_Case] = list(_SIGNALS) if args.case == "all" else [args.case]
    messages = {_message(case) for case in cases}
    product = rp.load_sp3(args.reference, use="G", mask_missing=True, include_flags=True)
    inputs = [
        rp.rinexnav(path, use="G", records=True, message_types=messages) for path in args.navigation
    ]
    nav = xr.concat(inputs, dim="record", data_vars="minimal", coords="minimal", compat="override")
    print(f"{args.reference.name} with {nav.sizes['record']:,} GPS records")
    policy = "excluded" if args.exclude_lnav_conflicts else "retained"
    for conflict in _conflicts(nav):
        print(f"Conflicting LNAV records {policy} for {conflict}")
    broadcast = rp.load_antex(args.broadcast_antex, models=_GPS)
    precise = rp.load_antex(args.precise_antex, models=_GPS)
    for case in cases:
        result = evaluate(
            nav,
            product,
            broadcast,
            precise,
            selection=args.selection,
            case=case,
            dcb=dcb,
            exclude_lnav_conflicts=args.exclude_lnav_conflicts,
            respect_health_updates=args.respect_health_updates,
        )
        if case == cases[0] and product.sizes["time"] > result.sizes["time"]:
            print("Omitted next midnight boundary epoch")
        _report(result)


if __name__ == "__main__":
    main()
