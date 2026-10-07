"""Check code-leveled GPS slant TEC against CODE ionosphere maps.

Example for 19 July 2018, using local receiver and navigation files:

    uv run python examples/12_slant_tec.py *2018200*MO.crx.gz \
        --nav BRDC00IGS_R_20182000000_01D_MN.rnx.gz \
        --ionex CODG2000.18I.Z --p1c1 P1C11807.DCB.Z --check-signs --csv links.csv

Use local copies of the daily CODE map and optional monthly P1-C1 biases.
Reading .Z requires ncompress.

    https://www.aiub.unibe.ch/download/CODE/2018/CODG2000.18I.Z
    https://www.aiub.unibe.ch/download/CODE/2018/P1C11807.DCB.Z

Use the reference files in benchmarks/igs_2018.sha256 or equivalent
station days. Station identity comes from the marker header. Flip columns
deliberately apply incorrect signs as a diagnostic.

The map and DCBs share data with these receivers, so agreement is a
consistency check. The example uses rotated IONEX interpolation and
CODE's modified single-layer mapping. Use --mapping slm to compare a
spherical shell. Unreported slips, multipath and variations in hardware
bias also affect the comparison.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy.dcb import read_code_dcb
from rinexpy.ionex import mslm_mapping

_P1_P2 = ("C1W", "C2W")
_C1_P2 = ("C1C", "C2W")


def c1c_bias(
    obs: xr.Dataset,
    utc: np.ndarray,
    daily: rp.BiasIndex,
    monthly: rp.BiasIndex,
    station: str,
) -> xr.DataArray:
    """Convert GPS satellite DCBs when the receiver has a C1C-C2W bias.

    The daily satellite bias uses P1-P2. Subtracting P1-C1 from the
    monthly product gives an estimate of C1-P2. This assumes a stable
    P1-C1 offset over the month and compatible CODE product conventions.
    No missing bias is replaced with zero.
    """
    rx = daily.values(utc, station=station, system="G", obs1="C1C", obs2="C2W")
    result = xr.full_like(obs.C1C, np.nan, dtype=float).transpose("time", "sv")
    result.attrs = {"units": "m"}
    for j, sv in enumerate(obs.sv.values):
        p1_p2 = daily.values(utc, prn=sv, obs1="C1W", obs2="C2W")
        p1_c1 = monthly.values(utc, prn=sv, obs1="C1W", obs2="C1C")
        result.values[:, j] = p1_p2 - p1_c1 + rx
    return result


def compare(
    obs: xr.Dataset,
    nav: xr.Dataset,
    maps: xr.Dataset,
    daily: rp.BiasIndex,
    monthly: rp.BiasIndex | None,
    station: str,
    codes: tuple[str, str],
    *,
    elevation: float,
    minimum: int,
    check_signs: bool,
    mapping: str,
) -> dict[str, np.ndarray]:
    """Select high-elevation tracks and compare the same epochs in each method."""
    receiver = obs.attrs["position"]
    states = rp.gps_transmit_states(obs, nav, receiver_ecef_m=receiver, codes=codes[0])
    screened = obs.where(states.elevation_deg >= elevation)
    utc = np.asarray(rp.gpst_to_utc(obs.time.values, leap_second="nat"))
    raw = rp.code_leveled_tec(screened, codes=codes, min_samples=minimum)
    if codes == _P1_P2:
        result = rp.code_leveled_tec(
            screened, codes=codes, biases=daily, station=station, min_samples=minimum
        )
    elif codes == _C1_P2 and monthly is not None:
        correction = c1c_bias(screened, utc, daily, monthly, station)
        result = rp.code_leveled_tec(screened, codes=codes, dcb_m=correction, min_samples=minimum)
    else:
        raise ValueError(f"no matching satellite bias for {codes}")

    i, j = np.nonzero(np.isfinite(result.stec.values) & np.isfinite(result.code_tec.values))
    height = maps.attrs["height_km"]
    radius = maps.attrs["BASE RADIUS"]
    lat, lon = rp.pierce_point_ecef(
        receiver,
        states.reception_frame_position.values[i, j],
        height_km=height,
        earth_radius_km=radius,
    )
    el = states.elevation_deg.values[i, j]
    vtec = rp.interp_tec(maps, lat, lon, utc[i], rotate=True)
    if mapping == "mslm":
        reference = vtec * mslm_mapping(el)
    else:
        reference = rp.slant_tec(vtec, el, height_km=height, earth_radius_km=radius)
    measurements = {
        "raw_level": raw.stec.values[i, j],
        "code": result.code_tec.values[i, j],
        "level": result.stec.values[i, j],
    }
    if check_signs:
        # Negative controls. Intentionally reverse just one component.
        rx = daily.values(utc, station=station, system="G", obs1=codes[0], obs2=codes[1])
        opposite = result.dcb_m - 2 * rx[:, None]
        for key, wrong in (("flip_sat", -opposite), ("flip_rx", opposite)):
            inverted = rp.code_leveled_tec(screened, codes=codes, dcb_m=wrong, min_samples=minimum)
            measurements[key] = inverted.stec.values[i, j]
    common = np.isfinite(reference)
    for values in measurements.values():
        common &= np.isfinite(values)
    links = {
        "time_utc": utc[i],
        "sv": obs.sv.values[j],
        "elevation_deg": el,
        "latitude_deg": lat,
        "longitude_deg": lon,
        "dcb_m": result.dcb_m.values[i, j],
        "map_stec": reference,
        **measurements,
    }
    return {name: np.asarray(values)[common] for name, values in links.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", nargs="+", type=Path)
    parser.add_argument("--nav", type=Path, required=True)
    parser.add_argument("--ionex", type=Path, required=True)
    parser.add_argument("--p1c1", type=Path, help="Optional monthly CODE P1-C1 satellite DCB file")
    parser.add_argument("--elevation", type=float, default=45, help="Minimum elevation in degrees")
    parser.add_argument("--min-samples", type=int, default=10, help="Code samples per arc")
    parser.add_argument("--mapping", choices=("mslm", "slm"), default="mslm")
    parser.add_argument("--check-signs", action="store_true", help="Run reversed-sign controls")
    parser.add_argument("--csv", type=Path, help="Write matched links with TEC in TECU")
    args = parser.parse_args()
    if not 0 < args.elevation <= 90 or args.min_samples < 1:
        parser.error("use a positive elevation up to 90 degrees and a positive sample count")
    nav = rp.rinexnav(args.nav, use="G", records=True)
    maps = rp.load_ionex(args.ionex)
    rows = rp.read_ionex_dcb(args.ionex)
    receivers = {r["station"]: r for r in rows if r["prn"] == "G" and r["station"]}
    daily = rp.BiasIndex(rows)
    monthly = rp.BiasIndex(read_code_dcb(args.p1c1)) if args.p1c1 else None
    methods = ["raw_level", "code", "level"]
    if args.check_signs:
        methods.extend(("flip_sat", "flip_rx"))
    print("Median absolute difference from mapped slant TEC (TECU)")
    print("Site  Codes     Samples" + "".join(f" {name:>10}" for name in methods))

    def report(site: str, pair: str, errors: np.ndarray) -> None:
        median = np.median(np.abs(errors), axis=1)
        print(f"{site:5} {pair:7} {errors.shape[1]:9d}" + "".join(f" {x:10.3f}" for x in median))

    errors: list[np.ndarray] = []
    with ExitStack() as stack:
        writer = None
        if args.csv:
            writer = csv.writer(
                stack.enter_context(args.csv.open("x", newline="", encoding="utf-8"))
            )
        for path in args.observations:
            obs = rp.rinexobs(
                path, use="G", useindicators=True, meas=["L1C", "L2W", "C1W", "C1C", "C2W"]
            )
            station = obs.attrs["marker_name"][:4].upper()
            row = receivers.get(station)
            if not row:
                print(f"{station} skipped, no GPS receiver DCB in the map")
                continue
            if row.get("domes") and row["domes"] != obs.attrs.get("marker_number"):
                raise ValueError(f"{station} station monument differs between OBS and IONEX")
            codes = (row["obs1"], row["obs2"])
            if codes != _P1_P2 and (codes != _C1_P2 or monthly is None):
                print(f"{station} skipped, no satellite transfer available for {codes}")
                continue
            if not all(name in obs for name in (*codes, "L1C", "L2W")):
                print(f"{station} skipped, missing measurements for {codes} and L1C/L2W")
                continue
            links = compare(
                obs,
                nav,
                maps,
                daily,
                monthly,
                station,
                codes,
                elevation=args.elevation,
                minimum=args.min_samples,
                check_signs=args.check_signs,
                mapping=args.mapping,
            )
            if not links["sv"].size:
                print(f"{station} skipped, no common samples")
                continue
            if writer is not None:
                if not errors:
                    writer.writerow(["station", "p1", "p2", *links])
                for values in zip(*links.values(), strict=True):
                    writer.writerow([station, *codes, *values])
            errors.append(np.stack([links[name] - links["map_stec"] for name in methods]))
            report(station, "-".join(codes), errors[-1])
    if not errors:
        parser.error("no links with matching measurements, receiver and satellite biases and maps")
    report("All", "", np.hstack(errors))


if __name__ == "__main__":
    main()
