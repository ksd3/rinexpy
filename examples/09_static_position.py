"""Check static GPS positioning and zenith delays against local service products.

Example using 19 July 2018 and overlapping IGS products for GPS week 2010
(days 3, 4, 5), with all files downloaded beforehand:

    uv run python examples/09_static_position.py tests/data/CEBR*.crx.gz \
        --orbits igs2010[345].sp3 --clocks igs2010[345].clk \
        --antex igs14.atx --sinex igs18p20104.ssc.Z --compare

Use several station files from the same day and add --tro cod20104.tro.Z
for the zenith comparison. Try --adaptive-slips --max-gf-step-m 0.5
--wind-up --solid-tides --satellite-antenna to include slip detection,
carrier phase wind-up, solid-Earth motion and satellite antenna calibration.
Choose the step threshold for the cadence and ionospheric conditions.

The CODE legacy product lacks a time-system
declaration. This example compares identical epoch labels assuming GPS
time throughout. Verify time systems, frame, monument and antenna setup.
The daily station positions and orbits are related products. Differences
are useful diagnostics, not independent absolute accuracy estimates.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import rinexpy as rp
from rinexpy.geodesy import ecef_to_enu
from rinexpy.qc import detect_slips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, nargs="+", help="RINEX observations")
    parser.add_argument("--orbits", type=Path, nargs="+", required=True, help="SP3 files")
    parser.add_argument("--clocks", type=Path, nargs="+", required=True, help="CLK files")
    parser.add_argument("--antex", type=Path, required=True, help="Antenna calibrations")
    parser.add_argument("--sinex", type=Path, required=True, help="Station reference solutions")
    parser.add_argument("--tro", type=Path, help="Zenith delays at the reference stations")
    parser.add_argument("--csv", type=Path, help="New CSV file for the wet-delay solution trace")
    parser.add_argument(
        "--compare", action="store_true", help="Also run without wet estimation and offsets"
    )
    parser.add_argument("--no-prior", action="store_true", help="Initialize with code measurements")
    parser.add_argument("--wind-up", action="store_true", help="Correct carrier phase wind-up")
    parser.add_argument(
        "--solid-tides", action="store_true", help="Model solid-Earth displacements"
    )
    parser.add_argument(
        "--satellite-antenna", action="store_true", help="Use GPS calibrations from the ANTEX file"
    )
    parser.add_argument("--blq", type=Path, help="Ocean loading table with four-letter site names")
    parser.add_argument("--ocean-constituents", type=int, choices=(11, 342))
    parser.add_argument("--adaptive-slips", action="store_true", help="Check for unreported slips")
    parser.add_argument("--max-gf-step-m", type=float, help="Optional geometry-free step limit")
    args = parser.parse_args()
    if args.max_gf_step_m is not None and not args.adaptive_slips:
        parser.error("--max-gf-step-m requires --adaptive-slips")

    if args.ocean_constituents is not None and not args.blq:
        parser.error("--ocean-constituents requires --blq")
    loading = rp.read_blq(args.blq) if args.blq else {}
    # Reuse orbits, clocks and calibrations for all stations.
    orbit = rp.stitch_sp3(*args.orbits, mask_missing=True)
    clocks = rp.stitch_clk(*args.clocks, use="G")
    calibrations = rp.load_antex(args.antex)
    stations = rp.load_sinex(args.sinex)
    trop = rp.load_tro(args.tro) if args.tro else None
    for product in (orbit, clocks, trop):
        if product is not None and product.attrs.get("time_system", "GPS") not in ("G", "GPS"):
            parser.error("expected GPS time for all service products")
    prior = (0.0, 0.0, 0.0) if args.no_prior else None
    modes = ["basic", "marker", "wet"] if args.compare else ["wet"]
    distances: dict[str, list[float]] = {name: [] for name in modes}
    differences: list[float] = []
    print("Site Model   Updates    East m   North m      Up m      3D m")
    with ExitStack() as stack:
        writer = None
        if args.csv:
            stream = stack.enter_context(args.csv.open("x", newline="", encoding="utf-8"))
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "site",
                    "epoch_gps",
                    "n_used",
                    "east_m",
                    "north_m",
                    "up_m",
                    "zhd_m",
                    "zwd_m",
                    "ztd_m",
                    "reference_ztd_m",
                    "code_outliers",
                ]
            )
        for path in args.observations:
            obs = rp.load(path, use="G", useindicators=True)
            site = obs.attrs["marker_name"][:4].upper()
            if args.blq and site not in loading:
                parser.error(f"missing BLQ station {site}")
            reference = rp.sinex_position(stations, site)
            domes = stations.domes.values[stations.station.values == site][0]
            if domes and domes != obs.attrs.get("marker_number"):
                parser.error(f"{site} marker number does not match {domes}")
            antenna = rp.receiver_antenna(calibrations, obs)
            if antenna is None:
                parser.error(f"missing receiver antenna for {site}")
            observed_ztd = {}
            if trop is not None and site in trop.station.values:
                observed_ztd = dict(
                    zip(trop.time.values, trop.ztd.sel(station=site).values, strict=True)
                )

            masks = None
            if args.adaptive_slips:
                masks = detect_slips(
                    obs,
                    bands=(1, 2),
                    adaptive=True,
                    as_mask=True,
                    max_gf_step_m=args.max_gf_step_m,
                )["slips_by_sv"]
            for mode in modes:
                fix = rp.ppp_solve(
                    obs,
                    orbit,
                    clocks,
                    initial_position_ecef=prior,
                    antenna=None if mode == "basic" else antenna,
                    apply_marker_offset=mode != "basic",
                    estimate_zwd=mode == "wet",
                    apply_wind_up=args.wind_up,
                    apply_solid_tides=args.solid_tides,
                    ocean_loading=loading.get(site),
                    ocean_constituents=args.ocean_constituents or 11,
                    satellite_antennas=calibrations if args.satellite_antenna else None,
                    slip_masks=masks,
                )
                enu = ecef_to_enu(fix["position"], reference)
                distance = float(np.linalg.norm(enu))
                distances[mode].append(distance)
                print(
                    f"{site} {mode:7} {fix['n_epochs']:6} {enu[0]:9.4f} {enu[1]:9.4f} "
                    f"{enu[2]:9.4f} {distance:9.4f}",
                    flush=True,
                )
                if mode != "wet":
                    continue
                trace = fix["trace"]
                offsets = ecef_to_enu([row["position"] for row in trace], reference)
                for row, delta in zip(trace, offsets, strict=True):
                    t = np.datetime64(row["epoch"], "ns")
                    ztd = observed_ztd.get(t, np.nan)
                    if np.isfinite(ztd):
                        differences.append(row["ztd_m"] - ztd)
                    if writer is not None:
                        writer.writerow(
                            [
                                site,
                                t,
                                row["n_used"],
                                *delta,
                                row["zhd_m"],
                                row["zwd_m"],
                                row["ztd_m"],
                                ztd,
                                " ".join(row["code_outliers"]),
                            ]
                        )

    for mode, values in distances.items():
        print(
            f"{mode} 3D differences for {len(values)} stations in m, "
            f"median {np.median(values):.4f}, maximum {max(values):.4f}"
        )
    if args.tro:
        if not differences:
            parser.error("no station epochs match the reference zenith delays")
        mm = np.abs(differences) * 1e3
        print(
            f"Absolute zenith delay differences at {mm.size} epochs in mm, "
            f"median {np.median(mm):.2f}, p95 {np.percentile(mm, 95):.2f}, maximum {mm.max():.2f}"
        )


if __name__ == "__main__":
    main()
