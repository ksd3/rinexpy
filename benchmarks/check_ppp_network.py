"""Reproduce the GPS static position and wet delay check using IGS and CODE.

    uv run python benchmarks/check_ppp_network.py --download --week
    uv run python benchmarks/check_ppp_network.py --week --no-phase-screen
    uv run python benchmarks/check_ppp_network.py --week --pole-eop eopc04.1962-now
    uv run python benchmarks/check_ppp_network.py --day 203 --site YELL --compare-screen

For a wet delay and precipitable water comparison to TU Wien VMF3_OP, run

    uv run python benchmarks/check_gpt2w.py --download
    uv run python benchmarks/check_ppp_network.py --download --week --compare-vmf3 --gpt2w-grid ~/.cache/rinexpy/gpt2w/gpt2_1w.grd

The optional user-supplied grid determines GPT2w pressure, VMF1 mapping and
the shared column temperature. VMF3 station products provide the comparison
wet delays. Both water columns use the same conversion and temperature.

Add --met-pressure to use archived station pressure at ALIC, IISC and
WTZR. Compare this run to one with --site ALIC --site IISC --site WTZR
and the same grid. No sensor height adjustment is applied.

Default day 200 (July 19, 2018). Use --week for July 16-22 at twelve sites.
Downloads are optional and verified against igs_2018.sha256. Re-running
offline uses the same files. Detailed epoch traces can be generated with
examples/09_static_position.py. This benchmark starts from code ranges,
with no initial coordinate from RINEX or SINEX, and times the solver only.
Reference products are related to the IGS orbits and clocks. Legacy CODE
delay labels are treated as GPS time. This is a product consistency check.
"""

from __future__ import annotations

import argparse
import statistics
import time
from functools import partial
from itertools import chain
from pathlib import Path

import numpy as np

import rinexpy as rp

if __package__:
    from .igs_2018 import (
        DAYS,
        DEFAULT_FOLDER,
        MET_STATIONS,
        STATIONS,
        gps_day,
        product,
        station_file,
    )
    from .vmf3_2018 import WaterCheck, zenith_delays
else:
    from igs_2018 import (
        DAYS,
        DEFAULT_FOLDER,
        MET_STATIONS,
        STATIONS,
        gps_day,
        product,
        station_file,
    )
    from vmf3_2018 import WaterCheck, zenith_delays


def _check(
    args: argparse.Namespace,
    day: int,
    calibrations: list[dict],
    pole_models: dict,
    *,
    grid: dict | None = None,
    water: WaterCheck | None = None,
) -> list[tuple[float, int, list[float], int, int, float]]:
    def file(name: str) -> Path:
        return product(args.folder, name, args.download)

    span = [gps_day(i) for i in (day - 1, day, day + 1)]
    orbit = rp.stitch_sp3(*(file(f"igs{i}.sp3.Z") for i in span), mask_missing=True)
    clock = rp.stitch_clk(*(file(f"igs{i}.clk.Z") for i in span), use="G")
    reference = rp.load_sinex(file(f"igs18p{span[1]}.ssc.Z"))
    delays = rp.load_tro(file(f"cod{span[1]}.tro.Z"))
    vmf3 = zenith_delays(file(f"2018{day}.vmf3_g")) if water is not None else {}
    if delays.attrs.get("time_system", "GPS") not in ("G", "GPS"):
        raise ValueError("expected GPS time on the reference delays")

    results = []
    for site in args.site or STATIONS:
        source = station_file(args.folder, site, day, args.download)
        obs = rp.load(source, use="G", useindicators=True)
        xyz = rp.sinex_position(reference, site)
        domes = reference.domes.values[reference.station.values == site][0]
        if obs.attrs["marker_name"][:4].upper() != site or domes != obs.attrs["marker_number"]:
            raise ValueError(f"{source.name} marker differs from SINEX")
        antenna = rp.receiver_antenna(calibrations, obs)
        if antenna is None:
            raise ValueError(f"missing receiver calibration for {site}")
        masks = rp.detect_slips(obs, bands=(1, 2), adaptive=True, max_gf_step_m=0.5, as_mask=True)[
            "slips_by_sv"
        ]
        pressure = None
        if args.met_pressure:
            pressure = rp.load_met(file(f"{site.lower()}{day}0.18m.Z"), meas="PR")

        solve = partial(
            rp.ppp_solve,
            obs,
            orbit,
            clock,
            initial_position_ecef=(0.0, 0.0, 0.0),
            antenna=antenna,
            apply_marker_offset=True,
            estimate_zwd=True,
            gpt2w_grid=grid,
            pressure_hpa=pressure,
            apply_wind_up=True,
            apply_solid_tides=True,
            satellite_antennas=calibrations,
            slip_masks=masks,
            max_phase_residual_m=None if args.no_phase_screen else 0.25,
            **pole_models,
        )

        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            fix = solve(max_code_residual_m=1000.0)
            samples.append(time.perf_counter() - start)
        elapsed = statistics.median(samples)
        trace = fix["trace"]
        error = float(np.linalg.norm(xyz - fix["position"])) * 1000
        if not np.isfinite(error) or not trace:
            raise ValueError(f"no solution at {site} on {day}")
        if water is not None:
            water.compare(trace, vmf3[site])
        flagged = sum(len(row["code_outliers"]) for row in trace)
        restarted = sum(len(row["phase_outliers"]) for row in trace)
        residuals = []
        if site in delays.station.values:
            by_time = {np.datetime64(row["epoch"], "ns"): row["ztd_m"] for row in trace}
            epochs = delays.time.values.astype("datetime64[ns]")
            for label, ref in zip(epochs, delays.ztd.sel(station=site).values, strict=True):
                if label in by_time and np.isfinite(ref):
                    residuals.append(1000 * abs(by_time[label] - ref))
        results.append((error, len(trace), residuals, flagged, restarted, elapsed))
        comparison = ""
        if args.compare_screen:
            raw = solve(max_code_residual_m=None)
            original = float(np.linalg.norm(xyz - raw["position"])) * 1000
            comparison = f"  no range screen {original:10.3f} mm"
        print(
            f"{day}  {site}  {len(trace):6d}  {flagged:6d}  {restarted:6d}  {error:8.3f}  {elapsed:7.3f}"
            + comparison,
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true", help="fetch missing public files")
    period = parser.add_mutually_exclusive_group()
    period.add_argument("--day", type=int, choices=DAYS, default=200)
    period.add_argument("--week", action="store_true")
    parser.add_argument("--site", action="append", choices=STATIONS)
    parser.add_argument("--compare-screen", action="store_true", help="also disable range checks")
    parser.add_argument("--gpt2w-grid", type=Path, help="use a local GPT2w grid with VMF1 mapping")
    parser.add_argument(
        "--met-pressure", action="store_true", help="use RINEX MET pressure at ALIC, IISC or WTZR"
    )
    parser.add_argument(
        "--compare-vmf3",
        action="store_true",
        help="compare zenith delays and water to VMF3_OP at 06, 12 and 18 UTC",
    )
    parser.add_argument(
        "--no-phase-screen", action="store_true", help="disable the phase innovation check"
    )
    parser.add_argument("--pole-eop", type=Path, help="Station pole tide using IERS C04 data")
    parser.add_argument(
        "--ocean-pole-grid", type=Path, help="Desai grid of ocean pole coefficients"
    )
    parser.add_argument("--pole-convention", choices=["2010", "2018"], default="2018")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.site and len(set(args.site)) != len(args.site):
        parser.error("use each station only once")
    if args.ocean_pole_grid and not args.pole_eop:
        parser.error("--ocean-pole-grid requires --pole-eop")
    if args.compare_vmf3 and not args.gpt2w_grid:
        parser.error("--compare-vmf3 requires --gpt2w-grid")
    if args.met_pressure:
        args.site = args.site or MET_STATIONS
        if set(args.site) - set(MET_STATIONS):
            parser.error(
                "--met-pressure requires a station with MET data, " + ", ".join(MET_STATIONS)
            )
        print("Hydrostatic delay from RINEX MET station pressure")
    grid = rp.load_gpt2w_grid(args.gpt2w_grid) if args.gpt2w_grid else None
    water = WaterCheck() if args.compare_vmf3 else None
    if grid is not None:
        print(f"GPT2w {grid['resolution_deg']:g}° and VMF1 mapping")
    pole_models = {}
    if args.pole_eop:
        pole_models["pole_eop"] = rp.load_eop(args.pole_eop)
        pole_models["pole_convention"] = args.pole_convention
        if args.ocean_pole_grid:
            pole_models["ocean_pole_grid"] = rp.load_ocean_pole_grid(args.ocean_pole_grid)
        print(f"Pole model {args.pole_convention}, ocean pole load {bool(args.ocean_pole_grid)}")
    calibrations = rp.load_antex(product(args.folder, "igs14.atx", args.download))
    print("Day  Site  Updates    Code   Phase     3D mm  Solve s")
    rows = []
    for day in DAYS if args.week else (args.day,):
        rows.extend(_check(args, day, calibrations, pole_models, grid=grid, water=water))
    errors, counts, ztd, flagged, restarted, elapsed = zip(*rows, strict=True)
    print(
        f"{len(rows)} station-days, {sum(counts)} updates, {sum(flagged)} rejected code links, "
        f"{sum(restarted)} restarted phase arcs"
    )
    print(f"Median, 95th percentile and maximum in mm, solver median {np.median(elapsed):.3f} s")
    for name, values in [
        ("3D distance", errors),
        ("Absolute zenith delay difference", list(chain.from_iterable(ztd))),
    ]:
        if values:
            med, p95, worst = np.percentile(values, [50, 95, 100])
            print(f"{name} ({len(values)})  {med:.3f}  {p95:.3f}  {worst:.3f}")
    if water is not None:
        water.report()


if __name__ == "__main__":
    main()
