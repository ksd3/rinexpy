"""Check code-based GPS positions against daily IGS station coordinates.

    uv run python benchmarks/check_spp_network.py --download --site ABMF
    uv run python benchmarks/check_spp_network.py --download --network additional --mask 0 --tropo-mapping saastamoinen niell
    uv run python benchmarks/check_spp_network.py --network all --raim --repeat 3

RINEX OBS and BRDC for 19 July 2018 and the independent daily SINEX
solution share the checksum-verified cache used by the PPP and RTK checks.
Use --folder for an offline directory. Each solve uses the RINEX header
position as its initial guess. The SINEX marker only enters the comparison.
The offsets from the marker to the antenna remain in the reported errors.

Timings start after loading the compressed observations and navigation.
Each station reports the median over --repeat solves. The pooled row uses
all successful epochs for error percentiles and the median station time.
Failed fixes count against availability. Several stations are co-located.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np

import rinexpy as rp

if __package__:
    from .igs_2018 import DEFAULT_FOLDER, STATIONS, product, station_file
else:
    from igs_2018 import DEFAULT_FOLDER, STATIONS, product, station_file

_ADDITIONAL = (
    "DUND",
    "OHI2",
    "OHI3",
    "OUS2",
    "STR1",
    "STR2",
    "TID1",
    "TSK2",
    "TSKB",
    "WAB2",
    "WTZZ",
    "ZIM2",
    "ZIM3",
    "ZIMJ",
)
_NETWORKS = {"standard": STATIONS, "additional": _ADDITIONAL, "all": (*STATIONS, *_ADDITIONAL)}


def _report(site: str, model: str, cutoff: float, errors: np.ndarray, seconds: float) -> None:
    valid = errors[np.isfinite(errors)]
    median, p95, peak = np.percentile(valid, [50, 95, 100]) if valid.size else (np.nan,) * 3
    print(
        f"{site:6} {model:12} {cutoff:5g}  {len(valid):5}/{len(errors):<5}  "
        f"{median:7.3f} {p95:7.3f} {peak:8.3f}  {np.sum(valid > 10):5}  {seconds:7.3f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay 2018 day 200 SPP against IGS SINEX")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true", help="fetch missing public files")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--site", action="append", choices=_NETWORKS["all"])
    group.add_argument("--network", choices=_NETWORKS, default="standard")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--mask", type=float, default=7.0, help="requested cutoff in degrees")
    parser.add_argument(
        "--tropo-mapping",
        nargs="+",
        choices=["saastamoinen", "niell", "none"],
        default=["saastamoinen"],
    )
    parser.add_argument("--dual-frequency", action="store_true")
    parser.add_argument("--raim", action="store_true")
    parser.add_argument("--selection", choices=["nearest", "available"], default="nearest")
    args = parser.parse_args()
    sites = args.site or _NETWORKS[args.network]
    models = args.tropo_mapping
    if args.repeat < 1 or not 0 <= args.mask < 90:
        parser.error("expected positive --repeat and 0 <= --mask < 90")
    if len(set(sites)) < len(sites) or len(set(models)) < len(models):
        parser.error("select each site and model only once")

    def file(name: str) -> Path:
        return product(args.folder, name, args.download)

    reference = rp.load_sinex(file("igs18p20104.ssc.Z"))
    nav = rp.rinexnav(file("BRDC00IGS_R_20182000000_01D_MN.rnx.gz"), use="G", records=True)
    meas = ["C1", "P1", "C2", "P2"] if args.dual_frequency else ["C1", "P1"]
    summaries: dict[str, list[tuple[float, np.ndarray, float]]] = {model: [] for model in models}
    combination = "L1/L2" if args.dual_frequency else "L1"
    print(
        f"GPS {combination}, {args.selection} broadcast, RAIM {args.raim}, "
        f"requested {args.mask:g} deg, ECEF distance to SINEX marker (m)"
    )
    print("Site   Atmosphere     Deg   Fixes/Input    Median     p95      Max    >10m  Solve s")
    for site in sites:
        obs = rp.rinexobs(station_file(args.folder, site, 200, args.download), use="G", meas=meas)
        xyz = rp.sinex_position(reference, site)
        domes = reference.domes.values[reference.station.values == site]
        if obs.attrs["marker_name"][:4].upper() != site or obs.attrs["marker_number"] not in domes:
            raise ValueError(f"RINEX marker for {site} differs from SINEX")
        for model in models:
            times = []
            for _ in range(args.repeat):
                start = perf_counter()
                track = rp.spp_from_rinex(
                    obs,
                    nav,
                    dual_frequency=args.dual_frequency,
                    selection=args.selection,
                    raim=args.raim,
                    elevation_mask_deg=args.mask,
                    apply_tropo=model != "none",
                    tropo_mapping="niell" if model == "niell" else "saastamoinen",
                )
                times.append(perf_counter() - start)
            ok = track.status.values == "ok"
            errors = np.linalg.norm(track.position.values - xyz, axis=1)
            if not np.isfinite(errors[ok]).all():
                raise ValueError(f"{site} has a successful fix without a finite position")
            errors[~ok] = np.nan
            summary = track.attrs["effective_elevation_mask_deg"], errors, statistics.median(times)
            summaries[model].append(summary)
            _report(site, model, *summary)

    for model, entries in summaries.items():
        cutoffs, values, elapsed = zip(*entries, strict=True)
        _report("Pooled", model, cutoffs[0], np.concatenate(values), statistics.median(elapsed))


if __name__ == "__main__":
    main()
