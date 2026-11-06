"""Replay 2018 day 200 GPS baselines against the IGS daily SINEX solution.

    uv run python benchmarks/check_rtk_baselines.py --download --antex
    uv run python benchmarks/check_rtk_baselines.py --antex --repeat 3

The default cache is ~/.cache/rinexpy/2018-200. To run offline, supply the
same files in a local directory with --folder. Downloads from SOPAC and IGS
are opt-in and checksum checked. The reference coordinates are independent
of RINEX header guesses. Only the surveyed base position enters the solve.
The timed operation includes reading each compressed OBS pair and running
the tracker. Navigation and optional antenna calibrations are loaded once.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from rinexpy.antex import load_antex
from rinexpy.api import rinexnav
from rinexpy.rtk_rinex import rtk_from_rinex
from rinexpy.sinex import load_sinex, sinex_position

if __package__:
    from .igs_2018 import DEFAULT_FOLDER, product, station_file
else:
    from igs_2018 import DEFAULT_FOLDER, product, station_file

_PAIRS = ("WTZZ-WTZR", "ZIM2-ZIM3", "WAB2-ZIMM", "STR1-STR2")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare paired RINEX RTK to daily SINEX positions"
    )
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true", help="fetch missing public files")
    parser.add_argument("--antex", action="store_true", help="apply calibrated receiver offsets")
    parser.add_argument("--pair", action="append", choices=_PAIRS, help="select one or more pairs")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--min-likelihood-ratio", type=float, default=10_000.0)
    parser.add_argument(
        "--partial-history", action="store_true", help="use float history for partial fixes"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    def source(key: str) -> Path:
        return product(args.folder, key, args.download)

    reference = load_sinex(source("igs18p20104.ssc.Z"))
    nav = rinexnav(source("BRDC00IGS_R_20182000000_01D_MN.rnx.gz"), use="G", records=True)
    antennas = load_antex(source("igs14.atx")) if args.antex else None
    print("pair       length(m)  fixed/total  partial  median/p95/max 3D fixed error(m)  time(s)")
    for pair in args.pair or _PAIRS:
        left, right = pair.split("-")
        rover, base = (
            station_file(args.folder, site, 200, args.download) for site in (left, right)
        )
        target, known = sinex_position(reference, left), sinex_position(reference, right)
        elapsed = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            track = rtk_from_rinex(
                rover,
                base,
                nav,
                base_position_ecef=known,
                antex=antennas,
                min_likelihood_ratio=args.min_likelihood_ratio,
                partial_history=args.partial_history,
            )
            elapsed.append(time.perf_counter() - start)
        fixed = track.status.values == "fixed"
        partial = np.count_nonzero(track.status.values == "partial")
        if len(fixed) != 2880 or not fixed.any():
            raise ValueError(f"{pair} has no fixed solution or an incomplete day")
        error = np.linalg.norm(track.position.values[fixed] - target, axis=1)
        median, p95, worst = np.percentile(error, [50, 95, 100])
        print(
            f"{pair}  {np.linalg.norm(target - known):9.2f}  {fixed.sum():5d}/{len(fixed)}"
            f"   {partial:6d}       {median:.4f} / {p95:.4f} / {worst:.4f}"
            f"          {statistics.median(elapsed):.3f}"
        )
        if partial:
            mask = track.status.values == "partial"
            error = np.linalg.norm(track.position.values[mask] - target, axis=1)
            median, p95, worst = np.percentile(error, [50, 95, 100])
            print(f"  Partial positions (m)  {median:.4f} / {p95:.4f} / {worst:.4f}")


if __name__ == "__main__":
    main()
