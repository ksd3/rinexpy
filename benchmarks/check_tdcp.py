"""Measure apparent motion at nominally stationary GPS stations.

    uv run python benchmarks/check_tdcp.py --download
    uv run python benchmarks/check_tdcp.py --nav BRDM.rnx.gz --files *.crx.gz
    uv run python benchmarks/check_car_track.py car.zip --convbin convbin --velocity-lags 1 5 25

The first command uses 12 daily records from July 2018. The second accepts
user-supplied recordings and a common GPS navigation file. Use --code to
also compare differenced single-point positions on exactly the same epochs.
The third command checks a separate moving receiver. All solves use the
observation data without the independent reference trajectories. A nominally
stationary receiver can move and measurement errors can be correlated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import xarray as xr

import rinexpy as rp

if __package__:
    from .igs_2018 import DEFAULT_FOLDER, STATIONS, product, station_file
else:
    from igs_2018 import DEFAULT_FOLDER, STATIONS, product, station_file


def _report(name: str, speeds: np.ndarray, code: np.ndarray, elapsed_ms: float) -> None:
    good = np.isfinite(speeds)
    if not good.any():
        raise ValueError(f"no usable velocity intervals at {name}")
    stats = np.percentile(speeds[good], [50, 95, 100])
    row = f"{name:<10} {good.sum():6d}/{speeds.size:<6d} {elapsed_ms:7.1f} " + " ".join(
        f"{v:9.3f}" for v in stats
    )
    paired = good & np.isfinite(code)
    if paired.any():
        row += (
            f"   {paired.sum():6d} {np.median(speeds[paired]):9.3f} {np.median(code[paired]):9.3f}"
        )
    print(row, flush=True)


def evaluate(
    data: xr.Dataset, nav: xr.Dataset, lag: int, repeat: int, compare_code: bool
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute apparent 3D speeds in mm/s. Time only the TDCP estimates."""
    elapsed = []
    for _ in range(repeat):
        start = perf_counter()
        result = rp.tdcp_from_rinex(data, nav, lag=lag, receiver_ecef_m=data.attrs["position"])
        elapsed.append((perf_counter() - start) * 1000)
    speeds = np.linalg.norm(result.velocity_m_s.values[lag:], axis=1) * 1000
    code = np.full_like(speeds, np.nan)
    if compare_code:
        track = rp.spp_from_rinex(data, nav)
        delta = track.position.values[lag:] - track.position.values[:-lag]
        code = np.linalg.norm(delta, axis=1) * 1000 / result.interval_s.values[lag:]
    return speeds, code, median(elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument(
        "--download", action="store_true", help="fetch missing July 2018 station files"
    )
    parser.add_argument("--nav", type=Path)
    parser.add_argument("--files", nargs="+", type=Path)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--code", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or args.lag < 1:
        parser.error("lag and repeat must be positive")
    if bool(args.nav) != bool(args.files) or (args.nav and args.download):
        parser.error("provide both --nav and --files for local data, without --download")
    paths = args.files or [station_file(args.folder, s, 200, args.download) for s in STATIONS]
    ephemeris = args.nav or product(
        args.folder, "BRDC00IGS_R_20182000000_01D_MN.rnx.gz", args.download
    )
    nav = rp.rinexnav(ephemeris, use="G", records=True)
    results = []
    print(
        "Site       TDCP intervals  ms    median    P95       max     paired    TDCP      code   (mm/s)"
    )
    for path in paths:
        data = rp.rinexobs(path, use="G", meas=["C1", "P1", "L1"], useindicators=True)
        result = evaluate(data, nav, args.lag, args.repeat, args.code)
        _report(path.name[:9], *result)
        results.append(result)
    _report(
        "Pooled",
        np.concatenate([x[0] for x in results]),
        np.concatenate([x[1] for x in results]),
        sum(x[2] for x in results),
    )


if __name__ == "__main__":
    main()
