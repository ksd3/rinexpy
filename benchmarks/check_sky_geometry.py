"""Check how much of a day offers usable GPS geometry at IGS stations.

    uv run python benchmarks/check_sky_geometry.py --download --compare-svd
    uv run python benchmarks/check_sky_geometry.py --site ALIC --mask 25 --max-pdop 6

This calculation uses July 2018 IGS orbits and SINEX station positions.
It predicts sky coverage at nominal GPS epochs. It cannot see obstructions,
receiver health or missing observations at a site. All directions passing
the elevation mask have equal weight and share one receiver clock.

The last sample covers the time remaining until midnight. The PDOP
percentiles use all finite samples, including those above --max-pdop.
Only the coverage and longest gap include the optional PDOP limit.
Solver timings exclude downloads and orbit interpolation.
"""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import rinexpy as rp
from rinexpy import _native
from rinexpy.geodesy import dop

if __package__:
    from .igs_2018 import DAYS, DEFAULT_FOLDER, STATIONS, gps_day, product
else:
    from igs_2018 import DAYS, DEFAULT_FOLDER, STATIONS, gps_day, product


def coverage(pdop: np.ndarray, edges: np.ndarray, limit: float | None) -> tuple[float, int]:
    """Return percentage available and longest continuous sampled outage in seconds."""
    missing = ~np.isfinite(pdop)
    if limit is not None:
        missing |= pdop > limit
    boundaries = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    gaps = edges[boundaries[1::2]] - edges[boundaries[::2]]
    available = 100 * (1 - int(gaps.sum()) / int(edges[-1] - edges[0]))
    return available, int(gaps.max(initial=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true", help="fetch missing public files")
    parser.add_argument("--day", type=int, choices=DAYS, default=200)
    parser.add_argument("--site", action="append", choices=STATIONS)
    parser.add_argument("--step", type=int, default=30, help="sampling interval in seconds")
    parser.add_argument("--mask", type=float, default=7.0, help="minimum elevation in degrees")
    parser.add_argument("--max-pdop", type=float, help="maximum acceptable position DOP")
    parser.add_argument("--compare-svd", action="store_true", help="repeat with NumPy SVD")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    sites = args.site or STATIONS
    if len(set(sites)) != len(sites):
        parser.error("use each station only once")
    if not -90 <= args.mask <= 90:
        parser.error("--mask must be between -90 and 90")
    if args.max_pdop is not None and not 0 < args.max_pdop < math.inf:
        parser.error("--max-pdop must be positive and finite")
    if not 1 <= args.step <= 86400 or args.repeat < 1:
        parser.error("--step must be 1 to 86400 seconds and --repeat must be positive")

    def file(name: str) -> Path:
        return product(args.folder, name, args.download)

    span = [gps_day(i) for i in (args.day - 1, args.day, args.day + 1)]
    orbit = rp.stitch_sp3(*(file(f"igs{i}.sp3.Z") for i in span), mask_missing=True)
    reference = rp.load_sinex(file(f"igs18p{span[1]}.ssc.Z"))
    stations = np.asarray([rp.sinex_position(reference, site) for site in sites])
    labels = [s for s in orbit.sv.values if str(s).startswith("G")]
    edges = np.r_[np.arange(0, 86400, args.step), 86400]
    start = np.datetime64("2018-01-01") + np.timedelta64(args.day - 1, "D")
    epochs = start + edges[:-1].astype("timedelta64[s]")
    positions = rp.interpolate_sp3(orbit.sel(sv=labels), epochs).position
    scale = {"m": 1, "km": 1000}[positions.attrs["units"]]
    xyz = positions.transpose("time", "sv", "ECEF").values * scale

    def evaluate():
        times = []
        for _ in range(args.repeat):
            t0 = perf_counter()
            result = dop(xyz, stations[:, None, :], elevation_mask_deg=args.mask)
            times.append(perf_counter() - t0)
        return result, statistics.median(times)

    values, elapsed = evaluate()
    backend = "pivoted QR with SVD fallback" if _native.dop_qr is not None else "NumPy SVD"
    print(f"{start} GPS, {len(epochs)} epochs at {args.step} s, minimum elevation {args.mask:g}°")
    print(f"{len(sites)} stations, {backend}, {elapsed * 1000:.3f} ms")
    if args.compare_svd and _native.dop_qr is not None:
        with patch.object(_native, "dop_qr", None):
            reference_values, baseline = evaluate()
        for key in values:
            np.testing.assert_allclose(values[key], reference_values[key], atol=1e-10, rtol=1e-9)
        print(f"NumPy SVD {baseline * 1000:.3f} ms, speedup {baseline / elapsed:.2f}x")
    if args.max_pdop is not None:
        print(f"Coverage requires PDOP <= {args.max_pdop:g}")
    print("Site   PDOP median      p95       max    Coverage   Longest gap (s)")
    for site, pdop in zip(sites, values["PDOP"], strict=True):
        valid = pdop[np.isfinite(pdop)]
        median, p95, worst = np.percentile(valid, [50, 95, 100]) if valid.size else (math.nan,) * 3
        percent, longest = coverage(pdop, edges, args.max_pdop)
        print(f"{site}   {median:11.3f}  {p95:7.3f}  {worst:8.3f}   {percent:8.2f}%  {longest:10d}")


if __name__ == "__main__":
    main()
