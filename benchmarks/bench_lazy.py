"""Measure daily queries on a week of 30-second RINEX observations.

Run each reader in a separate process to isolate peak resident memory.

    uv run --extra lazy --extra native python benchmarks/bench_lazy.py eager --download
    uv run --extra lazy --extra native python benchmarks/bench_lazy.py lazy

Downloads are opt-in and checksummed. The clock starts after imports and
file verification. Each repetition includes opening all seven files,
constructing the dataset and reading the requested signals on day 200.
The single-thread Dask scheduler makes worker memory part of the measured
process. Memory is a high-water mark, including imported Python modules.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import xarray as xr

import rinexpy as rp
from rinexpy.tools import concat_files

if __package__:
    from .igs_2018 import DAYS, DEFAULT_FOLDER, STATIONS, station_file
else:
    from igs_2018 import DAYS, DEFAULT_FOLDER, STATIONS, station_file


def _peak_memory() -> float:
    try:
        import resource
    except ImportError:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare eager and deferred single-day queries")
    parser.add_argument("reader", choices=("eager", "lazy"))
    parser.add_argument("--station", choices=STATIONS, default="BRUX")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    try:
        import dask.array  # noqa: F401
    except ImportError:
        parser.error("install the lazy extra for this benchmark")

    paths = [station_file(args.folder, args.station, day, args.download) for day in DAYS]
    reader = rp.load_lazy if args.reader == "lazy" else concat_files
    signals = ["C1C", "L1C"]
    elapsed = []
    for _ in range(args.repeat):
        gc.collect()
        start = time.perf_counter()
        data = reader(paths, strict=True)
        built = time.perf_counter()
        selected = data[signals].sel(time="2018-07-19").compute(scheduler="synchronous")
        end = time.perf_counter()
        elapsed.append((built - start, end - built, end - start))
        peak = _peak_memory()
        expected = rp.load(paths[DAYS.index(200)], meas=signals).reindex(sv=selected.sv)
        xr.testing.assert_equal(selected, expected[signals])
        del data, selected, expected
    build, query, total = (statistics.median(column) for column in zip(*elapsed, strict=True))
    print(
        f"{args.station} {args.reader}  median of {args.repeat}  build {build:.4f} s  "
        f"select {query:.4f} s  total {total:.4f} s  RSS {peak:.1f} MiB"
    )


if __name__ == "__main__":
    main()
