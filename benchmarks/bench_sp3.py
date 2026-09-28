"""Measure SP3 orbit loading, timestamp scans and reordered products.

Example: uv run python benchmarks/bench_sp3.py --repeat 10 --sparse *.SP3.gz

The CODE MGEX input used in these measurements is available at
https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2024/COD0MGXFIN_20241000000_01D_05M_ORB.SP3.gz

The optional sparse case removes one satellite at each epoch and reverses
the remaining P records. All surviving coordinates and clocks must be
identical, and all omitted cells must be missing on the original SV axis.
The generated test product is uncompressed and temporary.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xarray as xr

from rinexpy import load_sp3, opener
from rinexpy.sp3 import sp3time


def _measure(label: str, path: Path, reader: Callable, repeat: int, **kwargs):
    reader(path, **kwargs)
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        reader(path, **kwargs)
        samples.append(time.perf_counter() - start)
    tracemalloc.start()
    try:
        output = reader(path, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(
        f"  {label:10} {statistics.median(samples) * 1000:9.3f} ms"
        f"  {output.nbytes:12,d} B arrays  {peak:12,d} B traced peak"
    )
    return output


def _sparse_product(source: Path, plain: Path, sparse: Path, labels: np.ndarray) -> None:
    with opener(source) as f, plain.open("w") as complete, sparse.open("w") as partial:
        epoch = 0
        for line in f:
            complete.write(line)
            partial.write(line)
            if not line.startswith("*"):
                continue
            rows = [f.readline() for _ in labels]
            if [row[:4] for row in rows] != [f"P{sv:>3}" for sv in labels]:
                raise ValueError("--sparse expects a complete, ordered P-only product")
            complete.writelines(rows)
            rows.pop(epoch % len(rows))
            partial.writelines(reversed(rows))
            epoch += 1


def _verify_sparse(full: xr.Dataset, sparse: xr.Dataset) -> None:
    ix = np.arange(full.time.size)
    np.testing.assert_array_equal(full.time, sparse.time)
    np.testing.assert_array_equal(full.sv, sparse.sv)
    for key in full.data_vars:
        expected = full[key].values.copy()
        if "sv" in full[key].dims:
            expected[ix, ix % full.sv.size] = False if expected.dtype == bool else np.nan
        np.testing.assert_array_equal(expected, sparse[key].values)
    print(f"  checked {ix.size:,} omitted records and all remaining measurements")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--sparse", action="store_true", help="Also omit and reorder P records")
    parser.add_argument("--window", action="store_true", help="Also read the first hour of GPS")
    parser.add_argument(
        "--accuracy", action="store_true", help="Read header, epoch and EP/EV uncertainties"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for path in args.inputs:
        print(path.name)
        times = _measure("time scan", path, sp3time, args.repeat)
        full = _measure("full", path, load_sp3, args.repeat)
        np.testing.assert_array_equal(times, full.time.values)
        print(f"  checked {times.size:,} timestamps for {full.sv.size} satellites")
        if args.accuracy:
            accuracy = _measure("accuracy", path, load_sp3, args.repeat, include_accuracy=True)
            xr.testing.assert_identical(accuracy[list(full.data_vars)], full)
            count = int(accuracy.position_sigma.count())
            corr = int(accuracy.position_clock_correlation.count())
            rates = int(accuracy.velocity_dclock_correlation.count())
            print(f"  {count:,} position sigmas, {corr:,} EP and {rates:,} EV coefficients")
        if args.window:
            start = times[0]
            end = start + np.timedelta64(1, "h")
            one = _measure(
                "GPS hour",
                path,
                load_sp3,
                args.repeat,
                use="G",
                tlim=(start, end - np.timedelta64(1, "ns")),
            )
            gps = [str(sv).isdigit() or str(sv).startswith("G") for sv in full.sv.values]
            expected = full.isel(time=(times >= start) & (times < end), sv=gps)
            xr.testing.assert_identical(one, expected)
        if args.sparse:
            with tempfile.TemporaryDirectory() as tmp:
                plain, sparse = Path(tmp) / "plain.sp3", Path(tmp) / "sparse.sp3"
                _sparse_product(path, plain, sparse, full.sv.values)
                ordered = _measure("ordered P", plain, load_sp3, args.repeat, include_flags=True)
                changed = _measure("partial P", sparse, load_sp3, args.repeat, include_flags=True)
                _verify_sparse(ordered, changed)


if __name__ == "__main__":
    main()
