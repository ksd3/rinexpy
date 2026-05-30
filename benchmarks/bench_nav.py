"""Check NAV measurement parity and compare dense and record layouts.

Run with ``uv run python benchmarks/bench_nav.py --repeat 15``. Times are
medians after one warm-up. Dataset byte counts include all coordinates and
data arrays. Peak allocations are measured separately with tracemalloc,
which includes NumPy buffers when its allocation hooks are available.
"""

from __future__ import annotations

import argparse
import statistics
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xarray as xr

import rinexpy as rp

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
FILES = [
    "ab422100.18n",
    "brdc2800.15n",
    "p1462100.18g",
    "ELKO00USA_R_20182100000_01D_MN.rnx.gz",
    "VILL00ESP_R_20181700000_01D_MN.rnx.gz",
]


def _median_ms(func: Callable, path: Path, repeat: int, **kwargs) -> float:
    func(path, **kwargs)
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        func(path, **kwargs)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples) * 1000


def _measure(func: Callable, path: Path, repeat: int, **kwargs) -> xr.Dataset:
    elapsed = _median_ms(func, path, repeat, **kwargs)
    tracemalloc.start()
    try:
        ds = func(path, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    layout = "record" if "record" in ds.dims else "dense"
    print(f"{layout:>8} {elapsed:9.3f} ms  {ds.nbytes:12,d} B dataset  {peak:12,d} B traced peak")
    return ds


def _assert_equivalent(dense: xr.Dataset, rows: xr.Dataset) -> None:
    """Map repeated broadcasts back to their dense satellite coordinates."""
    labels = []
    counts = {}
    for t, sv in zip(rows.time.values, rows.sv.values, strict=True):
        n = counts.get((sv, t), 0)
        labels.append(f"{sv}_{n}" if n else sv)
        counts[sv, t] = n + 1
    matched = dense.sel(
        time=xr.DataArray(rows.time.values, dims="record"),
        sv=xr.DataArray(labels, dims="record"),
    )
    assert dense.SVclockBias.count().item() == rows.sizes["record"]
    assert set(dense.data_vars) == set(rows.data_vars)
    for name in rows.data_vars:
        np.testing.assert_array_equal(rows[name].values, matched[name].values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--dense-only", action="store_true", help="For older checkouts")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    print(f"Median of {args.repeat} warmed runs")
    for filename in FILES:
        path = DATA / filename
        print(f"\n{filename}")
        print(f" gettime {_median_ms(rp.gettime, path, args.repeat):9.3f} ms")
        print(f"    load {_median_ms(rp.load, path, args.repeat):9.3f} ms")
        reader = rp.rinexnav2 if rp.rinexinfo(path)["version"] < 3 else rp.rinexnav3
        dense = _measure(reader, path, args.repeat)
        np.testing.assert_array_equal(rp.gettime(path), dense.time.values)
        if not args.dense_only:
            rows = _measure(reader, path, args.repeat, records=True)
            _assert_equivalent(dense, rows)
            print(
                f"  {rows.sizes['record']:,} broadcasts verified across {len(rows.data_vars)} fields"
            )
        del dense


if __name__ == "__main__":
    main()
