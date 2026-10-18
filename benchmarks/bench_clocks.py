"""Measure and validate full-day and one-hour GPS RINEX CLK loading.

Supply local products. Example high-rate and multi-GNSS inputs from CODE

https://www.aiub.unibe.ch/download/CODE/2024/COD0OPSFIN_20241000000_01D_05S_CLK.CLK.gz
https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2024/COD0MGXFIN_20241000000_01D_30S_CLK.CLK.gz

Legacy 79-column IGS and 59-column GFZ products

https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSFIN_20241000000_01D_30S_CLK.CLK.gz
https://isdc-data.gfz.de/gnss/products/final/w2309/GFZ0OPSFIN_20241000000_01D_30S_CLK.CLK.gz

Example: uv run python benchmarks/bench_clocks.py --repeat 5 --verify --auxiliary *.CLK.gz
Use --station ABMF00GLP --station ABPO00MDG to time a common-view pair
from the CODE OPS product and verify it against the full station series.
Use --station GPST --station ABMF for the IGS 30-second product.

Times are medians after a warm-up. Traced peak allocations (including
NumPy buffers where supported) are measured in a separate read. Use
--verify for an independent line-by-line check of standard F9.6 products.
"""

from __future__ import annotations

import argparse
import statistics
import time
import tracemalloc
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from rinexpy import load_clk, opener


def _verify(path: Path, clocks: xr.Dataset) -> None:
    """Reconstruct each satellite bias from whitespace-separated records."""
    times = {
        stamp: i for i, stamp in enumerate(clocks.time.values.astype("datetime64[us]").tolist())
    }
    labels = {label: i for i, label in enumerate(clocks.sv.values)}
    receivers = set()
    expected = np.full_like(clocks.bias.values, np.nan)
    sigma = np.full_like(expected, np.nan) if "bias_sigma" in clocks else None
    with opener(path) as f:
        for row in f:
            if row.rstrip().endswith("END OF HEADER"):
                break
        for row in f:
            if row.startswith(("AR ", "CR ")):
                receivers.add(row.split()[1])
            if not row.startswith("AS "):
                continue
            _, sv, year, month, day, hour, minute, second, count, value, *other = row.split()
            if int(count) < 1:
                continue
            stamp = datetime(*map(int, [year, month, day, hour, minute])) + timedelta(
                seconds=float(second)
            )
            bias = float(value.upper().replace("D", "E"))
            if np.isfinite(bias):
                index = times[stamp], labels[sv]
                expected[index] = bias
                if sigma is not None:
                    sigma[index] = (
                        float(other[0].upper().replace("D", "E")) if int(count) >= 2 else np.nan
                    )
    assert clocks.attrs["stations"] == sorted(receivers)
    np.testing.assert_array_equal(expected, clocks.bias.values)
    if sigma is not None:
        np.testing.assert_array_equal(sigma, clocks.bias_sigma.values)
        print(f"  checked {np.isfinite(sigma).sum():,} bias uncertainties")
    assert np.isfinite(expected).any(axis=0).all() and np.isfinite(expected).any(axis=1).all()
    print(f"  checked {np.isfinite(expected).sum():,} biases and {len(receivers):,} station names")


def _verify_receivers(path: Path, ds: xr.Dataset) -> None:
    """Compare order, labels and numbers directly with each source record."""
    stamps = ds.time.values.astype("datetime64[us]").tolist()
    labels, kinds = ds.station.values, ds.clock_type.values
    biases, sigmas = ds.bias.values, ds.bias_sigma.values
    i = 0
    with opener(path) as f:
        for row in f:
            if row.rstrip().endswith("END OF HEADER"):
                break
        for row in f:
            if not row.startswith(("AR ", "CR ", "DR ")):
                continue
            kind, name, year, month, day, hour, minute, second, count, value, *other = row.split()
            bias = float(value.upper().replace("D", "E"))
            if int(count) < 1 or not np.isfinite(bias):
                continue
            stamp = datetime(*map(int, [year, month, day, hour, minute])) + timedelta(
                seconds=float(second)
            )
            assert (kind, name, stamp) == (kinds[i], labels[i], stamps[i])
            assert bias == biases[i]
            if int(count) >= 2:
                assert float(other[0].upper().replace("D", "E")) == sigmas[i]
            else:
                assert np.isnan(sigmas[i])
            i += 1
    assert i == ds.sizes["record"]
    print(f"  checked {i:,} receiver records from {len(ds.attrs['stations']):,} stations")


def _scan(path: Path, full: xr.Dataset, repeat: int) -> None:
    from rinexpy.clk import clktime

    np.testing.assert_array_equal(clktime(path), full.time.values)
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        clktime(path)
        samples.append(time.perf_counter() - start)
    tracemalloc.start()
    try:
        times = clktime(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(
        f"  scan     {statistics.median(samples) * 1000:9.2f} ms  "
        f"{times.size:>12,}  {times.nbytes:12,d} B arrays  {peak:12,d} B peak"
    )


def _measure(path: Path, repeat: int, *, receivers=False, **kwargs) -> xr.Dataset:
    if receivers:
        from rinexpy.clk import load_receiver_clocks

        read = load_receiver_clocks
    else:
        read = load_clk
    read(path, **kwargs)
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        read(path, **kwargs)
        samples.append(time.perf_counter() - start)
    tracemalloc.start()
    try:
        ds = read(path, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if receivers:
        kind = "selected" if "stations" in kwargs else "stations"
        size = f"{ds.sizes['record']:>12,}"
    else:
        kind = "GPS hour" if "use" in kwargs else "full"
        size = f"{ds.time.size:>6} x {ds.sv.size:3}"
    print(
        f"  {kind:<8} {statistics.median(samples) * 1000:9.2f} ms  "
        f"{size}  {ds.nbytes:12,d} B arrays  {peak:12,d} B peak"
    )
    return ds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--auxiliary", action="store_true", help="Also load uncertainties and derivatives"
    )
    parser.add_argument("--receivers", action="store_true", help="Also load all station records")
    parser.add_argument(
        "--station", action="append", help="Exact station label to benchmark (repeatable)"
    )
    parser.add_argument("--scan", action="store_true", help="Check timestamp-only reads")
    args = parser.parse_args()
    options = {"include_auxiliary": True} if args.auxiliary else {}
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    for path in args.inputs:
        print(path.name)
        full = _measure(path, args.repeat, **options)
        if args.scan:
            _scan(path, full, args.repeat)
        if args.verify:
            _verify(path, full)
        if args.receivers or args.station:
            receiver = _measure(path, args.repeat, receivers=True)
            if args.verify:
                _verify_receivers(path, receiver)
            if args.station:
                selected = _measure(path, args.repeat, receivers=True, stations=args.station)
                expected = receiver.isel(record=receiver.station.isin(args.station))
                expected.attrs["stations"] = np.unique(expected.station.values).tolist()
                xr.testing.assert_identical(selected, expected)
                print(f"  checked {selected.sizes['record']:,} selected station records")
        if not full.time.size:
            continue
        start = full.time.values[0].astype("datetime64[D]") + np.timedelta64(10, "h")
        end = start + np.timedelta64(1, "h") - np.timedelta64(1, "ns")
        window = _measure(path, args.repeat, use="G", tlim=(start, end), **options)
        expected = full.sel(time=slice(start, end)).isel(sv=full.sv.str.startswith("G"))
        expected = expected.dropna("time", how="all").dropna("sv", how="all")
        xr.testing.assert_identical(window, expected)


if __name__ == "__main__":
    main()
