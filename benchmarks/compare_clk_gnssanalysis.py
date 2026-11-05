"""Compare complete RINEX clock reads with Geoscience Australia's gnssanalysis.

Download one or more products linked in benchmarks/bench_clocks.py. From
the source checkout use an isolated environment for the optional reader.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 uv run --no-project --isolated --python 3.13 \
        --with numpy==2.4.4 --with xarray==2026.4.0 --with gnssanalysis==0.0.60 \
        python benchmarks/compare_clk_gnssanalysis.py --repeat 5 *.CLK.gz

Add --with path/to/rinexpy_native.whl or --with isal==1.9.1 before python
to measure optional accelerators. Geoscience Australia's read_clk returns
a single DataFrame of both satellite and station records. By default time
load_clock_products, which also returns both, including uncertainties. Use
--separate to time load_clk and load_receiver_clocks with their separate I/O.
Both modes must match exactly before timing. The two libraries use different
in-memory shapes.

Use products with whole-second epochs and up to two fields per record.
Station samples must remain in source order. Satellite samples are matched
by epoch and SV. A file is compared only if both readers cover all records
and agree on every reported bias and uncertainty within float precision.
"""

from __future__ import annotations

import argparse
import gc
import platform
import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from rinexpy import _native, load_clk, load_receiver_clocks
from rinexpy.clk import load_clock_products


def _read_pair(path: Path) -> tuple[xr.Dataset, xr.Dataset]:
    return load_clk(path, include_auxiliary=True), load_receiver_clocks(path)


def check_clocks(frame: pd.DataFrame, satellites: xr.Dataset, sites: xr.Dataset) -> float:
    """Verify all AS and AR/CR/DR records and return the largest error in seconds."""
    index = frame.index
    if list(index.names) != ["A", "J2000", "CODE"] or "EST" not in frame:
        raise ValueError("expected gnssanalysis clock index and EST column")
    if any((codes < 0).any() for codes in index.codes):
        raise ValueError("missing record type, timestamp or clock label")
    for product in (satellites, sites):
        for field in ("rate", "rate_sigma", "acceleration", "acceleration_sigma"):
            if np.isfinite(product[field].values).any():
                raise ValueError("derivative fields outside the comparison scope")

    # Map the distinct level values once. Expanding every station string
    # for both products would dominate verification memory on high-rate days.
    kinds, seconds, labels = (level.to_numpy() for level in index.levels)
    kind_code, time_code, label_code = index.codes
    if not np.isfinite(seconds).all() or np.any(np.rint(seconds) != seconds):
        raise ValueError("whole-second J2000 epochs required")
    times = np.datetime64("2000-01-01T12:00:00") + seconds.astype("timedelta64[s]")
    is_sv = (kinds == "AS")[kind_code]
    is_site = np.isin(kinds, ["AR", "CR", "DR"])[kind_code]
    if not np.all(is_sv | is_site) or not len(frame):
        raise ValueError("empty product or unsupported record type")
    rows = satellites.get_index("time").get_indexer(times)[time_code[is_sv]]
    cols = satellites.get_index("sv").get_indexer(labels)[label_code[is_sv]]
    if np.any(rows < 0) or np.any(cols < 0):
        raise ValueError("satellite or epoch absent from the rinexpy grid")
    cells = rows * satellites.sizes["sv"] + cols
    counts = np.bincount(cells, minlength=satellites.bias.size)
    if np.any(counts > 1):
        raise ValueError("duplicate AS records cannot be compared to a single grid cell")
    np.testing.assert_array_equal(counts == 1, np.isfinite(satellites.bias.values).ravel())
    np.testing.assert_array_equal(sites.time.values, times[time_code[is_site]])
    np.testing.assert_array_equal(sites.station.values, labels[label_code[is_site]])
    np.testing.assert_array_equal(sites.clock_type.values, kinds[kind_code[is_site]])
    np.testing.assert_array_equal(
        sites.repeated_epoch.values, index[is_site].duplicated(keep=False)
    )

    np.testing.assert_array_equal(sites.attrs["stations"], np.unique(sites.station.values))
    ordinary = sites.clock_type.values != "DR"
    np.testing.assert_array_equal(
        satellites.attrs["stations"], np.unique(sites.station.values[ordinary])
    )
    largest = 0.0
    for key, name in [("EST", "bias"), ("STD", "bias_sigma")]:
        expected = frame[key].to_numpy() if key in frame else np.full(len(frame), np.nan)
        for actual, selected in [
            (satellites[name].values[rows, cols], is_sv),
            (sites[name].values, is_site),
        ]:
            target = expected[selected]
            # Decimal conversion in pandas can differ by a few float64 ULPs.
            np.testing.assert_allclose(actual, target, rtol=2e-15, atol=0, equal_nan=True)
            known = np.isfinite(target)
            largest = max(largest, float(np.max(np.abs(actual[known] - target[known]), initial=0)))
    return largest


def _compare(path: Path, repeat: int, separate: bool) -> None:
    from gnssanalysis.gn_io.clk import read_clk

    print(path.name)
    reference = read_clk(path)
    satellites, sites = load_clock_products(path)
    sat_ref, site_ref = _read_pair(path)
    xr.testing.assert_identical(satellites, sat_ref)
    xr.testing.assert_identical(sites, site_ref)
    del sat_ref, site_ref
    delta = check_clocks(reference, satellites, sites)
    print(
        f"  checked {satellites.bias.count().item():,} satellite and {sites.bias.size:,}"
        f" receiver biases, {int(reference['STD'].count()) if 'STD' in reference else 0:,}"
        f" uncertainties, max absolute difference {delta:.3g} s"
    )
    del reference, satellites, sites

    # Warm-up and validation above are untimed. Alternate read order and
    # release the previous result outside each timing interval.
    readers = (read_clk, _read_pair if separate else load_clock_products)
    samples: tuple[list[float], list[float]] = ([], [])
    for trial in range(repeat):
        for i in (1, 0) if trial % 2 else (0, 1):
            gc.collect()
            start = time.perf_counter()
            result = readers[i](path)
            samples[i].append((time.perf_counter() - start) * 1e3)
            del result
    other, local = map(statistics.median, samples)
    print(f"  gnssanalysis {other:.2f} ms, rinexpy {local:.2f} ms, ratio {other / local:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--separate", action="store_true", help="time two standalone readers instead of one pass"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    try:
        other = version("gnssanalysis")
    except PackageNotFoundError:
        parser.error("install the optional gnssanalysis package using the documented uv command")
    try:
        isal = version("isal")
    except PackageNotFoundError:
        isal = "absent"
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__},"
        f" xarray {xr.__version__}, gnssanalysis {other}, isal {isal}"
    )
    print(
        f"rinexpy native CLK fields {_native.decode_clk_fields is not None},"
        f" native rows {_native.scan_clk_rows is not None}, medians of {args.repeat} reads"
    )
    print("rinexpy mode", "two separate reads" if args.separate else "single combined read")
    skipped = 0
    for path in args.inputs:
        try:
            _compare(path, args.repeat, args.separate)
        except (AssertionError, ValueError, OSError, KeyError, IndexError) as exc:
            print(f"  skipped {path.name} ({type(exc).__name__}) {str(exc)[:250]}")
            skipped += 1
    print(f"Compared {len(args.inputs) - skipped} inputs, skipped {skipped}")
    if skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
