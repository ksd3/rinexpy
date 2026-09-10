"""Time map ingestion and verify broadcast TEC interpolation against scalar queries.

Use a local IONEX product. For example, after caching a CODE daily map,

    uv run python benchmarks/bench_ionex.py /tmp/igs_real_cache/codg1330.18i
    uv run python benchmarks/bench_ionex.py codg1330.18i --sites 32
    uv run --with scipy python benchmarks/bench_ionex.py codg1330.18i --compare-scipy

All coordinates are sampled inside the declared extents. Input data are
unchanged, so required missing cells and temporal gaps propagate as NaN.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from statistics import median
from timeit import repeat
from unittest.mock import patch

import numpy as np

from rinexpy import _native
from rinexpy.ionex import interp_tec, load_ionex


def measure(label: str, function: Callable, runs: int) -> float:
    function()
    duration = median(repeat(function, number=1, repeat=runs))
    print(f"{label:28s} {1000 * duration:9.3f} ms")
    return duration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--queries", type=int, default=200_000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--sites",
        type=int,
        default=0,
        help="also measure a 1 Hz VTEC series for N fixed positions over the first day",
    )
    parser.add_argument("--height", type=float, help="Select one layer in km for 3-D products")
    parser.add_argument(
        "--compare-scipy",
        action="store_true",
        help="Compare against a prepared RegularGridInterpolator",
    )
    args = parser.parse_args()
    if args.queries < 1 or args.repeat < 1:
        parser.error("queries and repeat must be positive")
    if args.sites < 0:
        parser.error("sites cannot be negative")
    ds = load_ionex(args.path)
    if "height" in ds.dims:
        if args.height is None:
            parser.error("select a height for 3-D products")
        ds = ds.sel(height=args.height)
    if not ds.tec.size:
        parser.error("no TEC observations")
    print(f"{args.path.name}, {ds.tec.size:,} cells, median of {args.repeat} after warm-up")
    measure("load TEC", lambda: load_ionex(args.path), args.repeat)
    measure(
        "load with RMS and height",
        lambda: load_ionex(args.path, include_rms=True, include_height=True),
        args.repeat,
    )
    yy, xx, tt = ds.lat.values, ds.lon.values, ds.time.values

    def nodes():
        return interp_tec(ds, yy[None, :, None], xx[None, None, :], tt[:, None, None])

    np.testing.assert_equal(nodes(), ds.tec.values)
    measure("all exact grid cells", nodes, args.repeat)
    rng = np.random.default_rng(391)
    y = rng.uniform(yy.min(), yy.max(), args.queries)
    x = rng.uniform(xx.min(), xx.max(), args.queries)
    seconds = int((tt[-1] - tt[0]) / np.timedelta64(1, "s"))
    t = tt[0] + rng.integers(0, max(seconds, 1), args.queries).astype("timedelta64[s]")
    n = min(args.queries, 10_000)

    def scalar():
        return np.array([interp_tec(ds, y[k], x[k], t[k]) for k in range(n)])

    def batch():
        return interp_tec(ds, y[:n], x[:n], t[:n])

    np.testing.assert_allclose(batch(), scalar(), rtol=1e-13, atol=1e-13)
    slow = measure(f"{n:,} scalar queries", scalar, args.repeat)
    fast = measure(f"{n:,} paired queries", batch, args.repeat)
    print(f"{slow / fast:.1f}x versus the scalar loop")

    def paired():
        return interp_tec(ds, y, x, t)

    def rotated():
        return interp_tec(ds, y, x, t, rotate=True)

    elapsed = measure(f"{args.queries:,} paired queries", paired, args.repeat)
    solar = measure(f"{args.queries:,} rotated queries", rotated, args.repeat)
    if _native.have_interpolate_ionex():
        fixed, moving = paired(), rotated()
        with patch.object(_native, "have_interpolate_ionex", new=lambda: False):
            np.testing.assert_allclose(paired(), fixed, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(rotated(), moving, rtol=1e-13, atol=1e-13)
            numpy_fixed = measure("NumPy paired", paired, args.repeat)
            numpy_solar = measure("NumPy rotated", rotated, args.repeat)
        print(
            f"Native speedups vs NumPy, fixed {numpy_fixed / elapsed:.2f}x, "
            f"rotated {numpy_solar / solar:.2f}x"
        )
    if args.sites:
        count = min(86_400, max(seconds, 1))
        times = tt[0] + np.arange(count, dtype="timedelta64[s]")[:, None]
        sites = (
            rng.uniform(yy.min(), yy.max(), args.sites),
            rng.uniform(xx.min(), xx.max(), args.sites),
            times,
        )
        expanded = np.broadcast_arrays(*sites)
        np.testing.assert_allclose(
            interp_tec(ds, *sites), interp_tec(ds, *expanded), rtol=1e-13, atol=1e-13
        )
        label = f"{count:,} x {args.sites:,}"
        dense = measure(f"{label} explicit pairs", lambda: interp_tec(ds, *expanded), args.repeat)
        fixed = measure(f"{label} fixed sites", lambda: interp_tec(ds, *sites), args.repeat)
        print(f"{dense / fixed:.2f}x versus explicit pairs for the same station series")
    if args.compare_scipy:
        from scipy import __version__
        from scipy.interpolate import RegularGridInterpolator

        # Leave interpolator construction and time conversion outside
        # the reference timing. SciPy expects numeric time coordinates.
        axis = (tt - tt[0]) / np.timedelta64(1, "s")
        reference = RegularGridInterpolator((axis, yy, xx), ds.tec.values)
        points = np.column_stack(((t - tt[0]) / np.timedelta64(1, "s"), y, x))
        expected = reference(points)
        actual = interp_tec(ds, y, x, t)
        shared = np.isfinite(expected) & np.isfinite(actual)
        # A missing neighbor with zero interpolation weight or a temporal
        # gap can result in different availability. Report the overlap.
        print(f"{shared.sum():,}/{len(points):,} queries finite in both implementations")
        np.testing.assert_allclose(actual[shared], expected[shared], rtol=1e-12, atol=1e-12)
        baseline = measure(f"SciPy {__version__} linear", lambda: reference(points), args.repeat)
        if shared.all():
            print(f"{baseline / elapsed:.2f}x versus SciPy for these fixed-longitude queries")


if __name__ == "__main__":
    main()
