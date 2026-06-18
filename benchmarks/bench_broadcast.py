"""Compare per-satellite, batch and cached GPS orbit evaluation.

Run ``uv run python benchmarks/bench_broadcast.py --repeat 15``. The
benchmark uses only the bundled GPS daily navigation file. Input I/O and
satellite slicing are outside the measured calls. The per-satellite case
also runs on older releases via ``--loop-only``.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
from collections.abc import Callable
from pathlib import Path

import numpy as np

from rinexpy.keplerian import keplerian2ecef
from rinexpy.nav2 import rinexnav2

SOURCE = Path(__file__).resolve().parents[1] / "tests" / "data" / "brdc2800.15n"


def _median(label: str, func: Callable, repeat: int, number: int = 1):
    result = func()
    samples = timeit.repeat(func, number=number, repeat=repeat)
    us = statistics.median(samples) * 1e6 / number
    print(f"{label:36s} {us:10,.1f} µs")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--loop-only", action="store_true", help="For older checkouts")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    nav = rinexnav2(SOURCE)
    slices = [nav.sel(sv=str(sv)) for sv in nav.sv.values]

    def per_satellite() -> np.ndarray:
        xyz = [np.stack(keplerian2ecef(sv), axis=-1) for sv in slices]
        return np.stack(xyz, axis=1)

    print(f"{SOURCE.name}, median of {args.repeat} warmed runs")
    loop = _median("Preselected GPS satellite slices", per_satellite, args.repeat)
    if args.loop_only:
        return

    from rinexpy.broadcast import BroadcastEphemeris, broadcast_state

    grid = _median(
        "One labeled GPS grid",
        lambda: np.stack(keplerian2ecef(nav), axis=-1),
        args.repeat,
        number=10,
    )
    np.testing.assert_allclose(grid, loop, atol=1e-6, rtol=0.0)
    compact = rinexnav2(SOURCE, records=True)
    index = _median(
        "Prepare compact GPS ephemerides",
        lambda: BroadcastEphemeris(compact),
        args.repeat,
        number=100,
    )
    # Each compact broadcast has one clock epoch for one satellite.
    known = index.state(compact.sv.values, compact.time.values, healthy_only=False)
    assert known["valid"].all()
    expected = np.stack(keplerian2ecef(compact), axis=-1)
    np.testing.assert_allclose(known["position_m"], expected, atol=1e-6, rtol=0.0)

    start = np.datetime64("2015-10-07")
    times = np.arange(start, start + np.timedelta64(1, "D"), np.timedelta64(30, "s"))[:, None]
    # Twelve different transmit times at a single receiver epoch.
    tx = times[400] - np.arange(68, 80, dtype="timedelta64[ms]")
    labels = nav.sv.values[:12]
    one = _median(
        "12 PRNs, fresh dense selection",
        lambda: broadcast_state(nav, labels, tx),
        args.repeat,
        number=50,
    )
    cached = _median(
        "12 PRNs, cached compact selection",
        lambda: index.state(labels, tx),
        args.repeat,
        number=100,
    )
    for name in one:
        np.testing.assert_array_equal(one[name], cached[name])

    for policy in ("nearest", "available"):
        query = _median(
            f"All PRNs, 24 h at 30 s, {policy}",
            lambda policy=policy: index.state(nav.sv.values, times, selection=policy),
            args.repeat,
        )
        # Reorder the queries to catch retrieval bugs that assume PRN or
        # time is sorted, and confirm dense and record views agree.
        reverse = broadcast_state(nav, nav.sv.values[::-1], times[::-1], selection=policy)
        for name in query:
            np.testing.assert_array_equal(query[name], reverse[name][::-1, ::-1])
        assert np.isfinite(query["position_m"][query["valid"]]).all()
        print(f"  {query['valid'].sum():,}/{query['valid'].size:,} valid positions")


if __name__ == "__main__":
    main()
