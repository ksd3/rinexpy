"""Benchmark indexed GLONASS states using a local daily RINEX NAV file.

Run ``uv run python benchmarks/bench_glonass.py [path] --repeat 15``.
The default is the bundled mixed ELKO day. Supply a merged navigation
product to benchmark full satellite coverage. File reads are untimed.
Each call returns positions, velocities, clock terms, channels and masks.
The separate traced peak includes allocated outputs but excludes persistent
arrays constructed before that call. It is not a process RSS measurement.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np

from rinexpy import rinexnav
from rinexpy.broadcast import GlonassEphemeris, glonass_state

_DEFAULT = Path(__file__).resolve().parents[1] / "tests/data/ELKO00USA_R_20182100000_01D_MN.rnx.gz"


def _measure(
    label: str, fn: Callable[[], dict[str, np.ndarray]], repeat: int, number: int = 1
) -> dict[str, np.ndarray]:
    result = fn()
    samples = timeit.repeat(fn, number=number, repeat=repeat)
    median = statistics.median(samples) * 1e6 / number
    tracemalloc.start()
    try:
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"{label:35s} {median:10,.1f} µs  {peak / 1024:10,.1f} KiB peak")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nav", type=Path, nargs="?", default=_DEFAULT)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--step", type=int, default=30, help="Receiver interval in seconds")
    args = parser.parse_args()
    if args.repeat < 1 or args.step < 1:
        parser.error("--repeat and --step must be positive")

    nav = rinexnav(args.nav, use={"R"}, records=True)
    if "health" not in nav or "X" not in nav:
        parser.error("expected GLONASS FDMA ephemerides")
    mask = (nav.sv.values.astype("U1") == "R") & (nav.health.values == 0)
    if "message_type" in nav.coords:
        mask &= nav.message_type.values == "FDMA"
    if not mask.any():
        parser.error("no healthy GLONASS FDMA ephemeris found")
    first = np.flatnonzero(mask)[0]
    prn = nav.sv.values[first]
    tx = nav.time.values[first] + np.timedelta64(831414, "ms")
    labels = np.unique(nav.sv.values[mask])
    dates, counts = np.unique(nav.time.values[mask].astype("datetime64[D]"), return_counts=True)
    start = dates[counts.argmax()]
    ticks = start + np.arange(0, 86400, args.step).astype("timedelta64[s]")
    delays = (68 + np.arange(labels.size) % 13).astype("timedelta64[ms]")
    transmit = ticks[:, None] - delays

    print(f"{args.nav.name}, median of {args.repeat} runs, {start} UTC, {args.step} s")
    model = GlonassEphemeris(nav)
    scalar = _measure("Cached, one satellite", lambda: model.state(prn, tx), args.repeat, 30)
    assert scalar["valid"].item()
    fresh = _measure(
        "Fresh index, full day", lambda: glonass_state(nav, labels, transmit), args.repeat
    )
    cached = _measure(
        "Cached index, reversed full day",
        lambda: model.state(labels[::-1], transmit[::-1, ::-1]),
        args.repeat,
    )
    assert fresh["valid"].any()
    for name in fresh:
        np.testing.assert_array_equal(fresh[name], cached[name][::-1, ::-1])
    print(f"{fresh['valid'].sum():,}/{transmit.size:,} valid states")


if __name__ == "__main__":
    main()
