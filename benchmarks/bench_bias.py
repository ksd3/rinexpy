"""Benchmark scalar and whole-day GPS code bias queries.

Run ``uv run python benchmarks/bench_bias.py [product.BIA.gz] --repeat 15``.
Uses synthetic OSBs if no file is supplied. For an independent real case,
save this public CODE MGEX product locally and pass it as the first argument.

https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2024/COD0MGXFIN_20241000000_01D_01D_OSB.BIA.gz

Scalar measurements compare the same individual satellite lookup with and
without indexing. The daily array case also combines receiver biases and
checks each satellite against scalar lookups at three epochs.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import numpy as np

from rinexpy.dcb import BiasIndex, get_bias, read_bsx

_T = TypeVar("_T")


def _measure(label: str, fn: Callable[[], _T], repeat: int) -> _T:
    result = fn()
    elapsed = statistics.median(timeit.repeat(fn, repeat=repeat, number=1))
    print(f"{label:38s} {elapsed * 1e6:10,.1f} µs")
    return result


def _synthetic() -> list[dict]:
    rows = []
    for system, n in (("G", 32), ("E", 30), ("J", 4)):
        for code in ("C1C", "C2W", "C5Q"):
            for i in range(256 + n):
                station = "" if i < n else ("ABMF" if i == n else f"S{i:03d}")
                rows.append(
                    {
                        "prn": f"{system}{i + 1:02d}" if not station else system,
                        "station": station,
                        "obs1": code,
                        "start": datetime(2024, 4, 9, tzinfo=UTC),
                        "end": datetime(2024, 4, 10, tzinfo=UTC),
                        "unit": "ns",
                        "value": (i % 17 - 8) * (1 if system == "G" else 2),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", nargs="?", type=Path)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--station", default="ABMF")
    parser.add_argument("--step", type=int, default=30)
    args = parser.parse_args()
    if args.repeat < 1 or args.step < 1:
        parser.error("--repeat and --step must be positive")
    if args.product:
        records = _measure("Read Bias-SINEX", lambda: read_bsx(args.product), args.repeat)
    else:
        records = _synthetic()
    satellite_osbs = [
        row
        for row in records
        if row["prn"].startswith("G")
        and len(row["prn"]) == 3
        and not row["station"]
        and row["obs1"].startswith("C")
        and row.get("bias_type", "OSB") == "OSB"
    ]
    keys = sorted({(row["prn"], row["obs1"]) for row in satellite_osbs})
    start = next((row["start"] for row in satellite_osbs if row["start"] is not None), None)
    if not keys or start is None:
        parser.error("expected dated GPS satellite code OSBs")
    day = np.datetime64(start.replace(tzinfo=None), "D")
    epochs = day + np.arange(0, 86400, args.step).astype("timedelta64[s]")
    epoch = epochs[0]
    print(f"{len(records):,} records, {len(keys)} GPS code keys, median of {args.repeat} runs")
    index = _measure("Build bias index", lambda: BiasIndex(records), args.repeat)
    linear = _measure(
        "One epoch, scalar record list",
        lambda: [get_bias(records, prn=sv, obs1=code, epoch=epoch) for sv, code in keys],
        args.repeat,
    )
    indexed = _measure(
        "One epoch, scalar index",
        lambda: [index.get(prn=sv, obs1=code, epoch=epoch) for sv, code in keys],
        args.repeat,
    )
    assert linear == indexed
    day_bias = _measure(
        "Full day, satellite and receiver",
        lambda: np.stack(
            [index.osb_m(epochs, prn=sv, obs_code=c, station=args.station) for sv, c in keys],
            axis=1,
        ),
        args.repeat,
    )
    for i in (0, len(epochs) // 2, len(epochs) - 1):
        for j, (sv, code) in enumerate(keys):
            sat = index.get(prn=sv, obs1=code, epoch=epochs[i]) or 0
            rx = None
            if args.station:
                for owner in (sv, "G", ""):
                    rx = index.get(prn=owner, station=args.station, obs1=code, epoch=epochs[i])
                    if rx is not None:
                        break
            assert day_bias[i, j] == sat + (rx or 0)
    print(f"{day_bias.size:,} combined biases on {day} at {args.step} s for {args.station}")


if __name__ == "__main__":
    main()
