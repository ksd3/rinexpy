"""Measure complete RINEX observation exports, checking every reread.

Run with ``uv run python benchmarks/bench_writer.py [--indicators]``.
The timed section includes closing and replacing the file. Input reads and
correctness checks are excluded. Traced memory is measured separately.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

import xarray as xr

import rinexpy as rp

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
FILES = [
    "P43300USA_R_20190012056_17M_15S_MO.crx",
    "york0440.15d",
    "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz",
]


def measure(source: Path, path: Path, *, repeat: int, indicators: bool) -> None:
    obs = rp.load(source, useindicators=indicators)
    version = int(obs.attrs["version"])
    rp.to_rinex_obs(obs, path, version=version)
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        rp.to_rinex_obs(obs, path, version=version)
        samples.append(time.perf_counter() - start)
        xr.testing.assert_equal(obs, rp.load(path, useindicators=indicators))
    tracemalloc.start()
    try:
        rp.to_rinex_obs(obs, path, version=version)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    elapsed = statistics.median(samples)
    rate = path.stat().st_size / 1e6 / elapsed
    print(
        f"{source.name:43} {elapsed * 1000:8.2f} ms {rate:6.1f} MB/s {peak / 2**20:6.2f} MiB peak",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--indicators", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    print(f"Median of {args.repeat} warm writes, indicators={args.indicators}")
    with tempfile.TemporaryDirectory() as tmp:
        for source in FILES:
            measure(
                DATA / source,
                Path(tmp) / "export.rnx",
                repeat=args.repeat,
                indicators=args.indicators,
            )


if __name__ == "__main__":
    main()
