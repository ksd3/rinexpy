"""Measure observation loading on full-day mixed-system files.

Run with ``uv run python benchmarks/bench_observations.py``. Set
``RINEXPY_USE_NATIVE=1`` or ``RINEXPY_USE_JIT=1`` for optional decoders.
Hatanaka decompression of CEBR and YORK happens before timing so changes
to CRINEX decompression do not obscure the RINEX reader performance.
The CEDA benchmark includes gzip decompression.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import hatanaka
import numpy as np

import rinexpy as rp

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
CASES = {
    "cebr": ("cebr.rnx", {}),
    "cebr-gps": ("cebr.rnx", {"use": "G"}),
    "cebr-signals": ("cebr.rnx", {"meas": ["C1C", "L1C"]}),
    "cebr-gps-signals": ("cebr.rnx", {"use": "G", "meas": ["C1C", "L1C"]}),
    "cebr-indicators": ("cebr.rnx", {"useindicators": True}),
    "cebr-15min": ("cebr.rnx", {"interval": 900}),
    "ceda": ("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz", {}),
    "ceda-e1": ("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz", {"use": "E", "meas": "C1C"}),
    "york": ("york.15o", {}),
    "york-c1": ("york.15o", {"meas": "C1"}),
    "york-indicators": ("york.15o", {"useindicators": True}),
    "ab43": ("ab430140.18o.zip", {}),
}


def fingerprint(dataset) -> str:
    """Include every signal and coordinate, excluding descriptive attributes."""
    result = hashlib.sha256()
    for name in sorted(dataset.variables):
        result.update(name.encode())
        result.update(np.ascontiguousarray(dataset[name].values).view(np.uint8))
    return result.hexdigest()[:16]


def benchmark(name: str, path: Path, kwargs: dict, repeat: int) -> None:
    # Inspect the warm-up outside the timed region, then release it.
    dataset = rp.load(path, **kwargs)
    dimensions = f"{dataset.time.size} x {dataset.sv.size}"
    digest = fingerprint(dataset)
    del dataset

    seconds = []
    for _ in range(repeat):
        start = perf_counter()
        rp.load(path, **kwargs)
        seconds.append(perf_counter() - start)
    print(f"{name:20} {dimensions:12} {median(seconds) * 1e3:9.3f} ms   {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    sources = {
        "cebr.rnx": DATA / "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz",
        "york.15o": DATA / "york0440.15d",
    }
    with TemporaryDirectory() as tmp:
        print(f"{rp.__file__} (median of {args.repeat} after warm-up)")
        print("case                 epochs x SVs      median       SHA-256 prefix")
        for name in args.case or CASES:
            file, options = CASES[name]
            if file in sources:
                path = Path(tmp) / file
                if not path.exists():
                    path.write_bytes(hatanaka.decompress(sources[file]))
            else:
                path = DATA / file
            benchmark(name, path, options, args.repeat)


if __name__ == "__main__":
    main()
