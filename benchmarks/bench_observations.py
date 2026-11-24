"""Measure observation loading on full-day mixed-system files.

Run with ``uv run python benchmarks/bench_observations.py``. Set
``RINEXPY_USE_NATIVE=1`` or ``RINEXPY_USE_JIT=1`` for optional decoders.
Hatanaka decompression of CEBR and YORK happens before timing so changes
to CRINEX decompression do not obscure the RINEX reader performance.
The CEDA benchmark includes gzip decompression.
To measure a complete streaming pass, add ``--chunk-size 256``. This
fingerprints each block separately during warm-up, so compare digests
only when using the same chunk size.
For lazy loading, install the lazy extra or run with ``uv run --with
'dask[array]'`` and add ``--lazy-index``. This times indexing and graph
construction and fingerprints the coordinates and signal names only.
Use ``--times`` for a precise epoch scan including clock coordinates.
It accepts unfiltered cases or any OBS path via ``--input``.
Use ``--input path.rnx.gz`` for another observation recording. Its
decompression is timed. Add ``--indicators`` to include tracking flags.
With ``--peak-rss``, run one case per process.
The high-water mark includes imports, setup and warm-up.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import rinexpy as rp

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
CASES = {
    "cebr": ("cebr.rnx", {}),
    "cebr-gps": ("cebr.rnx", {"use": "G"}),
    "cebr-signals": ("cebr.rnx", {"meas": ["C1C", "L1C"]}),
    "cebr-gps-signals": ("cebr.rnx", {"use": "G", "meas": ["C1C", "L1C"]}),
    "cebr-indicators": ("cebr.rnx", {"useindicators": True}),
    "cebr-1min": ("cebr.rnx", {"interval": 60}),
    "cebr-15min": ("cebr.rnx", {"interval": 900}),
    "cebr-hourly": ("cebr.rnx", {"interval": 3600}),
    "ceda": ("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz", {}),
    "ceda-e1": ("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz", {"use": "E", "meas": "C1C"}),
    "ceda-15min": ("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz", {"interval": 900}),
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


def _consume(path: Path, kwargs: dict, chunk_size: int) -> None:
    for _ in rp.iter_obs_chunks(path, chunk_size=chunk_size, **kwargs):
        pass


def benchmark(
    name: str,
    path: Path,
    kwargs: dict,
    repeat: int,
    *,
    chunk_size: int | None = None,
    lazy_index: bool = False,
    times: bool = False,
) -> None:
    # Inspect the warm-up outside the timed region, then release it.
    if times:
        axis = rp.gettime(path, precise=True)
        dimensions = str(axis.size)
        digest = fingerprint(axis.coords.to_dataset())
        del axis
    elif lazy_index:
        dataset = rp.load_lazy([path], strict=True, **kwargs)
        dimensions = f"{dataset.time.size} x {dataset.sv.size}"
        result = hashlib.sha256(fingerprint(dataset.coords.to_dataset()).encode("ascii"))
        result.update(" ".join(sorted(dataset.data_vars)).encode("ascii"))
        digest = result.hexdigest()[:16]
        del dataset
    elif chunk_size is None:
        dataset = rp.load(path, **kwargs)
        dimensions = f"{dataset.time.size} x {dataset.sv.size}"
        digest = fingerprint(dataset)
        del dataset
    else:
        count = 0
        satellites = set()
        result = hashlib.sha256()
        for block in rp.iter_obs_chunks(path, chunk_size=chunk_size, **kwargs):
            count += block.sizes["time"]
            satellites.update(block.sv.values.tolist())
            result.update(fingerprint(block).encode("ascii"))
            del block
        dimensions = f"{count} x {len(satellites)}"
        digest = result.hexdigest()[:16]

    seconds = []
    for _ in range(repeat):
        start = perf_counter()
        if times:
            rp.gettime(path, precise=True)
        elif lazy_index:
            rp.load_lazy([path], strict=True, **kwargs)
        elif chunk_size is None:
            rp.load(path, **kwargs)
        else:
            _consume(path, kwargs, chunk_size)
        seconds.append(perf_counter() - start)
    print(f"{name:20} {dimensions:12} {median(seconds) * 1e3:9.3f} ms   {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--input", type=Path, action="append", help="another OBS path")
    parser.add_argument("--indicators", action="store_true", help="include flags in all cases")
    parser.add_argument("--peak-rss", action="store_true", help="report process peak RSS")
    parser.add_argument("--repeat", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--chunk-size", type=int, help="stream blocks of this many epochs")
    modes.add_argument("--lazy-index", action="store_true", help="build a Dask index and graph")
    modes.add_argument("--times", action="store_true", help="scan epoch timestamps and clocks")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.chunk_size is not None and args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.times and (args.indicators or any(CASES[key][1] for key in args.case or ())):
        parser.error("--times accepts unfiltered cases only")
    if args.peak_rss:
        try:
            import resource
        except ImportError:
            parser.error("--peak-rss requires the resource module")
    if args.lazy_index:
        try:
            import dask.array  # noqa: F401
        except ImportError:
            parser.error("--lazy-index needs the lazy extra or uv run --with 'dask[array]'")
    sources = {
        "cebr.rnx": DATA / "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz",
        "york.15o": DATA / "york0440.15d",
    }
    with TemporaryDirectory() as tmp:
        print(f"{rp.__file__} (median of {args.repeat} after warm-up)")
        if args.chunk_size is not None:
            print(f"Streaming all observations in blocks of {args.chunk_size} epochs")
        elif args.lazy_index:
            print("Lazy indexing and graph creation only, digest of coordinates and signal names")
        if args.times:
            print("case                 epochs            median       SHA-256 prefix")
        else:
            print("case                 epochs x SVs      median       SHA-256 prefix")
        cases = []
        for name in args.case or (() if args.input else CASES):
            file, options = CASES[name]
            if args.times and options:
                continue
            if file in sources:
                path = Path(tmp) / file
                if not path.exists():
                    import hatanaka

                    path.write_bytes(hatanaka.decompress(sources[file]))
            else:
                path = DATA / file
            cases.append((name, path, options))
        cases.extend((path.name, path, {}) for path in args.input or ())
        for name, path, options in cases:
            if args.indicators:
                options = {**options, "useindicators": True}
            benchmark(
                name,
                path,
                options,
                args.repeat,
                chunk_size=args.chunk_size,
                lazy_index=args.lazy_index,
                times=args.times,
            )
        if args.peak_rss:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mib = peak / (2**20 if sys.platform == "darwin" else 1024)
            print(f"Peak RSS {mib:.2f} MiB including startup, setup and all cases")


if __name__ == "__main__":
    main()
