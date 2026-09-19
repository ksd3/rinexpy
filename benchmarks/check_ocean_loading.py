"""Compare BLQ station motions with the official IERS HARDISP executable.

    uv run --extra ocean python benchmarks/check_ocean_loading.py --download --hardisp ./hardisp

Supply a local build of the IERS program from
https://iers-conventions.obspm.fr/content/chapter7/software/hardisp/
The default data are the Australian FES2014b PREM CE ocean-loading table
from https://github.com/bmatv/AU-OTLD-BLQ. Supply --blq for other tables.
No download or compilation is performed unless explicitly requested.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np

import rinexpy as rp

_URL = (
    "https://raw.githubusercontent.com/bmatv/AU-OTLD-BLQ/"
    "0a82b94f90d45cbf523bcf372a226938013d7a22/GA_FES2014b_PREM_CE.blq"
)
_DIGEST = "42e59249593622723d4e4d18d881efb5ea18a5a9d55bb3f75a09dac0e20e2280"


def _australian_sites() -> dict:
    with urlopen(_URL, timeout=45) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != _DIGEST:
        raise ValueError("unexpected Australian BLQ download")
    return rp.read_blq(io.StringIO(data.decode("ascii")))


def _reference(program: Path, site: dict) -> np.ndarray:
    # HARDISP reads fixed columns, with no site or comment lines.
    rows = []
    for field, precision in (("amp", 5), ("phase", 1)):
        for component in ("radial", "west", "south"):
            data = site[f"{field}_{component}"]
            cells = [f"{x:7.{precision}f}" for x in data]
            if any(len(cell) != 7 or float(cell) != x for cell, x in zip(cells, data, strict=True)):
                raise ValueError("the BLQ data would lose precision in HARDISP input")
            rows.append(" " + "".join(cells))
    result = subprocess.run(
        [program, "2018", "7", "19", "0", "0", "0", "2880", "30"],
        input="\n".join(rows) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    usw = np.loadtxt(io.StringIO(result.stdout))
    if usw.shape != (2880, 3) or not np.isfinite(usw).all():
        raise ValueError("expected 2,880 valid up, south, west triples from HARDISP")
    return usw[:, [2, 1, 0]] * [-1, -1, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardisp", type=Path, required=True, help="Path to local IERS executable")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--blq", type=Path)
    source.add_argument("--download", action="store_true", help="Get the pinned Australian table")
    args = parser.parse_args()
    program = args.hardisp.expanduser().resolve(strict=True)
    sites = _australian_sites() if args.download else rp.read_blq(args.blq)
    utc = np.datetime64("2018-07-19") + np.arange(2880) * np.timedelta64(30, "s")

    errors: dict[int, list[np.ndarray]] = {11: [], 342: []}
    elapsed: dict[int, list[float]] = {11: [], 342: []}
    for site in sites.values():
        expected = _reference(program, site)
        for number in errors:
            start = perf_counter()
            actual = rp.ocean_tide_loading_displacement(site, utc, constituents=number)
            elapsed[number].append((perf_counter() - start) * 1000)
            errors[number].append(np.linalg.norm(actual - expected, axis=1) * 1000)
    print(f"{len(sites)} sites, {len(sites) * len(utc):,} epochs, 19 July 2018 UTC")
    for number, distances in errors.items():
        med, p95, worst = np.percentile(distances, [50, 95, 100])
        print(
            f"{number} tides, median, p95 and maximum 3D difference in mm "
            f"{med:.7f} {p95:.7f} {worst:.7f}, median solver {np.median(elapsed[number]):.3f} ms"
        )
    if args.download and not np.all(np.asarray(errors[342]) < 0.002):
        raise ValueError("expanded model differs by more than 2 micrometres on the reference set")


if __name__ == "__main__":
    main()
