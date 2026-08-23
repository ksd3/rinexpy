"""Replay 2018 day 200 GPS baselines against the IGS daily SINEX solution.

    uv run python benchmarks/check_rtk_baselines.py --download --antex
    uv run python benchmarks/check_rtk_baselines.py --antex --repeat 3

The default cache is ~/.cache/rinexpy/2018-200. To run offline, supply the
same files in a local directory with --folder. Downloads from SOPAC and IGS
are opt-in and checksum checked. The reference coordinates are independent
of RINEX header guesses. Only the surveyed base position enters the solve.
The timed operation includes reading each compressed OBS pair and running
the tracker. Navigation and optional antenna calibrations are loaded once.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import statistics
import time
from ftplib import FTP
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from rinexpy.antex import load_antex
from rinexpy.api import rinexnav
from rinexpy.rtk_rinex import rtk_from_rinex
from rinexpy.sinex import load_sinex, sinex_position

_PAIRS = ("WTZZ-WTZR", "ZIM2-ZIM3", "WAB2-ZIMM", "STR1-STR2")
_FILES = {
    "WTZZ00DEU_R_20182000000_01D_30S_MO.crx.gz": "ad7957ceed325e3f6d457561a1c2f56fa6f402b7ce0ee8f2aa441a5a192ce4dc",
    "WTZR00DEU_R_20182000000_01D_30S_MO.crx.gz": "23ab8ab68d5a9638f25ad6ebcfd3a56c2e5b46f410e02a68a171659503ef2f3f",
    "ZIM200CHE_R_20182000000_01D_30S_MO.crx.gz": "c60452ece00519d9dec0cab0bbb124c0f1b7a06006575a483bd1fab3d89452dd",
    "ZIM300CHE_R_20182000000_01D_30S_MO.crx.gz": "4c1277b8eb5e082334adb0260ca2b699987213d242dce38d9d2e570242c54202",
    "WAB200CHE_R_20182000000_01D_30S_MO.crx.gz": "a8ba072ac922594d5a70f81ee7f07c17267f4f20b4e301e182487e258a65c5d0",
    "ZIMM00CHE_R_20182000000_01D_30S_MO.crx.gz": "5cd3538d7950d31e317250337c03ce3bb794470c0d984cb849ad13d9ddfc1c4c",
    "STR100AUS_R_20182000000_01D_30S_MO.crx.gz": "af29d5a90440b4c43973ef8d188238d844f0a58b42b489339e492fca6879987c",
    "STR200AUS_R_20182000000_01D_30S_MO.crx.gz": "1c7652443f8e423e57f1d3ed41c18a69ee72f31d5c74b6b9ffaa665b8433ac36",
    "BRDC00IGS_R_20182000000_01D_MN.rnx.gz": "fd50c548320141c0fc2ded31f2f072025c582507bc4087e283c4dc9b7e179449",
    "igs18p20104.ssc.Z": "df53e8c7b99c48209942c5f493c8e36a4beb1579197b95baf2b2c7e926cc93b7",
    "igs14.atx": "dace943a12ae87dc70c4e2a1811244bcc3054ce5f17504313309af923d023b5f",
}


def _download(name: str) -> bytes:
    if name.endswith(".atx"):
        with urlopen("https://files.igs.org/pub/station/general/" + name, timeout=90) as response:
            return response.read()
    directory = "/pub/products/2010/" if name.endswith(".ssc.Z") else "/pub/rinex/2018/200/"
    with FTP("garner.ucsd.edu", timeout=90) as server:
        server.login()
        content = io.BytesIO()
        server.retrbinary("RETR " + directory + name, content.write)
        return content.getvalue()


def _file(folder: Path, key: str, download: bool) -> Path:
    name = next(name for name in _FILES if name.startswith(key))
    path = folder / name
    if path.exists():
        raw = path.read_bytes()
    elif download:
        raw = _download(name)
    else:
        raise FileNotFoundError(f"{path} is missing, use --download to obtain it")
    if hashlib.sha256(raw).hexdigest() != _FILES[name]:
        raise ValueError(f"unexpected checksum for {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare paired RINEX RTK to daily SINEX positions"
    )
    parser.add_argument("--folder", type=Path, default=Path("~/.cache/rinexpy/2018-200"))
    parser.add_argument("--download", action="store_true", help="fetch missing public files")
    parser.add_argument("--antex", action="store_true", help="apply calibrated receiver offsets")
    parser.add_argument("--pair", action="append", choices=_PAIRS, help="select one or more pairs")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--min-likelihood-ratio", type=float, default=10_000.0)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    def source(key: str) -> Path:
        return _file(args.folder.expanduser(), key, args.download)

    reference = load_sinex(source("igs18"))
    nav = rinexnav(source("BRDC"), use="G", records=True)
    antennas = load_antex(source("igs14")) if args.antex else None
    print("pair       length(m)  fixed/total  partial  median/p95/max 3D fixed error(m)  time(s)")
    for pair in args.pair or _PAIRS:
        left, right = pair.split("-")
        rover, base = source(left), source(right)
        target, known = sinex_position(reference, left), sinex_position(reference, right)
        elapsed = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            track = rtk_from_rinex(
                rover,
                base,
                nav,
                base_position_ecef=known,
                antex=antennas,
                min_likelihood_ratio=args.min_likelihood_ratio,
            )
            elapsed.append(time.perf_counter() - start)
        fixed = track.status.values == "fixed"
        partial = np.count_nonzero(track.status.values == "partial")
        if len(fixed) != 2880 or not fixed.any():
            raise ValueError(f"{pair} has no fixed solution or an incomplete day")
        error = np.linalg.norm(track.position.values[fixed] - target, axis=1)
        median, p95, worst = np.percentile(error, [50, 95, 100])
        print(
            f"{pair}  {np.linalg.norm(target - known):9.2f}  {fixed.sum():5d}/{len(fixed)}"
            f"   {partial:6d}       {median:.4f} / {p95:.4f} / {worst:.4f}"
            f"          {statistics.median(elapsed):.3f}"
        )


if __name__ == "__main__":
    main()
