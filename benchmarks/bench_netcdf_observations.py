"""Time opening, selecting, materializing and closing a NetCDF observation cache.

Run ``uv run --extra netcdf python benchmarks/bench_netcdf_observations.py``.
Use ``--case dense --hz 10`` to decimate 864,000 synthetic epochs. The real
CEBR and YORK recordings include tracking indicators. Each case verifies
the result against literal slices before timing. Initial RINEX parsing and
archive creation are excluded.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import xarray as xr
from bench_observations import DATA, fingerprint

import rinexpy as rp
from rinexpy.netcdf import write_dataset

_RECORDINGS = {
    "cebr": ("CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz", "C1C"),
    "york": ("york0440.15d", "C1"),
}


def _dense(hz: int) -> xr.Dataset:
    """An exactly spaced, full day of eight GPS code channels."""
    n = hz * 86400
    time = np.datetime64("2019-07-19", "ns") + np.arange(n) * np.timedelta64(1000 // hz, "ms")
    values = 2e7 + np.arange(n * 8).reshape(n, 8)
    return xr.Dataset(
        {"C1C": (("time", "sv"), values, {"systems": "G"})},
        coords={"time": time, "sv": [f"G{j:02d}" for j in range(1, 9)]},
        attrs={"rinextype": "obs", "version": 3.05},
    )


def _measure(case: str, path: Path, repeat: int, hz: int) -> None:
    if case == "dense":
        data = _dense(hz)
        signal, interval, stride = "C1C", 30, 30 * hz
    else:
        recording, signal = _RECORDINGS[case]
        data = rp.load(DATA / recording, useindicators=True)
        interval, stride = 300, 10
    write_dataset(data, path, group="OBS")
    options = {"use": "G", "meas": signal, "interval": interval}
    gps = np.flatnonzero(np.char.startswith(data.sv.values.astype(str), "G"))
    expected = data[[name for name in data if str(name).startswith(signal)]].isel(
        time=slice(None, None, stride), sv=gps
    )
    n = data.time.size
    del data
    with rp.load(path, **options) as subset:
        xr.testing.assert_equal(subset.load(), expected)
        digest = fingerprint(subset)
    elapsed = []
    for _ in range(repeat):
        start = perf_counter()
        with rp.load(path, **options) as subset:
            subset.load()
        elapsed.append(perf_counter() - start)
    print(f"{case:8} {n:7} -> {expected.time.size:4}   {1000 * median(elapsed):8.3f} ms   {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cases = ("dense", *_RECORDINGS)
    parser.add_argument("--case", choices=cases, action="append")
    parser.add_argument("--hz", choices=[1, 5, 10], default=1, type=int)
    parser.add_argument("--repeat", default=7, type=int)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    print(f"{rp.__file__} (median of {args.repeat} after warm-up)")
    with TemporaryDirectory() as folder:
        for i, case in enumerate(args.case or cases):
            _measure(case, Path(folder) / f"day{i}.nc", args.repeat, args.hz)


if __name__ == "__main__":
    main()
