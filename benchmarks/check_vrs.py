"""Replay four nearby receivers on 2018-07-19 and check VRS invariants.

    uv run --extra lzw --extra native python benchmarks/check_vrs.py --download

Use --folder with an existing benchmarks/igs_2018.py archive to work offline.
These comparisons check the identity at the master, transfer of its carrier
cycles and consistency with single-epoch synthesis. The shifted receiver is
hypothetical. This experiment does not estimate positioning accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy.positioning import apply_light_time_and_earth_rotation
from rinexpy.vrs import synthesize_vrs

if __package__:
    from .igs_2018 import DEFAULT_FOLDER, product, station_file
else:
    from igs_2018 import DEFAULT_FOLDER, product, station_file

_L1 = 299_792_458 / 1_575_420_000
_SITES = ("ZIM2", "ZIM3", "ZIMJ", "ZIMM")


def network(folder: Path, download: bool) -> list[dict]:
    """Use the same epoch and satellite axes at all stations."""
    orbit = rp.stitch_sp3(
        *(product(folder, f"igs2010{d}.sp3.Z", download) for d in (3, 4, 5)),
        mask_missing=True,
    )
    inputs = [
        rp.load(station_file(folder, site, 200, download), use="G", meas=["C1C", "L1C"])
        for site in _SITES
    ]
    stations = xr.align(*inputs, join="inner")
    bases = []
    for obs in stations:
        xyz = np.asarray(obs.attrs["position"])
        sat = apply_light_time_and_earth_rotation(
            orbit, obs.time.values, xyz, obs.sv.values, extrapolate=False, max_gap=900
        )
        bases.append(
            {
                "base_position": xyz,
                "sv_positions": sat,
                "sv": obs.sv.values,
                "pr": obs.C1C.values.copy(),
                "phase": obs.L1C.values,
            }
        )
    if not bases[0]["pr"].size:
        raise ValueError("no shared GPS observations")
    return bases


def _level_code(bases: list[dict]) -> None:
    """Remove the median common-mode range difference relative to ZIM2."""
    residuals = [
        b["pr"] - np.linalg.norm(b["sv_positions"] - b["base_position"], axis=-1) for b in bases
    ]
    for base, residual in zip(bases[1:], residuals[1:], strict=True):
        delta = np.ma.masked_invalid(residual - residuals[0])
        base["pr"] -= np.ma.median(delta, axis=1, keepdims=True).filled(np.nan)


def _single(bases: list[dict], target: tuple, i: int) -> dict:
    rows = [
        {k: v[i] if k in {"sv_positions", "pr", "phase"} else v for k, v in b.items()}
        for b in bases
    ]
    return synthesize_vrs(rows, target, wavelength=_L1)


def run(bases: list[dict], repeat: int) -> None:
    """Check every link with both forms of the same inputs before timing."""
    master = bases[0]
    xyz = master["base_position"]
    anchor = synthesize_vrs(bases, tuple(xyz), wavelength=_L1)
    for key in ("pr", "phase", "sv_positions"):
        np.testing.assert_array_equal(anchor[key], master[key])
    _level_code(bases)
    target = tuple(xyz + np.array([0.5, 1.0, 1.0]))
    count = len(master["pr"])

    def batch():
        return synthesize_vrs(bases, target, wavelength=_L1)

    def loop():
        for i in range(count):
            _single(bases, target, i)

    result = batch()
    sat = result["sv_positions"]
    delta = np.linalg.norm(sat - target, axis=-1) - np.linalg.norm(sat - xyz, axis=-1)
    np.testing.assert_allclose(result["phase"], master["phase"] + delta / _L1, rtol=0, atol=1e-7)
    for i in range(count):
        row = _single(bases, target, i)
        for key in ("pr", "phase"):
            np.testing.assert_allclose(row[key], result[key][i], atol=1e-7, rtol=0)
    print(count, "epochs", len(master["sv"]), "satellites")
    for key in ("pr", "phase"):
        print(key, int(np.isfinite(result[key]).sum()), "finite results")
    times = {batch: [], loop: []}
    for i in range(repeat):
        for fn in (batch, loop) if i % 2 == 0 else (loop, batch):
            start = perf_counter()
            fn()
            times[fn].append((perf_counter() - start) * 1000)
    print(f"batch {median(times[batch]):.3f} ms, epoch loop {median(times[loop]):.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    run(network(args.folder, args.download), args.repeat)


if __name__ == "__main__":
    main()
