"""Measure single-epoch positioning and static batch least squares.

Run ``OPENBLAS_NUM_THREADS=1 uv run python benchmarks/bench_positioning.py``
to compare 96 epochs. Add ``--epochs 2880`` to exercise the reduced solver
on a full day at 30 seconds. Older versions build dense matrices and can
require several gigabytes for that size.

Orbit geometry comes from the bundled IGS product. Ranges, clocks, noise
and the constant phase ambiguity per satellite are synthetic. With ``--slips``,
inject known offsets and compare fits with and without resets. Timing
excludes product I/O, interpolation, masking and observation generation.
The memory figure is peak allocation tracked by tracemalloc during one
solve. It omits any private BLAS or LAPACK workspace.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
import tracemalloc
from pathlib import Path

import numpy as np

from rinexpy import _native, interpolate_sp3, load_sp3
from rinexpy.geodesy import azimuth_elevation, lla_to_ecef
from rinexpy.positioning import (
    ppp_solve_code_only,
    ppp_solve_static_batch,
    spp_solve,
    spp_solve_raim,
)

_C = 299_792_458.0
_SP3 = Path(__file__).resolve().parents[1] / "tests" / "data" / "igs19362.sp3c"


def observations(n: int):
    orbit = load_sp3(_SP3)
    seconds = np.arange(n) * 86_400.0 / n
    times = orbit.time.values[0] + np.rint(1e9 * seconds).astype("timedelta64[ns]")
    sv = 1000.0 * interpolate_sp3(orbit, times).position.values
    rx = np.array(lla_to_ecef(40.0, -3.0, 100.0))
    _, el = azimuth_elevation(rx, sv.reshape(-1, 3))
    el = el.reshape(sv.shape[:2])
    visible = el >= 10.0
    rng = np.random.default_rng(17)
    amb = rng.uniform(-200.0, 200.0, sv.shape[1])
    satellite = rng.uniform(-1e-4, 1e-4, el.shape)
    receiver_m = 750.0 + 250.0 * np.sin(seconds * 2.0 * np.pi / 86_400.0)
    tropo = 2.5 / np.sin(np.deg2rad(np.maximum(el, 5.0)))
    common = np.linalg.norm(sv - rx, axis=2) + receiver_m[:, None] - _C * satellite + tropo
    code = np.where(visible, common + rng.normal(0.0, 0.4, el.shape), np.nan)
    phase = np.where(visible, common + amb + rng.normal(0.0, 0.003, el.shape), np.nan)
    return rx, sv, satellite, tropo, code, phase


def _measure(solve, repeat):
    result = solve()
    elapsed = statistics.median(timeit.repeat(solve, number=1, repeat=repeat))
    tracemalloc.start()
    solve()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed * 1e3, peak / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--slips", action="store_true", help="inject and model phase offsets")
    args = parser.parse_args()
    if args.repeat < 1 or not 1 <= args.epochs <= 86_400:
        parser.error("choose 1 to 86,400 epochs and a positive repeat count")
    rx, sv, satellite, tropo, code, phase = observations(args.epochs)
    i = int(np.argmax(np.isfinite(code).sum(axis=1)))
    mask = np.isfinite(code[i])
    xyz = sv[i, mask]
    sat = satellite[i, mask]
    delay = tropo[i, mask]
    measured = code[i, mask]
    pr = measured + _C * sat - delay
    faulty = pr.copy()
    faulty[1] += 250.0

    print(f"{_SP3.name}, {mask.sum()} visible satellites, native SPP={_native.have_spp_solve()}")
    for label, solve in (
        ("SPP", lambda: spp_solve(xyz, pr)),
        ("Code PPP", lambda: ppp_solve_code_only(measured, xyz, sat, tropospheric_delay_m=delay)),
        ("RAIM clean", lambda: spp_solve_raim(xyz, pr)),
        ("RAIM +250 m", lambda: spp_solve_raim(xyz, faulty)),
    ):
        sol = solve()
        if np.linalg.norm(sol["position"] - rx) > 5.0:
            raise RuntimeError(f"{label} position missed the 5 m tolerance")
        if sol.get("raim_failed", False):
            raise RuntimeError(f"{label} failed the residual test")
        elapsed = statistics.median(timeit.repeat(solve, number=200, repeat=args.repeat))
        print(f"{label:16s} {elapsed * 1e6 / 200:10.2f} µs/epoch")

    initial = tuple(rx + [10.0, -10.0, 5.0])

    def batch():
        return ppp_solve_static_batch(
            code, phase, sv, satellite, tropo=tropo, initial_position=initial
        )

    sol, ms, mib = _measure(batch, args.repeat)
    err = np.linalg.norm(sol["position"] - rx)
    if not np.isfinite(err) or err > 5.0:
        raise RuntimeError("static batch solution missed the 5 m tolerance")
    print(f"{args.epochs:,} epochs, {np.isfinite(code).sum():,} code/phase pairs")
    print(f"Static batch {ms:.3f} ms, {mib:.2f} MiB, 3D error {err:.5f} m")
    if not args.slips:
        return

    # Flags are known here. Real tracks need independent slip detection
    # or receiver indicators.
    rng = np.random.default_rng(71)
    rate = min(0.01, 86_400 / args.epochs / 300)
    flags = (rng.random(phase.shape) < rate) & np.isfinite(phase)
    jumped = phase + np.cumsum(rng.normal(0.0, 10.0, phase.shape) * flags, axis=0)
    ignored = ppp_solve_static_batch(
        code, jumped, sv, satellite, tropo=tropo, initial_position=initial
    )

    def segmented():
        return ppp_solve_static_batch(
            code,
            jumped,
            sv,
            satellite,
            tropo=tropo,
            initial_position=initial,
            slip_mask=flags,
            split_on_gaps=True,
        )

    fitted, ms, mib = _measure(segmented, args.repeat)
    print(f"{flags.sum():,} injected offsets, {len(fitted['arc_sv_index']):,} phase arcs")
    print(
        f"Segmented fit {ms:.3f} ms, {mib:.2f} MiB, "
        f"3D error {np.linalg.norm(ignored['position'] - rx):.5f} m without resets, "
        f"{np.linalg.norm(fitted['position'] - rx):.5f} m with resets"
    )


if __name__ == "__main__":
    main()
