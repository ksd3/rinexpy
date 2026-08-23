"""Time network ambiguity resolution on a common GPS sky.

Run with one BLAS thread, for example

    OPENBLAS_NUM_THREADS=1 uv run python benchmarks/bench_network_dd.py

Each baseline reuses the same noisy rover observations. The surveyed bases
have independent clocks, code noise and carrier ambiguities. A shared sky
represents short baselines after light-time and clock corrections.
"""

from __future__ import annotations

from statistics import median
from timeit import repeat

import numpy as np

from rinexpy.multifreq import LAMBDA_L1
from rinexpy.network_dd import network_dd_solve_ar


def _network(n_bases: int, n_sv: int) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(n_sv)
    rover = np.array([6_378_137.0, 0.0, 0.0])
    az = rng.uniform(0, 2 * np.pi, n_sv)
    up = rng.uniform(0.2, 0.99, n_sv)
    horizontal = np.sqrt(1 - up**2)
    directions = np.column_stack((up, horizontal * np.sin(az), horizontal * np.cos(az)))
    slant = np.sqrt(26_560_000.0**2 - (rover[0] * horizontal) ** 2) - rover[0] * up
    satellites = rover + slant[:, None] * directions

    def observed(station):
        distance = np.linalg.norm(satellites - station, axis=1) + rng.normal(0, 1e5)
        code = distance + rng.normal(0, 0.1, n_sv)
        phase = distance / LAMBDA_L1 + rng.integers(-2000, 2000, n_sv)
        return code, phase + rng.normal(0, 0.005, n_sv)

    pr, lr = observed(rover)
    blocks = []
    for _ in range(n_bases):
        base = rover + rng.normal(0, 100, 3)
        pb, lb = observed(base)
        blocks.append(
            {
                "base_position": base,
                "sv_positions": satellites,
                "rover_pr": pr,
                "base_pr": pb,
                "rover_phase": lr,
                "base_phase": lb,
            }
        )
    return blocks, rover


def _benchmark(bases: int, satellites: int) -> None:
    network, rover = _network(bases, satellites)

    def solve():
        return network_dd_solve_ar(
            network,
            wavelength=LAMBDA_L1,
            initial_rover=tuple(network[0]["base_position"]),
            sigma_pr_m=0.1,
            sigma_phase_cycles=0.005,
        )

    result = solve()
    if not result["all_fixed"]:
        raise ValueError(f"no complete integer fix with {bases} bases and {satellites} SVs")
    error = np.linalg.norm(result["fixed_rover_position"] - rover)
    elapsed = median(repeat(solve, number=15, repeat=5)) / 15
    print(
        f"{bases:2d} bases  {satellites:2d} SVs  {elapsed * 1e3:8.3f} ms   3D error {error * 1e3:.2f} mm"
    )


if __name__ == "__main__":
    for count, size in ((4, 12), (10, 14), (20, 12)):
        _benchmark(count, size)
