"""Compare WGS-84 transforms on a 1 Hz receiver track and satellite sky angles.

Run ``uv run python benchmarks/bench_geodesy.py``. Change the sample
count with ``--points``. Input generation is outside the timed calls.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
import tracemalloc
from functools import partial
from unittest.mock import patch

import numpy as np

from rinexpy import _native
from rinexpy.geodesy import azimuth_elevation, ecef_to_lla, lla_to_ecef, niell_mapping, vmf1


def atmospheric_mapping(repeat: int) -> None:
    """Time a single direction and a station epoch with 32 satellites."""
    angles = np.linspace(-78, 88, 32)
    for name, model in (
        ("Niell", niell_mapping),
        ("VMF1", partial(vmf1, 0.00123, 0.00059)),
    ):
        times = []
        for elevation in (31.0, angles):
            inputs = elevation, 44.35, 150.4, 119.4
            values = timeit.repeat(
                lambda fn=model, args=inputs: fn(*args), repeat=repeat, number=2000
            )
            times.append(statistics.median(values) * 1e6 / 2000)
        print(f"{name} mapping scalar {times[0]:.3f} µs, 32 elevations {times[1]:.3f} µs")


def sky_angles(rx: np.ndarray, points: int, repeat: int) -> None:
    """Time satellite directions for an epoch or an extended observing session."""
    if getattr(_native, "receiver_geometry", None) is None:
        return
    rng = np.random.default_rng(23)
    sv = rng.normal(size=(points, 3))
    sv *= 26_600_000 / np.linalg.norm(sv, axis=1, keepdims=True)
    calls = max(1, 20_000 // points)

    def angles():
        return azimuth_elevation(rx, sv)

    def elapsed():
        return statistics.median(timeit.repeat(angles, number=calls, repeat=repeat)) / calls

    with patch.object(_native, "receiver_geometry", None):
        reference = angles()
        numpy_s = elapsed()
    np.testing.assert_allclose(angles(), reference, atol=1e-9, rtol=0)
    native_s = elapsed()
    print(
        f"azimuth_elevation ({points:,}) NumPy {numpy_s * 1e6:.2f} µs, "
        f"native {native_s * 1e6:.2f} µs, {numpy_s / native_s:.1f}x"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=86_400)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(args.points, args.repeat) < 1:
        parser.error("points and repeat must be positive")
    seconds = np.arange(args.points)
    lat = 40.0 + seconds * 1e-5
    lon = -3.0 + seconds * 1e-5
    height = 700.0 + 100.0 * np.sin(seconds / 900.0)
    xyz = np.column_stack(lla_to_ecef(lat, lon, height))
    print(f"{args.points:,} samples, median of {args.repeat} runs")
    for transform, inputs in ((lla_to_ecef, (lat, lon, height)), (ecef_to_lla, xyz.T)):

        def scalar(fn=transform, data=inputs):
            return [fn(*point) for point in zip(*data)]

        def vector(fn=transform, data=inputs):
            return fn(*data)

        np.testing.assert_allclose(np.column_stack(vector()), scalar(), atol=1e-7, rtol=0)
        scalar_s = statistics.median(timeit.repeat(scalar, number=1, repeat=args.repeat))
        vector_s = statistics.median(timeit.repeat(vector, number=1, repeat=args.repeat))
        tracemalloc.start()
        vector()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"{transform.__name__} scalar {scalar_s * 1e3:.3f} ms, "
            f"array {vector_s * 1e3:.3f} ms, {scalar_s / vector_s:.1f}x, "
            f"array peak {peak / 2**20:.2f} MiB"
        )
    sky_angles(xyz[0], 32, args.repeat)
    sky_angles(xyz[0], args.points, args.repeat)
    atmospheric_mapping(args.repeat)


if __name__ == "__main__":
    main()
