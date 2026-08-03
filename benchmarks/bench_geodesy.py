"""Compare scalar and array WGS-84 transforms on a 1 Hz receiver track.

Run ``uv run python benchmarks/bench_geodesy.py``. Change the sample
count with ``--points``. Input generation is outside the timed calls.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
import tracemalloc

import numpy as np

from rinexpy.geodesy import ecef_to_lla, lla_to_ecef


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


if __name__ == "__main__":
    main()
