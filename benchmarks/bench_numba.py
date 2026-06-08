"""Compare actual OBS kernels on the bundled CEBR GPS measurements.

Run with ``uv run python benchmarks/bench_numba.py`` after installing the
optional decoders. This measures conversion of prepacked fields, excluding
file I/O, Hatanaka decompression, Numba compilation and dataset assembly.
See ``bench_observations.py`` for end-to-end loading benchmarks.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import hatanaka
import numpy as np

from rinexpy import _jit, _native
from rinexpy.headers import obsheader3
from rinexpy.obs3 import _decode_sv_line

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"


def main() -> None:
    path = DATA / "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
    with StringIO(hatanaka.decompress(path).decode("ascii")) as stream:
        n_obs = len(obsheader3(stream)["fields"]["G"])
        rows = [line[3:].rstrip().ljust(n_obs * 16) for line in stream if line.startswith("G")]

    flat = np.frombuffer("".join(rows).encode("ascii"), dtype=np.uint8)
    count = len(rows) * n_obs
    assert flat.size == count * 16
    expected = np.stack([_decode_sv_line(row, n_obs) for row in rows]).reshape(len(rows), -1)
    print(f"CEBR GPS, {len(rows)} rows x {n_obs} cells, median of 21 after warm-up")
    for name, backend in [("Numba", _jit), ("native", _native)]:
        if not backend.is_available():
            print(f"{name} unavailable")
            continue
        for kernel in ("decode_obs_batch", "decode_obs_values"):
            decoder = getattr(backend, kernel, None)
            if decoder is None:
                continue
            result = decoder(flat, len(rows), n_obs)
            truth = expected if kernel == "decode_obs_batch" else expected[:, ::3]
            np.testing.assert_array_equal(result, truth)
            durations = []
            for _ in range(21):
                start = perf_counter_ns()
                decoder(flat, len(rows), n_obs)
                durations.append(perf_counter_ns() - start)
            print(f"{name:8} {kernel:18} {median(durations) / count:7.3f} ns/cell")


if __name__ == "__main__":
    main()
