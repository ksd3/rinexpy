"""Compare native wheel builds on identical observation and positioning work.

Run this script once per environment with the candidate wheel installed.
It uses the bundled CEBR receiver day and deterministic filter inputs.
Pass --cache to include local CODE, IGS and GMSD7 products when available.

    uv run --no-sync python benchmarks/bench_native_build.py --repeat 9
    uv run --no-sync python benchmarks/bench_native_build.py --cache /tmp/igs_real_cache
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from timeit import repeat

import hatanaka
import numpy as np
import rinexpy_native
from bench_kalman import observations, replay
from bench_observations import fingerprint

import rinexpy as rp
from rinexpy import _native, qc, rtcm3
from rinexpy.ionex import interp_tec, load_ionex
from rinexpy.lambda_ar import integer_least_squares

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    os.environ["RINEXPY_USE_NATIVE"] = "1"
    extension = Path(rinexpy_native._ext.__file__)
    print(f"{extension} ({extension.stat().st_size:,} bytes)")
    print(f"Median of {args.repeat} after warm-up, per call")

    def measure(name: str, fn: Callable, count: int = 1) -> None:
        fn()
        samples = repeat(fn, number=count, repeat=args.repeat)
        print(f"{name:27} {1e3 * median(samples) / count:10.6f} ms")

    compact = DATA / "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
    with TemporaryDirectory() as tmp:
        plain = Path(tmp) / "cebr.rnx"
        body = hatanaka.decompress(compact)
        plain.write_bytes(body)
        fields = len(rp.rinexheader(plain)["fields"]["G"])
        lines = [
            line[3:].ljust(16 * fields)
            for line in body.splitlines()
            if line.startswith(b"G") and line[1:3].isdigit()
        ]
        flat = np.frombuffer(b"".join(lines), dtype=np.uint8)
        assert flat.size == len(lines) * 16 * fields
        print(f"CEBR GPS rows {len(lines):,}, {fields} observation types")
        measure("OBS values", lambda: _native.decode_obs_values(flat, len(lines), fields))
        measure("OBS with indicators", lambda: _native.decode_obs_batch(flat, len(lines), fields))
        checksum = fingerprint(rp.load(plain))
        assert checksum == fingerprint(rp.load(compact))
        print(f"CEBR plain and compact fingerprint {checksum}")
        measure("CEBR RINEX load", lambda: rp.load(plain))
        measure("CEBR CRINEX gzip load", lambda: rp.load(compact))

    rng = np.random.default_rng(391)
    t = np.arange(86_400)
    rho = 22e6 + t * 100.0
    code = rho + rng.normal(0, 0.7, t.size)
    phase = rho + rng.normal(0, 0.005, t.size)
    slips = t % 100 == 0
    measure("Hatch 86,400 samples", lambda: qc.hatch_filter(code, phase, slips=slips), 10)

    receiver = np.array([4578883.0, 4001303.0, 2129011.0])
    position = rng.normal(size=(32, 3)) * 15e6
    velocity = rng.normal(size=position.shape) * 3000
    acceleration = rng.normal(size=position.shape) * 0.7
    delay = np.linalg.norm(position - receiver, axis=1) / 299_792_458 + 0.001
    delay[2::11] = np.nan
    inputs = (receiver, position, velocity, acceleration, delay, 0.0)
    measure("PPP transmission 32 SV", lambda: _native.ppp_transmit_positions(*inputs), 1000)
    track = observations(300, 32, 10)
    measure("Kalman 300 mixed epochs", lambda: replay(track, "Multi"))
    for n in (12, 32):
        truth = rng.integers(-5, 6, n)
        covariance = 0.04 * np.eye(n) + 0.01 * np.ones((n, n))
        floats = truth + rng.normal(0, 0.05, n)
        measure(
            f"LAMBDA {n} ambiguities",
            lambda a=floats, q=covariance: integer_least_squares(a, q),
            100,
        )

    if args.cache is None:
        return
    if (sp3 := args.cache / "igs20010.sp3").exists():
        orbits = rp.load_sp3(sp3)
        ts = orbits.time.values.astype("datetime64[ns]").view(np.int64)
        queries = np.linspace(ts[5], ts[-5], 1000).astype("datetime64[ns]")
        measure("SP3 1,000 epochs", lambda: rp.interpolate_sp3(orbits, queries), 5)
    if (ionex := args.cache / "codg1330.18i").exists():
        ds = load_ionex(ionex)
        rng = np.random.default_rng(391)
        lat = rng.uniform(-87.5, 87.5, 200_000)
        lon = rng.uniform(-180, 180, 200_000)
        epochs = ds.time.values[0] + rng.integers(0, 86_400, lat.size).astype("timedelta64[s]")
        measure("IONEX 200k fixed", lambda: interp_tec(ds, lat, lon, epochs))
        measure("IONEX 200k rotated", lambda: interp_tec(ds, lat, lon, epochs, rotate=True))
    if (rtcm := args.cache / "GMSD7_20121014.rtcm3").exists():
        data = rtcm.read_bytes()
        measure("CRC24Q", lambda: rtcm3.crc24q(data), 10)
        measure("RTCM3 stream", lambda: list(rtcm3.iter_messages(BytesIO(data), check_crc=True)))


if __name__ == "__main__":
    main()
