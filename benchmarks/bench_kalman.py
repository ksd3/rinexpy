"""Time static, wet-delay and multi-system PPP updates on the same noisy track.

    uv run python benchmarks/bench_kalman.py --epochs 2880 --repeat 3
    uv run python benchmarks/bench_kalman.py --epochs 2880 --repeat 3 --reset-outages

Each epoch sees ten active satellites from a catalogue of 32. One phase
drops out, one satellite lacks geometry, and tracked ambiguities reset
periodically. The synthetic geometry tests throughput and numerical
agreement. The "delays" row includes native clock corrections and
geometry checks on top of the "epoch" Kalman backend.
"""

from __future__ import annotations

import argparse
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np

from rinexpy import _native
from rinexpy.kalman import StaticPPPFilter
from rinexpy.kalman_multignss import StaticPPPFilterMultiGNSS
from rinexpy.kalman_ztd import StaticPPPFilterZTD

_POSITION = (4.2e6, 3e5, 4.7e6)


def observations(epochs: int, n_sv: int, visible: int) -> tuple[np.ndarray, ...]:
    """Build a deterministic mixed GPS and Galileo track with rotating visibility."""
    rng = np.random.default_rng(743)
    az = rng.uniform(-np.pi, np.pi, n_sv) + np.arange(epochs)[:, None] * 0.002
    zen = rng.uniform(0.15, 1.15, n_sv) + np.sin(az) * 0.2
    up = np.cos(zen)
    east, north = np.sin(zen) * np.sin(az), np.sin(zen) * np.cos(az)
    unit = np.stack(((up - north) / np.sqrt(2), east, (up + north) / np.sqrt(2)), axis=-1)
    ranges = 2.25e7 + 2e6 * np.sin(az)
    positions = _POSITION + ranges[:, :, None] * unit
    clocks = rng.uniform(-1e-5, 1e-5, ranges.shape)
    model = ranges - 299_792_458.0 * clocks + 10.0 + 0.1 / up
    code = model + rng.normal(0, 0.5, ranges.shape)
    phase = model + rng.normal(0, 0.005, ranges.shape) + np.arange(n_sv)
    outside = (np.arange(n_sv) - np.arange(epochs)[:, None] // 45) % n_sv >= visible
    code[outside] = np.nan
    phase[outside] = np.nan
    phase[::3, 2] = np.nan
    positions[::5, 1] = np.nan
    return positions, clocks, code, phase, 1.0 / up


def replay(
    data: tuple[np.ndarray, ...], mode: str, outages: list[list[int]] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Replay one trace and return the complete final state and covariance."""
    n = data[0].shape[1]
    if mode == "GPS":
        state = StaticPPPFilter(n, _POSITION)
    elif mode == "ZTD":
        state = StaticPPPFilterZTD(n, _POSITION)
    else:
        state = StaticPPPFilterMultiGNSS(n, ["G" if i % 2 else "E" for i in range(n)], _POSITION)
    for k, epoch in enumerate(zip(*data, strict=True)):
        if outages is not None:
            for j in outages[k]:
                state.reset_ambiguity(j)
        elif k % 17 == 0:
            state.reset_ambiguity(k % n)
        state.predict(30.0)
        state.update(*(epoch[:4] if mode == "GPS" else epoch))
    if not np.isfinite(state.x).all() or not np.isfinite(state.P).all():
        raise AssertionError(f"nonfinite {mode} state")
    return state.x, state.P


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--satellites", type=int, default=32)
    parser.add_argument("--visible", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--reset-outages",
        action="store_true",
        help="reset lost tracks at their first missing epoch as in ppp_solve",
    )
    args = parser.parse_args()
    if min(args.epochs, args.repeat) < 1 or not 4 <= args.visible <= args.satellites:
        parser.error("need positive epochs, repeats and at least four active satellites")
    data = observations(args.epochs, args.satellites, args.visible)
    outages = None
    if args.reset_outages:
        tracking = np.isfinite(data[3]) & np.isfinite(data[0]).all(axis=-1)
        lost = tracking[:-1] & ~tracking[1:]
        outages = [[]] + [np.flatnonzero(row).tolist() for row in lost]
    backends = ["numpy"]
    if _native.have_kalman_scalar_update():
        backends.append("scalar")
    if getattr(_native, "have_kalman_epoch_update", lambda: False)():
        backends.append("epoch")
    correct = getattr(_native, "kalman_correct_observations", None)
    if correct is not None and "epoch" in backends:
        backends.append("delays")
    for mode in ("GPS", "ZTD", "Multi"):
        reference = None
        for backend in backends:
            with (
                patch.object(
                    _native, "have_kalman_scalar_update", new=lambda b=backend: b != "numpy"
                ),
                patch.object(
                    _native,
                    "have_kalman_epoch_update",
                    new=lambda b=backend: b in ("epoch", "delays"),
                    create=True,
                ),
                patch.object(
                    _native,
                    "kalman_correct_observations",
                    new=correct if backend == "delays" else None,
                    create=True,
                ),
            ):
                output = replay(data, mode, outages)
                if reference is None:
                    reference = output
                errors = []
                for a, b in zip(output, reference, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-9)
                    errors.append(float(np.max(np.abs(a - b))))
                durations = []
                for _ in range(args.repeat):
                    start = perf_counter()
                    replay(data, mode, outages)
                    durations.append(perf_counter() - start)
                micros = statistics.median(durations) / args.epochs * 1e6
            print(
                f"{mode:6} {backend:6} {micros:7.2f} µs/epoch  "
                f"max |Δstate| {errors[0]:.2g} m, |Δcovariance| {errors[1]:.2g} m²",
                flush=True,
            )


if __name__ == "__main__":
    main()
