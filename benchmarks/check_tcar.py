"""Validate three-carrier fixing against known integer triples.

Run with ``uv run python benchmarks/check_tcar.py``. Optional ``--repeat 5``
times one vectorized call and a Python loop over the same prebuilt arcs.
All data are synthetic GPS measurements with independent, known Gaussian
noise. They omit multipath, temporal correlation, cycle slips and hardware
biases. The error counts describe this model, not field reliability.
"""

from __future__ import annotations

import argparse
from statistics import median
from timeit import repeat

import numpy as np

from rinexpy.multifreq import F1, F2, F5, tcar_resolve


def _observations(
    rng: np.random.Generator,
    integers: np.ndarray,
    epochs: int,
) -> list[np.ndarray]:
    """Simulate varying ranges and first-order ionospheric delays."""
    frequencies = np.array([F1, F2, F5])
    wavelength = 299_792_458.0 / frequencies
    n = len(integers)
    rho = 23e6 + rng.uniform(-2e6, 2e6, (n, 1, 1)) + 150 * np.arange(epochs)[None, :, None]
    iono = rng.uniform(1, 15, (n, epochs, 1)) * (F1 / frequencies) ** 2
    phase = (rho - iono + rng.normal(0, 0.003, (n, epochs, 3))) / wavelength
    phase += integers[:, None, :]
    code = rho + iono + rng.normal(0, 0.3, (n, epochs, 3))
    return [x[..., band] for x in (phase, code) for band in range(3)]


def _validate(inputs: list[np.ndarray], integers: np.ndarray, ratio: float) -> None:
    out = tcar_resolve(*inputs, axis=1, min_likelihood_ratio=ratio)
    fixed = out["fixed_mask"]
    triples = np.column_stack([out[key] for key in ("N_L1", "N_L2", "N_L5")])
    correct = (triples == integers).all(axis=1)
    print(
        f"{inputs[0].shape[1]:6d} {ratio:5.0f} {fixed.sum():8d} "
        f"{(fixed & correct).sum():7d} {(fixed & ~correct).sum():5d} "
        f"{out['sigma_N_L1'][0]:14.4f}"
    )


def _time(inputs: list[np.ndarray], repeats: int) -> None:
    def batch() -> dict:
        return tcar_resolve(*inputs, axis=1)

    def loop() -> list[dict]:
        return [tcar_resolve(*arc, axis=0) for arc in zip(*inputs, strict=True)]

    many = median(repeat(loop, repeat=repeats, number=1))
    one = median(repeat(batch, repeat=repeats, number=1))
    print(f"  Loop {many * 1000:.3f} ms, batch {one * 1000:.3f} ms ({many / one:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=644)
    parser.add_argument("--arcs", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=0, help="also time each method N times")
    args = parser.parse_args()
    if args.arcs < 1 or args.repeat < 0:
        parser.error("--arcs must be positive and --repeat nonnegative")
    rng = np.random.default_rng(args.seed)
    integers = rng.integers(-5000, 5000, (args.arcs, 3))
    print(f"{args.arcs} GPS arcs, seed {args.seed}, 0.3 m code and 0.003 m phase RMS")
    print("epochs ratio accepted correct wrong sigma_N1 (cyc)")
    for epochs in (1, 10, 100, 1000):
        inputs = _observations(rng, integers, epochs)
        for ratio in (1.0, 100.0):
            _validate(inputs, integers, ratio)
        if args.repeat:
            _time(inputs, args.repeat)


if __name__ == "__main__":
    main()
