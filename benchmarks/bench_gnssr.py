"""Benchmark irregular SNR arcs and check their Lomb-Scargle spectra.

Run ``uv run python benchmarks/bench_gnssr.py --large`` for an independent
least-squares check at selected heights. Run
``uv run --with scipy python benchmarks/bench_gnssr.py --scipy`` to compare
every frequency and time the same unnormalised periodogram in SciPy.
Add ``--with astropy==8.0.3`` after ``uv run`` and ``--astropy`` after the script
name to compare the fast Astropy implementation on the same grid.
The SciPy comparison skips the largest arc to bound peak memory.

Timing covers the complete public retrieval and, separately, its spectral
calculation on the same pre-detrended data. Numbers are warm medians.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
import tracemalloc
from collections.abc import Callable

import numpy as np

from rinexpy.gnssr import _lomb_scargle, snr_to_sea_height


def _timing(fn: Callable, repeat: int) -> tuple[float, float]:
    fn()
    ms = 1e3 * statistics.median(timeit.repeat(fn, number=1, repeat=repeat))
    tracemalloc.start()
    try:
        fn()
        peak_mib = tracemalloc.get_traced_memory()[1] / (1 << 20)
    finally:
        tracemalloc.stop()
    return ms, peak_mib


def _check_fit(x: np.ndarray, y: np.ndarray, freqs: np.ndarray, power: np.ndarray) -> None:
    # Independent two-coefficient fits at the best bin and across the band.
    for i in [np.argmax(power), *np.linspace(0, freqs.size - 1, 31, dtype=int)]:
        theta = (2 * np.pi * freqs[i]) * x
        basis = np.column_stack((np.cos(theta), np.sin(theta)))
        fitted = basis @ np.linalg.lstsq(basis, y, rcond=None)[0]
        np.testing.assert_allclose(
            power[i], 0.5 * (fitted @ fitted), rtol=3e-11, atol=3e-12 * power.max()
        )


def _arc(
    n: int, bins: int, height: float, upper: float, repeat: int, scipy: bool, astropy: bool
) -> None:
    rng = np.random.default_rng(n)
    wavelength = 299_792_458.0 / 1_575_420_000.0
    # Irregular time steps compounded by changing elevation rate.
    t = np.cumsum(rng.uniform(0.6, 1.4, n))
    t /= t[-1]
    elevation = np.deg2rad(5 + 30 * t - 5 * t**2)
    x = np.sin(elevation)
    oscillation = 3 * np.cos(4 * np.pi * height * x / wavelength + 0.4)
    snr = 45 - 30 * x + 10 * x**2 + oscillation + rng.normal(0, 0.1, n)

    def retrieve() -> dict:
        return snr_to_sea_height(
            snr, elevation, wavelength_m=wavelength, n_freqs=bins, height_search_m=(0.5, upper)
        )

    result = retrieve()
    step = (upper - 0.5) / (bins - 1)
    assert abs(result["height_m"] - height) < max(step, 0.03)
    y = result["detrended"] - result["detrended"].mean()
    freqs = result["frequencies_per_sin_elev"]
    power = result["power"]
    _check_fit(x, y, freqs, power)
    total_ms, peak_mib = _timing(retrieve, repeat)
    spectral_ms, _ = _timing(lambda: _lomb_scargle(x, y, freqs), repeat)
    print(
        f"{n:5,d} samples, {bins:5,d} bins  h={result['height_m']:6.3f} m"
        f"  retrieval {total_ms:8.3f} ms, {peak_mib:5.2f} MiB traced"
        f"  spectrum {spectral_ms:8.3f} ms"
    )

    def compare(name: str, reference: Callable[[], np.ndarray]) -> None:
        expected = reference()
        np.testing.assert_allclose(power, expected, rtol=3e-11, atol=3e-12 * expected.max())
        assert np.argmax(power) == np.argmax(expected)
        error = np.max(abs(expected - power)) / expected.max()
        ref_ms, ref_mib = _timing(reference, repeat)
        print(
            f"  {name} spectrum {ref_ms:8.3f} ms, {ref_mib:6.2f} MiB traced,"
            f" {ref_ms / spectral_ms:.2f}x time, max error / peak {error:.2e}"
        )

    if scipy:
        from scipy.signal import lombscargle

        angles = 2 * np.pi * freqs
        compare("SciPy", lambda: lombscargle(x, y, angles, normalize=False))

    if astropy:
        from astropy.timeseries import LombScargle

        model = LombScargle(x, y, fit_mean=False, center_data=True, normalization="psd")
        compare(
            "Astropy fast", lambda: model.power(freqs, method="fast", assume_regular_frequency=True)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--scipy", action="store_true")
    parser.add_argument("--astropy", action="store_true")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.scipy:
        import scipy

        print("SciPy", scipy.__version__)
    if args.astropy:
        import astropy

        print("Astropy", astropy.__version__)
    print(f"NumPy {np.__version__}, median of {args.repeat} runs")
    for case in ((64, 1501, 1.7, 8.0), (450, 1024, 4.5, 50.0), (1200, 2048, 8.7, 50.0)):
        _arc(*case, args.repeat, args.scipy, args.astropy)
    if args.large:
        _arc(3600, 4096, 8.7, 50.0, args.repeat, False, args.astropy)


if __name__ == "__main__":
    main()
