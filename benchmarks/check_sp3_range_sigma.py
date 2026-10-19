"""Check formal satellite range errors against sampled nonlinear ranges.

The bundled IGS orbit declares no correlations. Evaluate the explicit
independence assumption using a stationary ECEF receiver in meters.

    uv run python benchmarks/check_sp3_range_sigma.py tests/data/igs19362.sp3c --assume-independent

For correlated EP fields, download the IGS SP3-c format description from
https://files.igs.org/pub/data/format/sp3c.txt and run its velocity example.

    uv run python benchmarks/check_sp3_range_sigma.py sp3c.txt --published-example

The Monte Carlo check tests covariance propagation, not the true accuracy
of the IGS orbit estimates. No receiver or propagation noise is modeled.
"""

from __future__ import annotations

import argparse
import time
from io import StringIO
from pathlib import Path

import numpy as np

from rinexpy.sp3 import load_sp3, sp3_range_sigma


def _published_example(path: Path) -> StringIO:
    """Read only the example starting with the SP3-c velocity header."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("#cV"))
    stop = lines.index("EOF", start) + 1
    return StringIO("\n".join(lines[start:stop]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", type=Path)
    parser.add_argument("--published-example", action="store_true")
    parser.add_argument("--assume-independent", action="store_true")
    parser.add_argument(
        "--receiver", nargs=3, type=float, default=[4789028.4701, 176610.0133, 4195017.0310]
    )
    parser.add_argument("--draws", type=int, default=200_000)
    parser.add_argument("--cases", type=int, default=5)
    args = parser.parse_args()
    if args.draws < 1000 or args.cases < 1:
        parser.error("request at least 1000 draws and one case")
    orbit = load_sp3(
        _published_example(args.product) if args.published_example else args.product,
        include_accuracy=True,
        mask_missing=True,
    )
    receiver = np.asarray(args.receiver)
    start = time.perf_counter()
    sigma = sp3_range_sigma(orbit, receiver, assume_independent=args.assume_independent)
    elapsed = time.perf_counter() - start
    valid = np.argwhere(np.isfinite(sigma.values) & (sigma.values > 0))
    print(
        f"{len(valid):,} positive range uncertainties of {sigma.size:,} rows in {elapsed * 1e3:.3f} ms"
    )
    if not len(valid):
        parser.error("no usable samples. Check uncertainties and missing correlations")
    rng = np.random.default_rng(792458)
    count = min(len(valid), args.cases)
    for k in np.linspace(0, len(valid) - 1, count, dtype=int):
        i, j = valid[k]
        sample = orbit.isel(time=i, sv=j)
        # Draw the satellite clock offset in equivalent meters, keeping
        # all components similarly scaled for covariance factorization.
        deviations = np.r_[sample.position_sigma.values, 299_792_458.0 * sample.clock_sigma.item()]
        corr = np.eye(4)
        reported = sample.position_clock_correlation.values
        if args.assume_independent:
            reported = np.nan_to_num(reported)
        corr[np.triu_indices(4, 1)] = reported
        # Each triangle must use xy,xz,xc,yz,yc,zc, in the same order.
        corr = np.triu(corr) + np.triu(corr, 1).T
        covariance = np.diag(deviations) @ corr @ np.diag(deviations)
        noise = rng.multivariate_normal(np.zeros(4), covariance, args.draws, check_valid="raise")
        delta = 1000 * sample.position.values - receiver
        distances = np.linalg.norm(delta + noise[:, :3], axis=1) - noise[:, 3]
        measured = distances.std(ddof=1)
        predicted = sigma.values[i, j]
        print(
            f"  {sample.time.values} {sample.sv.item()}  "
            f"formal {predicted:.8f} m  sampled {measured:.8f} m"
        )
        # Six approximate standard errors of a sample standard deviation.
        np.testing.assert_allclose(
            measured, predicted, rtol=6 / np.sqrt(2 * (args.draws - 1)), atol=1e-8
        )


if __name__ == "__main__":
    main()
