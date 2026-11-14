"""Compare orbit products at shared epochs, with optional independent validation.

Example GPS final and rapid orbits for 2024 day 100 from the IGS archive

https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSFIN_20241000000_01D_15M_ORB.SP3.gz
https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSRAP_20241000000_01D_15M_ORB.SP3.gz

    uv run python benchmarks/compare_orbits.py IGS0OPSFIN*.SP3.gz IGS0OPSRAP*.SP3.gz

The optional independent check is for the complete 15-minute GPS grids
above. Use an isolated environment for Geoscience Australia's gnssanalysis

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 uv run --no-project --isolated --python 3.13 \
        --with numpy==2.4.4 --with xarray==2026.4.0 --with gnssanalysis==0.0.60 \
        python benchmarks/compare_orbits.py --check-gnssanalysis --gps-sisre \
        IGS0OPSFIN*.SP3.gz IGS0OPSRAP*.SP3.gz

Both comparisons operate on already-loaded positions, without Helmert
alignment. rinexpy also reports clock differences and uses finite
differences of adjacent positions for the orbit plane. gnssanalysis uses
a cubic spline and a different along-track convention. Convert its
outputs to the same orthogonal frame in an untimed verification step.
The reported differences measure agreement between solutions. They
cannot establish either product's absolute accuracy.

Use --gps-sisre only for like-referenced GPS satellite centers and clocks.
This follows Montenbruck and Steigenberger (2025), Eq. (4), at a two-degree
mask. To compute unrounded weights for a single orbit class, use e.g.
--geometry 26559800 2 (nominal GPS) or --geometry 42164000 5 (GEO).
It gives a weighted discrepancy against the chosen reference.
https://doi.org/10.1007/s10291-024-01793-6
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from pathlib import Path

import numpy as np
import xarray as xr

from rinexpy import load_sp3
from rinexpy.orbit_comparison import compare_orbits, sisre, sisre_weights


def _orthogonal_rtn(rac: np.ndarray, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Convert the negative velocity/normal projections used in gnssanalysis 0.0.60.

    In gn_transform.eci2rac_rot the normalized velocity has both a
    radial component a and a transverse component b. Its cross product
    with the radial unit vector has length b. Undo the two minus signs
    and remove the radial contribution before evaluating agreement.
    """
    radial = position / np.linalg.norm(position, axis=1, keepdims=True)
    direction = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    a = (radial * direction).sum(axis=1)
    b = np.linalg.norm(np.cross(radial, direction), axis=1)
    if not np.all(np.isfinite(b) & (b > 0)):
        raise ValueError("missing or degenerate comparison orbit plane")
    r, negative_v, negative_n = rac.T
    return np.column_stack((r, (-negative_v - a * r) / b, -negative_n / b))


def _independent(paths: list[Path], result: xr.Dataset, errors: xr.Dataset | None):
    from gnssanalysis import gn_transform
    from gnssanalysis.gn_io import sp3

    if np.any(result.system.values != "G"):
        raise ValueError("the independent check is designed for complete GPS grids")
    start = np.datetime64("2000-01-01T12:00:00", "ns")
    offsets = result.time.values - start
    if np.any(offsets.astype("timedelta64[s]") != offsets):
        raise ValueError("the independent comparison requires whole-second labels")
    seconds = offsets.astype("timedelta64[s]").astype(np.int64)
    reference, candidate = [sp3.read_sp3(path) for path in paths]
    for table in (reference, candidate):
        np.testing.assert_array_equal(
            table.index.get_level_values("J2000"), np.repeat(seconds, result.sizes["sv"])
        )
        np.testing.assert_array_equal(
            table.index.get_level_values("PRN"), np.tile(result.sv.values, seconds.size)
        )
        if not np.isfinite(table.EST.values).all():
            raise ValueError("the independent check requires complete positions and clocks")

    def compare():
        return sp3.diff_sp3_rac(reference, candidate, use_offline_sat_removal=True)

    rac = compare()
    if not rac.index.equals(reference.index):
        raise ValueError("unexpected gnssanalysis comparison order")
    state = sp3.getVelSpline(gn_transform.ecef2eci(reference))
    expected = _orthogonal_rtn(rac.values * 1000, state.EST.values, state.VELi.values)
    measured = np.column_stack(
        [result[name].values.ravel() for name in ("radial", "along_track", "cross_track")]
    )
    delta = candidate.EST - reference.EST
    ecef = delta[["X", "Y", "Z"]].values * 1000
    clocks = (delta.CLK.values * 299.792458).reshape(result.clock_raw.shape)
    aligned = clocks - clocks.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(
        result.ecef_difference.values.reshape(-1, 3), ecef, rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(result.clock_raw, clocks, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.clock_difference, aligned, rtol=0, atol=1e-9)
    np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-6)
    if errors is not None:
        r, a, c = expected.T
        w1, w2 = errors.w1.values[0], errors.w2.values[0]
        horizontal = w2**2 * (a * a + c * c)
        orbit = np.sqrt((w1 * r) ** 2 + horizontal)
        combined = np.sqrt(w1**2 * (r - aligned.ravel()) ** 2 + horizontal)
        np.testing.assert_allclose(errors.orbit_only.values.ravel(), orbit, rtol=0, atol=1e-6)
        np.testing.assert_allclose(errors.sisre.values.ravel(), combined, rtol=0, atol=1e-6)
    worst = np.max(np.abs(measured - expected), axis=0)
    print(f"Checked {len(rac):,} samples against gnssanalysis, maximum RTN discrepancy {worst} m")
    return compare


def _report(name: str, field: xr.DataArray) -> None:
    values = field.values
    finite = values[np.isfinite(values)]
    if finite.size:
        rms = np.sqrt(np.mean(finite * finite))
        p95 = np.percentile(np.abs(finite), 95)
        print(
            f"{name:18} {finite.size:8,} valid, {values.size - finite.size:6,} missing,"
            f" RMS {rms:10.6f} m, p95 absolute {p95:10.6f} m"
        )
    else:
        print(f"{name:18} no valid samples, {values.size:,} missing")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--check-gnssanalysis", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument(
        "--gps-sisre", action="store_true", help="apply the GPS two-degree SISRE model"
    )
    model.add_argument(
        "--geometry",
        nargs=2,
        type=float,
        metavar=("ORBIT_RADIUS_M", "ELEVATION_DEG"),
        help="derive spherical weights for a single orbit class",
    )
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    paths = [args.reference, args.candidate]
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    reference, candidate = [load_sp3(path, mask_missing=True, include_flags=True) for path in paths]

    def run():
        return compare_orbits(reference, candidate, align_clock="constellation")

    result = run()
    for path, ds in zip(paths, (reference, candidate), strict=True):
        print(f"{path.name}  {ds.sizes['time']} epochs, {ds.sizes['sv']} satellites")
    print(
        f"{result.attrs['coord_sys']}  {result.attrs['time_system']}  "
        f"{result.sizes['time']} shared epochs, {result.sizes['sv']} shared satellites"
    )
    for name in (
        "radial",
        "along_track",
        "cross_track",
        "orbit_error",
        "clock_raw",
        "clock_difference",
    ):
        _report(name, result[name])
    errors = None
    if args.geometry is not None:
        if result.constellation.size != 1:
            parser.error("--geometry requires products with a single constellation")
        radius, mask = args.geometry
        pair = sisre_weights(radius, elevation_deg=mask)
        errors = sisre(result, weights={result.constellation.item(): pair})
    elif args.gps_sisre:
        errors = sisre(result, weights="gps_2deg")
    if errors is not None:
        print(f"SISRE weights {errors.w1.values[0]:.9f} and {errors.w2.values[0]:.9f}")
        for name in ("orbit_only", "sisre"):
            _report(name, errors[name])
    methods = {"rinexpy compare_orbits": run}
    if args.check_gnssanalysis:
        try:
            methods["gnssanalysis diff_sp3_rac"] = _independent(paths, result, errors)
        except ImportError:
            parser.error(
                "install the optional gnssanalysis dependency using the documented uv command"
            )
    samples: dict[str, list[float]] = {name: [] for name in methods}
    for i in range(args.repeat):
        for name in reversed(methods) if i % 2 else methods:
            gc.collect()
            started = time.perf_counter()
            value = methods[name]()
            samples[name].append((time.perf_counter() - started) * 1e3)
            del value
    for name, elapsed in samples.items():
        print(
            f"{name} median of {args.repeat} in-memory comparisons {statistics.median(elapsed):.3f} ms"
        )


if __name__ == "__main__":
    main()
