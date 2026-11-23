"""Compare complete SP3 position-product reads with gnssanalysis 0.0.60.

From a source checkout, with an optional isolated reader

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 uv run --no-project --isolated --python 3.13 \
        --with numpy==2.4.4 --with xarray==2026.4.0 --with gnssanalysis==0.0.60 \
        python benchmarks/compare_sp3_gnssanalysis.py --repeat 7 *.SP3.gz

Add --with path/to/rinexpy_native.whl or --with isal==1.9.1 before python
to measure optional accelerators. Example products for 2024 day 100

https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSFIN_20241000000_01D_15M_ORB.SP3.gz
https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSRAP_20241000000_01D_15M_ORB.SP3.gz
https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSULT_20241000000_02D_15M_ORB.SP3.gz
https://isdc-data.gfz.de/gnss/products/final/w2309/GFZ0OPSFIN_20241000000_01D_15M_ORB.SP3.gz
https://www.aiub.unibe.ch/download/CODE/2024/COD0OPSFIN_20241000000_01D_05M_ORB.SP3.gz
https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2024/COD0MGXFIN_20241000000_01D_05M_ORB.SP3.gz

Both readers decode P records with missing-value masking, four flags
and component accuracy fields. Convert gnssanalysis exponents to metres
and seconds for the checks. rinexpy also returns header accuracy and
arrays for absent velocities and correlations. Require a full position
grid with whole-second epochs, no V or detailed EP records. Check the
common measurements before timing warm reads in alternating order.

Traced peak allocations come from Python tracemalloc in separate reads.
They include the returned objects and tracked NumPy buffers. Untracked
native allocations and total process memory are outside this measure.
"""

from __future__ import annotations

import argparse
import gc
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from rinexpy import _native, load_sp3, opener

_FLAGS = {
    "Clock_Event": ("clock_event", "E"),
    "Clock_Pred": ("clock_predicted", "P"),
    "Maneuver": ("orbit_maneuver", "M"),
    "Orbit_Pred": ("orbit_predicted", "P"),
}


def _read(path: Path) -> xr.Dataset:
    return load_sp3(path, mask_missing=True, include_flags=True, include_accuracy=True)


def check_sp3(frame: pd.DataFrame, product: xr.Dataset) -> tuple[float, float]:
    """Check all P fields and labels, returning maximum XYZ mm and clock ps deltas."""
    if product.attrs.get("position_velocity_flag") != "P" or np.isfinite(product.velocity).any():
        raise ValueError("comparison requires position-only products")
    if list(frame.index.names) != ["J2000", "PRN"] or not frame.index.is_unique:
        raise ValueError("expected unique gnssanalysis J2000 and PRN keys")
    offsets = product.time.values - np.datetime64("2000-01-01T12:00:00", "ns")
    if np.any(offsets.astype("timedelta64[s]") != offsets):
        raise ValueError("comparison requires whole-second labels")
    index = pd.MultiIndex.from_product(
        (offsets.astype("timedelta64[s]").astype(np.int64), product.sv.values),
        names=["J2000", "PRN"],
    )
    if not index.is_unique or len(index) != len(frame) or not index.isin(frame.index).all():
        raise ValueError("unmatched epochs or satellite labels")
    ordered = frame.reindex(index)
    xyz = ordered.EST[["X", "Y", "Z"]].values
    clock = ordered.EST.CLK.values
    actual_xyz = product.position.values.reshape(-1, 3)
    actual_clock = product.clock.values.ravel()
    np.testing.assert_allclose(actual_xyz, xyz, rtol=2e-15, atol=0, equal_nan=True)
    np.testing.assert_allclose(actual_clock, clock, rtol=2e-15, atol=0, equal_nan=True)
    for column, (name, marker) in _FLAGS.items():
        values = ordered.FLAGS[column]
        if not values.isin([" ", marker]).all():
            raise ValueError(f"unsupported {name} marker")
        np.testing.assert_array_equal(product[name].values.ravel(), values.values == marker)
    for field, columns, saturation, scale in (
        (product.position_sigma, ["X", "Y", "Z"], 99, 1e-3),
        (product.clock_sigma, ["CLK"], 999, 1e-12),
    ):
        exponent = ordered.STD[columns].to_numpy(dtype=float, copy=True)
        exponent[exponent == saturation] = np.nan
        base = field.attrs.get("sp3_exponent_base", np.nan)
        if not np.isfinite(base) and np.isfinite(exponent).any():
            raise ValueError(f"missing accuracy base for {field.name}")
        target = np.power(base, exponent).ravel() * scale
        np.testing.assert_allclose(field.values.ravel(), target, rtol=2e-15, atol=0, equal_nan=True)
    pos_delta = np.abs(actual_xyz - xyz)
    clk_delta = np.abs(actual_clock - clock)
    return (
        float(pos_delta[np.isfinite(pos_delta)].max(initial=0)) * 1e6,
        float(clk_delta[np.isfinite(clk_delta)].max(initial=0)) * 1e6,
    )


def _peak_mib(read: Callable, path: Path) -> float:
    gc.collect()
    tracemalloc.start()
    try:
        data = read(path)
        peak = tracemalloc.get_traced_memory()[1]
        del data
    finally:
        tracemalloc.stop()
    return peak / 2**20


def _compare(path: Path, repeat: int) -> None:
    from gnssanalysis.gn_io.sp3 import read_sp3

    print(path.name)
    with opener(path) as stream:
        if any(line.startswith(("EP", "EV", "V")) for line in stream):
            raise ValueError("velocity and detailed correlation records cannot be compared")
    frame, product = read_sp3(path), _read(path)
    xyz, clock = check_sp3(frame, product)
    flags = sum(int(product[key].sum().item()) for key, _ in _FLAGS.values())
    accuracy = int(product.position_sigma.count().item() + product.clock_sigma.count().item())
    print(
        f"  checked {len(frame):,} P rows, {accuracy:,} uncertainties, {flags:,} set flags,"
        f" max absolute difference {xyz:.3g} mm and {clock:.3g} ps"
    )
    del frame, product

    readers = (read_sp3, _read)
    samples: tuple[list[float], list[float]] = ([], [])
    for trial in range(repeat):
        for i in (1, 0) if trial % 2 else (0, 1):
            gc.collect()
            start = time.perf_counter()
            result = readers[i](path)
            samples[i].append((time.perf_counter() - start) * 1000)
            del result
    other, local = map(statistics.median, samples)
    memory = [_peak_mib(reader, path) for reader in readers]
    print(f"  gnssanalysis {other:.3f} ms, rinexpy {local:.3f} ms, ratio {other / local:.2f}x")
    print(f"  traced peaks  gnssanalysis {memory[0]:.2f} MiB, rinexpy {memory[1]:.2f} MiB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    try:
        other = version("gnssanalysis")
    except PackageNotFoundError:
        parser.error("install gnssanalysis in the isolated uv environment shown in --help")
    try:
        isal = version("isal")
    except PackageNotFoundError:
        isal = "absent"
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__},"
        f" xarray {xr.__version__}, gnssanalysis {other}, isal {isal}"
    )
    print(
        f"rinexpy native SP3 {_native.decode_sp3_fields is not None}, medians of {args.repeat} reads"
    )
    skipped = 0
    for path in args.inputs:
        try:
            _compare(path, args.repeat)
        except (AssertionError, ValueError, OSError, KeyError, IndexError) as exc:
            print(f"  skipped {path.name} ({type(exc).__name__}) {str(exc)[:250]}")
            skipped += 1
    print(f"Compared {len(args.inputs) - skipped} inputs, skipped {skipped}")
    if skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
