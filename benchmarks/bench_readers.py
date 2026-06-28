"""Compare RINEX reads on the same files, checking data outside the timed region.

Examples (from a checkout with uv):

    uv run --with georinex==1.16.2 python benchmarks/bench_readers.py --reader georinex
    uv run --with 'git+https://github.com/geumjin99/PyRINEX.git@55aaa5b3e288cb4c2a5a06103e17e4535b5e9db3' python benchmarks/bench_readers.py --reader pyrinex

To check an archive of local files, pass --files followed by paths, e.g.
``--reader georinex --files /data/*_MO.crx.gz``. Each path gets its own
temporary directory, so identically named files cannot contaminate one
another. All files are checked and a failure sets a nonzero exit status.

GeoRinex produces comparable numeric grids. Its full-day cases may take
several minutes per read. PyRINEX produces nested dictionaries of strings.
Give both readers plain files for the PyRINEX comparison, enable indicators
for rinexpy and check every returned measurement field after timing. Missing
measurements in PyRINEX use the same string as zero, so that comparison alone
cannot demonstrate identical missing-value semantics.
"""

from __future__ import annotations

import argparse
import gc
import platform
import tempfile
import time
import warnings
from collections.abc import Callable
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import Any

import hatanaka
import numpy as np
import xarray as xr

import rinexpy as rp

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
CASES = {
    "cebr": ("CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz", "cebr.rnx"),
    "ceda": ("CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz", "ceda.rnx"),
    "york": ("york0440.15d", "york0440.15o"),
    "p433": ("P43300USA_R_20190012056_17M_15S_MO.crx", "p433.rnx"),
    "ab43": ("ab430140.18o.zip", "ab430140.18o"),
}
EXTRA = {
    "cebr-gps": ("cebr", {"use": "G"}),
    "cebr-signals": ("cebr", {"meas": ["C1C", "L1C"]}),
    "ceda-e1": ("ceda", {"use": "E", "meas": "C1C"}),
    "vill": ("vill", {}),
}


def _measure(call: Callable[[], Any], repeat: int) -> tuple[float, Any]:
    result = None
    samples = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for _ in range(1 + repeat):
            result = None
            gc.collect()
            start = time.perf_counter()
            result = call()
            samples.append(time.perf_counter() - start)
    return median(samples[1:]), result


def _compare_numeric(ours: xr.Dataset, other: xr.Dataset) -> str:
    """Check coordinate labels, data variables, missingness and numeric values."""
    np.testing.assert_array_equal(ours.sv.values, other.sv.values)
    if set(ours.data_vars) != set(other.data_vars):
        raise AssertionError(f"variable mismatch {set(ours) ^ set(other)}")
    note = ""
    if not np.array_equal(ours.time.values, other.time.values):
        # Only permit a documented difference in retention of all-empty
        # epochs. The report prints no relative speed for this case.
        extra = ~ours.time.isin(other.time)
        if not extra.any() or any(ours[v].isel(time=extra).notnull().any() for v in ours):
            raise AssertionError("nonempty or missing timestamps")
        note = f"{int(extra.sum())} additional empty epochs in rinexpy"
        ours = ours.isel(time=~extra)
    np.testing.assert_array_equal(ours.time.values, other.time.values)
    for code in ours.data_vars:
        np.testing.assert_allclose(
            ours[code].values,
            other[code].values,
            atol=1e-7,
            rtol=0,
            equal_nan=True,
            err_msg=str(code),
        )
    return note


def _epoch(label: str) -> np.datetime64:
    year, month, day, hour, minute, seconds = label.split()
    y = int(year)
    if y < 100:
        y += 1900 if y >= 80 else 2000
    start = datetime(y, int(month), int(day), int(hour), int(minute))
    return np.datetime64(start, "ns") + np.timedelta64(round(float(seconds) * 1e9), "ns")


def _compare_text(ours: xr.Dataset, other: dict) -> str:
    """Validate field strings at their true epoch, satellite and signal."""
    np.testing.assert_array_equal(ours.time.values, [_epoch(k) for k in other])
    labels = {str(sv): j for j, sv in enumerate(ours.sv.values)}
    arrays = {str(code): ours[code].values for code in ours}
    expected = sum(int(np.isfinite(a).sum()) for a in arrays.values())
    seen = set()
    checked = 0
    empty_epochs = missing = 0
    for i, epoch in enumerate(other.values()):
        if len(epoch) == 1 and "sat_num" in epoch:
            # On YORK some hourly header events have the same time as
            # an observation. Count how many finite fields are absent
            # and keep this case separate from matched data.
            empty_epochs += 1
            missing += sum(int(np.isfinite(a[i]).sum()) for a in arrays.values())
        for sv, fields in epoch.items():
            if sv == "sat_num":
                continue
            seen.add(sv)
            j = labels[sv]
            for code, cell in fields.items():
                value = arrays[code][i, j]
                raw = cell[:14].strip()
                if np.isnan(value):
                    if raw and float(raw) != 0:
                        raise AssertionError((i, sv, code, cell, value))
                else:
                    if not raw or float(raw) != value:
                        raise AssertionError((i, sv, code, cell, value))
                    checked += 1
                for suffix, pos in (("lli", 14), ("ssi", 15)):
                    if code + suffix not in arrays:
                        continue
                    actual = arrays[code + suffix][i, j]
                    flag = cell[pos : pos + 1].strip()
                    if flag:
                        if int(flag) != actual:
                            raise AssertionError((i, sv, code, suffix, cell, actual))
                        checked += 1
    if seen != set(labels) or checked + missing != expected:
        raise AssertionError(f"coverage mismatch {seen ^ set(labels)} {checked}/{expected} fields")
    if missing:
        return (
            f"different results, {missing:,} missing fields in {empty_epochs} empty PyRINEX epochs"
        )
    return f"{checked:,} numeric fields and indicators checked, different output formats"


def compare(name: str | Path, args: argparse.Namespace, directory: Path) -> None:
    case, kwargs = EXTRA.get(name, (name, {})) if isinstance(name, str) else (name, {})
    if isinstance(case, Path):
        source = case
        plain = "expanded.rnx"
    elif case == "vill":
        source = DATA / "VILL00ESP_R_20181700000_01D_MN.rnx.gz"
        plain = "vill.rnx"
    else:
        filename, plain = CASES[case]
        source = DATA / filename
    if args.expanded or args.reader == "pyrinex":
        path = directory / plain
        if not path.exists():
            path.write_bytes(hatanaka.decompress(source))
    else:
        path = source
    print(name, path.name, kwargs, flush=True)
    if args.reader == "pyrinex":
        from PyRINEX import read_obs

        t1, ours = _measure(lambda: rp.load(path, useindicators=True), args.repeat)
        t2, other = _measure(lambda: read_obs(path), args.repeat)
        note = _compare_text(ours, other)
    else:
        import georinex

        t1, ours = _measure(lambda: rp.load(path, **kwargs), args.repeat)
        t2, other = _measure(lambda: georinex.load(path, **kwargs), args.repeat)
        note = _compare_numeric(ours, other)
    ratio = f"  {t2 / t1:.2f}x" if not note else ""
    if isinstance(name, Path):
        print(f"  {dict(ours.sizes)}, {len(ours)} variables", flush=True)
    print(
        f"  rinexpy {t1 * 1000:.3f} ms  {args.reader} {t2 * 1000:.3f} ms{ratio}  {note or 'matched'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", choices=("georinex", "pyrinex"), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=[*CASES, *EXTRA], action="append")
    selection.add_argument(
        "--files", type=Path, nargs="+", help="Compare complete observations from local files"
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--expanded", action="store_true", help="Use the same plain text input for both readers"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.reader == "pyrinex" and set(args.case or []) & EXTRA.keys():
        parser.error("the PyRINEX comparison uses complete observation files")
    cases = (
        args.files or args.case or (list(CASES) if args.reader == "pyrinex" else [*CASES, *EXTRA])
    )
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, xarray {xr.__version__}, "
        f"{args.reader} {version(args.reader)}, median of {args.repeat} after one warm-up"
    )
    failures = 0
    for name in cases:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                compare(name, args, Path(tmp))
            except Exception as error:
                if not args.files:
                    raise
                failures += 1
                print(f"  FAILED {type(error).__name__} {error}", flush=True)
    if failures:
        raise SystemExit(f"{failures}/{len(cases)} comparisons failed")


if __name__ == "__main__":
    main()
