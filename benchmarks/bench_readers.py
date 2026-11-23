"""Compare RINEX reads on the same files, checking data outside the timed region.

Examples (from a checkout with uv):

    uv run --with pygnss-tec==0.5.0 python benchmarks/bench_readers.py --reader pygnss-tec
    uv run --with pygnss-tec==0.5.0 python benchmarks/bench_readers.py --reader pygnss-tec --systems CEGIJR
    uv run --with georinex==1.16.2 python benchmarks/bench_readers.py --reader georinex
    uv run --with 'git+https://github.com/geumjin99/PyRINEX.git@55aaa5b3e288cb4c2a5a06103e17e4535b5e9db3' python benchmarks/bench_readers.py --reader pyrinex

To check an archive of local files, pass --files followed by paths, e.g.
``--reader georinex --files /data/*_MO.crx.gz``. Each path gets its own
temporary directory, so identically named files cannot contaminate one
another. All files are checked and a failure sets a nonzero exit status.

PyGNSS-TEC produces sparse Polars tables with one row per epoch and satellite.
Include collection so both results are ready to use, then verify the locations
of all reported measurements and count any unrepresented values. For
single-thread timings set RAYON_NUM_THREADS=1 and POLARS_MAX_THREADS=1.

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
import re
import tempfile
import time
import warnings
from collections.abc import Callable
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import Any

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


def _compare_table(ours: xr.Dataset, other: Any) -> str:
    """Compare sparse rows with a dense grid without constructing a second grid."""
    coordinate_names = {"time", "station", "prn", "epoch_flag"}
    columns = set(other.columns) - coordinate_names
    if columns - set(ours):
        raise AssertionError(f"unknown signals {columns - set(ours)}")
    missing = set(ours) - columns
    if any(ours[c].notnull().any() for c in missing):
        raise AssertionError(f"populated signals missing from table {missing}")
    times = other["time"].to_numpy().astype("datetime64[ns]")
    prns = other["prn"].to_numpy()
    epoch = ours.get_index("time").get_indexer(times)
    satellite = ours.get_index("sv").get_indexer(prns)
    if (epoch < 0).any() or (satellite < 0).any():
        raise AssertionError("unknown time or satellite label in table")
    pairs = epoch * ours.sizes["sv"] + satellite
    if np.unique(pairs).size != len(pairs):
        raise AssertionError("duplicate time and satellite pair")
    flags = ours.epoch_flag.values[epoch] if "epoch_flag" in ours.coords else np.zeros(len(epoch))
    np.testing.assert_array_equal(other["epoch_flag"].to_numpy(), flags)
    lost = 0
    for code in sorted(columns):
        dense = ours[code].values
        flat = other[code].to_numpy()
        np.testing.assert_allclose(
            dense[epoch, satellite], flat, atol=1e-7, rtol=0, equal_nan=True, err_msg=code
        )
        lost += int(np.isfinite(dense).sum() - np.isfinite(flat).sum())
    if lost:
        raise AssertionError(f"{lost:,} measurements missing from table for omitted rows")
    omitted = (
        ours.sizes["time"] - np.unique(epoch).size,
        ours.sizes["sv"] - np.unique(satellite).size,
        len(missing),
    )
    if any(omitted):
        return f"matched all values, table omitted empty (epochs, satellites, signals) {omitted}"
    return ""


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
        satellites = set()
        for raw_id, fields in epoch.items():
            if raw_id == "sat_num":
                continue
            # STR2 uses space-padded identifiers such as G 1. PyRINEX
            # preserves the raw field, while rinexpy labels this G01.
            sv = raw_id
            if len(sv) == 3 and sv[1] == " " and sv[2].isdigit():
                sv = sv[0] + "0" + sv[2]
            if sv in satellites:
                raise AssertionError(f"duplicate satellite {sv} at epoch {i}")
            if sv not in labels:
                raise AssertionError(f"unknown satellite {raw_id!r} at epoch {i}")
            satellites.add(sv)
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


def _expanded_name(source: Path) -> str:
    # PyRINEX reads the two-digit year from the suffix for RINEX 2. A
    # synthetic .rnx name makes every one of those epoch tests fail.
    name = re.sub(r"(?i)\.(?:z|gz|bz2|zip)$", "", source.name)
    year = re.search(r"(?i)\.([0-9]{2})[do]$", name)
    return f"expanded.{year[1]}o" if year else "expanded.rnx"


def compare(name: str | Path, args: argparse.Namespace, directory: Path) -> None:
    case, kwargs = EXTRA.get(name, (name, {})) if isinstance(name, str) else (name, {})
    if isinstance(case, Path):
        source = case
        plain = _expanded_name(case)
    elif case == "vill":
        source = DATA / "VILL00ESP_R_20181700000_01D_MN.rnx.gz"
        plain = "vill.rnx"
    else:
        filename, plain = CASES[case]
        source = DATA / filename
    if args.expanded or args.reader == "pyrinex":
        # Use an independent expander for both readers, outside timing.
        # Checks on already decoded data need no compression dependency.
        try:
            import hatanaka
        except ImportError as error:
            raise ImportError("add --with hatanaka to uv run to prepare plain files") from error

        path = directory / plain
        if not path.exists():
            path.write_bytes(hatanaka.decompress(source))
    else:
        path = source
    if args.systems and "use" not in kwargs:
        kwargs = {**kwargs, "use": list(args.systems)}
    print(name, path.name, kwargs, flush=True)
    if args.reader == "pyrinex":
        from PyRINEX import read_obs

        t1, ours = _measure(lambda: rp.load(path, useindicators=True), args.repeat)
        t2, other = _measure(lambda: read_obs(path), args.repeat)
        note = _compare_text(ours, other)
    elif args.reader == "pygnss-tec":
        from gnss_tec.io.rinex import read_rinex_obs

        def table():
            return read_rinex_obs(
                path,
                utc=False,
                constellations="".join(kwargs.get("use", "")) or None,
                codes=kwargs.get("meas"),
            )[1].collect()

        t1, ours = _measure(lambda: rp.load(path, **kwargs), args.repeat)
        t2, other = _measure(table, args.repeat)
        note = _compare_table(ours, other)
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
    parser.add_argument("--reader", choices=("georinex", "pyrinex", "pygnss-tec"), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=[*CASES, *EXTRA], action="append")
    selection.add_argument(
        "--files", type=Path, nargs="+", help="Compare complete observations from local files"
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--systems", help="Compare PyGNSS-TEC on the requested constellations, e.g. CEGIJR"
    )
    parser.add_argument(
        "--expanded", action="store_true", help="Use the same plain text input for both readers"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.systems is not None and (
        args.reader != "pygnss-tec" or not args.systems or set(args.systems) - set("CEGIJRS")
    ):
        parser.error("--systems requires PyGNSS-TEC and one or more of CEGIJRS")
    if args.systems and any("use" in EXTRA.get(c, ("", {}))[1] for c in args.case or []):
        parser.error("cannot combine --systems with an existing constellation filter")
    if args.reader == "pyrinex" and set(args.case or []) & EXTRA.keys():
        parser.error("the PyRINEX comparison uses complete observation files")
    if args.reader == "pygnss-tec" and "vill" in (args.case or []):
        parser.error("the PyGNSS-TEC comparison uses observations only")
    defaults = list(CASES)
    if args.reader == "georinex":
        defaults.extend(EXTRA)
    elif args.reader == "pygnss-tec":
        if not args.expanded:
            defaults.remove("ab43")  # PyGNSS-TEC 0.5.0 does not support ZIP.
        defaults.extend(
            case
            for case, (_, options) in EXTRA.items()
            if case != "vill" and not (args.systems and "use" in options)
        )
    cases = args.files or args.case or defaults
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
                failures += 1
                print(f"  FAILED {type(error).__name__} {error}", flush=True)
    if failures:
        raise SystemExit(f"{failures}/{len(cases)} comparisons failed")


if __name__ == "__main__":
    main()
