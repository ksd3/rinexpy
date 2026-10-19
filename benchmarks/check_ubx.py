"""Check real receiver recordings against their RINEX exports and RTKLIB.

Use the EX build of RTKLIB with all constellations enabled. Pass the five
local files listed in IMPROVEMENTS.md or compatible RAWX v1 recordings.

    uv run --extra native python benchmarks/check_ubx.py --convbin /path/to/convbin --repeat 3 *.ubx

Times include file reads and writes. Each converter gets a warmup before
the alternating runs. convbin includes process startup. rinexpy runs in
the current process and builds an xarray dataset, keeping original phase
in memory. The reference may compute station metadata or emit additional
headers. Only the measurement fields, timestamps and satellite IDs are
required to agree. LLI differences are counted separately because the
converters infer lock events by different conventions.
"""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import xarray as xr

import rinexpy as rp


def _check(actual: xr.Dataset, expected: xr.Dataset, *, reference: bool) -> Counter[str]:
    np.testing.assert_array_equal(actual.time, expected.time)
    np.testing.assert_array_equal(actual.sv, expected.sv)
    totals: Counter[str] = Counter()
    for name in set(actual.data_vars) | set(expected.data_vars):
        code = str(name)
        if len(code) != 3:
            continue
        template = actual[name] if name in actual else expected[name]
        x = actual[name].values if name in actual else np.full(template.shape, np.nan)
        y = expected[name].values if name in expected else np.full(template.shape, np.nan)
        # A real F9P sample has exactly -0 Hz. RTKLIB writes a blank there.
        if code.startswith("D") and reference:
            zeros = (x == 0) & np.isnan(y)
            totals["zero_doppler_omitted_by_reference"] += int(zeros.sum())
            if zeros.any():
                y = np.where(zeros, 0, y)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y), err_msg=code)
        if code.startswith("L"):
            # The input may have a phase outside the fixed RINEX field.
            # Validate the integer shift separately from the rounding error.
            delta = x - y
            offset = np.rint(delta / 1e9)
            shifted = np.isfinite(offset) & (offset != 0)
            if shifted.any():
                totals["shifted_phases"] += int(shifted.sum())
                x = x - offset * 1e9
            flags = code + "lli"
            a = np.nan_to_num(actual[flags].values) if flags in actual else np.zeros(x.shape)
            b = np.nan_to_num(expected[flags].values) if flags in expected else np.zeros(x.shape)
            if reference:
                diff = a != b
                totals["lli_differences"] += int(diff.sum())
                totals["lli_on_missing_phases"] += int((diff & np.isnan(x)).sum())
                totals["lli_first_epoch"] += int((diff[0] & np.isfinite(x[0])).sum())
                mismatch = diff[1:] & np.isfinite(x[1:])
                sbas = np.char.startswith(actual.sv.values.astype(str), "S")
                totals["lli_sbas"] += int(mismatch[:, sbas].sum())
                totals["lli_other"] += int(mismatch[:, ~sbas].sum())
            else:
                for j in np.flatnonzero(shifted.any(axis=0)):
                    rows = np.flatnonzero(np.isfinite(offset[:, j]))
                    changed = np.diff(offset[rows, j], prepend=0) != 0
                    a[rows[changed], j] = a[rows[changed], j].astype(int) | 1
                np.testing.assert_array_equal(a, b, err_msg=flags)
        np.testing.assert_allclose(x, y, atol=0.00051, rtol=0, equal_nan=True, err_msg=code)
        totals[code[0]] += int(np.isfinite(x).sum())
    return totals


def _run(path: Path, folder: Path, repeat: int, converter: Path | None) -> Counter[str]:
    output = folder / "out.rnx"
    check = folder / "reference.obs"
    data = rp.load_ubx(path, strict=True)
    # Exercise the incremental reader outside timing and compare against
    # the full grid even as satellites or signal types appear and disappear.
    start = 0
    for part in rp.iter_ubx_chunks(path, chunk_size=257, strict=True):
        end = start + part.sizes["time"]
        wanted = data.isel(time=slice(start, end))
        np.testing.assert_array_equal(part.time, wanted.time)
        np.testing.assert_array_equal(part.receiver_clock_reset, wanted.receiver_clock_reset)
        aligned = part.reindex(sv=wanted.sv)
        for name in wanted.data_vars:
            if name not in aligned:
                assert not np.isfinite(wanted[name].values).any(), name
                continue
            np.testing.assert_array_equal(aligned[name], wanted[name], err_msg=str(name))
        start = end
    assert start == data.sizes["time"]
    totals: Counter[str] = Counter(epochs=start)
    load_ms, export_ms, other_ms = [], [], []
    for i in range(repeat + 1):
        for run in range(2) if i % 2 == 0 else (1, 0):
            if run == 0:
                t0 = perf_counter()
                obs = rp.load_ubx(path, strict=True)
                t1 = perf_counter()
                rp.to_rinex_obs(obs, output, wrap_phase=True)
                t2 = perf_counter()
                load_ms.append((t1 - t0) * 1e3)
                export_ms.append((t2 - t0) * 1e3)
                del obs
            elif converter:
                t0 = perf_counter()
                subprocess.run(
                    [
                        str(converter),
                        "-r",
                        "ubx",
                        "-v",
                        "3.04",
                        "-od",
                        "-os",
                        "-ro",
                        "-MULTICODE -MAX_STD_CP=14",
                        "-o",
                        str(check),
                        str(path),
                    ],
                    cwd=folder,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                other_ms.append((perf_counter() - t0) * 1e3)
    totals.update(_check(data, rp.load(output, useindicators=True), reference=False))
    message = f"{path.name} load {median(load_ms[1:]):.2f} ms, load + write {median(export_ms[1:]):.2f} ms"
    if converter:
        reference = _check(data, rp.load(check, useindicators=True), reference=True)
        for key in "CLDS":
            assert reference.pop(key, 0) == totals[key]
        totals["reference_shifted_phases"] = reference.pop("shifted_phases", 0)
        totals.update(reference)
        message += f", convbin {median(other_ms[1:]):.2f} ms"
    print(message, dict(totals), flush=True)
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--convbin", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    totals: Counter[str] = Counter()
    for path in args.files:
        with TemporaryDirectory() as folder:
            totals.update(
                _run(
                    path.resolve(),
                    Path(folder),
                    args.repeat,
                    args.convbin.resolve() if args.convbin else None,
                )
            )
    print("Total", dict(totals))


if __name__ == "__main__":
    main()
