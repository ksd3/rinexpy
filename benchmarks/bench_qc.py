"""Measure quality checks on real observations and a day of known synthetic slips.

Run with ``uv run python benchmarks/bench_qc.py``. Load observations before
timing. The synthetic stress case has 86,400 one-second samples and a
slip every 100 epochs. Its exact repairs are checked before timing. Real
file candidate counts describe coverage and have no ground truth.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from statistics import median
from timeit import repeat
from unittest.mock import patch

import numpy as np

import rinexpy as rp
from rinexpy import qc

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
FILES = (
    DATA / "CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz",
    DATA / "CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz",
)


def _measure(name: str, fn: Callable, runs: int) -> None:
    fn()
    samples = repeat(fn, repeat=runs, number=1)
    print(f"{name:24s} {median(samples) * 1e3:9.3f} ms")


def _synthetic(n: int, spacing: int, runs: int) -> None:
    t = np.arange(n)
    rho = 22e6 + 4 * t
    phase = rho / 0.2
    code = rho + 0.3 * np.sin(t * 0.1)
    flags = t % spacing == spacing // 2
    jumps = flags.cumsum()
    truth1 = rho / (299_792_458 / 1575.42e6)
    truth2 = rho / (299_792_458 / 1227.6e6)
    l1 = truth1 + 4 * jumps
    l2 = truth2 - 2 * jumps
    delay = 4.0 + np.sin(0.002 * t)
    dispersive_code = rho + delay
    phase1 = l1 * (299_792_458 / 1575.42e6) - delay
    phase2 = l2 * (299_792_458 / 1227.6e6) - delay * (1575.42 / 1227.6) ** 2
    print(f"{n:,} epochs, {flags.sum():,} injected slips")

    def single():
        return qc.repair_slips(phase + 7 * jumps, flags)

    def dual():
        return qc.repair_slips_dual(l1, l2, rho, rho, flags)

    def hatch():
        return qc.hatch_filter(code, rho, slips=flags)

    def divergence_free():
        return qc.hatch_filter_divergence_free(dispersive_code, phase1, phase2, slips=flags)

    def multipath():
        return qc.multipath_rms(code - rho + 123 * jumps, slips=flags)

    np.testing.assert_allclose(single(), phase, rtol=0, atol=1e-7)
    np.testing.assert_allclose(dual(), (truth1, truth2), rtol=0, atol=1e-7)
    has_two_phase = hasattr(qc, "hatch_filter_divergence_free")
    if has_two_phase:
        np.testing.assert_allclose(divergence_free(), dispersive_code, rtol=0, atol=1e-6)
    _measure("single repair", single, runs)
    _measure("dual repair", dual, runs)
    _measure("multipath RMS", multipath, runs)
    if qc._native.have_hatch_filter():
        _measure("Hatch (native)", hatch, runs)
        if has_two_phase:
            _measure("Two-phase Hatch (native)", divergence_free, runs)
    with patch.object(qc._native, "have_hatch_filter", new=lambda: False):
        _measure("Hatch (Python)", hatch, runs)
        if has_two_phase:
            _measure("Two-phase Hatch (Python)", divergence_free, runs)


def _real(path: Path, runs: int) -> None:
    obs = rp.load(path, useindicators=True)
    report = qc.detect_slips(obs)
    checks = report.get("checks_by_sv")
    if checks is None:
        coverage = "unreported"
    else:
        n_checked = sum(any(counts.values()) for counts in checks.values())
        coverage = f"{n_checked}/{len(checks)} SVs"
    candidates = sum(len(indices) for indices in report["slips_by_sv"].values())
    print(f"{path.name}, numerical checks on {coverage}, {candidates:,} candidates")
    _measure("cycle slip detection", lambda: qc.detect_slips(obs), runs)
    if hasattr(qc, "code_multipath"):
        _measure("adaptive detection", lambda: qc.detect_slips(obs, adaptive=True), runs)
        mp = qc.code_multipath(obs)
        for name in ("mp1", "mp2"):
            n_sv = np.isfinite(mp[name + "_rms"]).sum().item()
            samples = mp[name + "_samples"].sum().item()
            n_arcs = mp[name + "_arcs"].sum().item()
            print(f"{name} on {n_sv} SVs, {samples:,} samples in {n_arcs:,} arcs")
        _measure("station multipath", lambda: qc.code_multipath(obs), runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=86_400)
    parser.add_argument("--spacing", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--file", action="append", type=Path)
    args = parser.parse_args()
    if args.epochs < 3 or args.spacing < 4 or args.repeat < 1:
        parser.error("use at least 3 epochs, a spacing of at least 4 and a positive repeat count")
    print(f"{qc.__file__} (median of {args.repeat} after warm-up)")
    _synthetic(args.epochs, args.spacing, args.repeat)
    for path in args.file or FILES:
        _real(path, args.repeat)


if __name__ == "__main__":
    main()
