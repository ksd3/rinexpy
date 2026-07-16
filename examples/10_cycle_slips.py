"""Compare cycle slip detectors against known jumps on GPS L1 and L2.

    uv run python examples/10_cycle_slips.py --csv residuals.csv
    uv run --extra plot python examples/10_cycle_slips.py --save residuals.png
    uv run python examples/10_cycle_slips.py --interval 30 --code-sigma 0.5
    uv run python examples/10_cycle_slips.py --gps --max-gf-step 0.5 tests/data/CEBR*.crx.gz

This controlled experiment uses the predictors described in ESA Navipedia
by Sanz Subirana, Juan Zornoza and Hernández-Pajares (2011). See the three
detector docstrings for the models, units and departures from the articles.
Change the seed, cadence and noise to examine which steps get missed.
The gf_or_mw row accepts a candidate from either independent predictor.
This improves coverage of some jump pairs and can add noise events.
Optional observation files have no known truth, so only coverage and event
counts are printed for them.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy import qc

L1 = 299_792_458 / 1575.42e6
L2 = 299_792_458 / 1227.60e6
# Epoch index and injected steps in L1 and L2 cycles.
JUMPS = {
    600: (1, 0),
    1200: (12, 12),  # cancels exactly in the wide-lane ambiguity
    1800: (9, 7),  # nearly cancels in the geometry-free phase
    2400: (16, 0),
    3000: (0, -6),
    3600: (-4, 1),  # falls in a five-sample C2 dropout
    5400: (3, 3),
}


def simulate(seed: int, interval: float, code_sigma: float, phase_sigma: float) -> xr.Dataset:
    """Simulate range, clock and first-order ionosphere with independent meter noise."""
    rng = np.random.default_rng(seed)
    n = 6000
    k = np.arange(n)
    seconds = k * interval
    distance = 22e6 + 2e6 * np.sin(seconds / 6600) + 100 * (k >= 4800)
    ion1 = 4 + 0.5 * np.sin(seconds / 2400)
    ion2 = ion1 * (L2 / L1) ** 2
    jumps = np.zeros((2, n), dtype=int)
    for i, steps in JUMPS.items():
        jumps[:, i] = steps
    ambiguity = np.cumsum(jumps, axis=1)
    phase1 = (distance - ion1 + rng.normal(0, phase_sigma, n)) / L1 + 400 + ambiguity[0]
    phase2 = (distance - ion2 + rng.normal(0, phase_sigma, n)) / L2 - 200 + ambiguity[1]
    code1 = distance + ion1 + rng.normal(0, code_sigma, n)
    code2 = distance + ion2 + rng.normal(0, code_sigma, n)
    code2[3598:3603] = np.nan
    code1[4400] += 4  # code outlier with uninterrupted phase
    return xr.Dataset(
        {
            "L1C": ("time", phase1),
            "L2W": ("time", phase2),
            "C1C": ("time", code1),
            "C2W": ("time", code2),
        },
        coords={"time": seconds, "sv": "G01"},
    )


def evaluate(obs: xr.Dataset, max_gf_step_m: float | None):
    """Compare the low-level predictors and the dataset-level selection rules."""
    phase1, phase2, code1, code2 = (obs[k].values for k in ("L1C", "L2W", "C1C", "C2W"))
    options = {"time": obs.time, "max_gap_s": None, "return_diagnostics": True}
    diagnostics = {
        "code_phase": qc.detect_slips_code_phase(phase1, code1, **options),
        "gf_fit": qc.detect_slips_gf_polynomial(phase1, phase2, **options),
        "mw_running": qc.detect_slips_mw_adaptive(
            phase1, phase2, code1, code2, min_history=5, **options
        ),
    }
    masks = {
        "phase_only": qc.detect_slips_phase_only(phase1),
        "gf_step": qc.detect_slips_geometry_free(phase1, phase2),
        "mw_step": qc.detect_slips_mw(phase1, phase2, code1, code2),
    }
    masks.update({name: result.slips for name, result in diagnostics.items()})
    masks["gf_or_mw"] = masks["gf_fit"] | masks["mw_running"]
    for name, options in modes(max_gf_step_m):
        report = qc.detect_slips(obs, as_mask=True, **options)
        masks[name] = report["slips_by_sv"]["<single>"]
    return diagnostics, masks


def modes(max_gf_step_m: float | None):
    yield "fixed", {"adaptive": False}
    yield "adaptive", {"adaptive": True}
    if max_gf_step_m is not None:
        yield "guarded", {"adaptive": True, "max_gf_step_m": max_gf_step_m}


def scores(masks: dict[str, np.ndarray]) -> None:
    print("Known epoch and step in L1,L2 cycles")
    print("  ".join(f"{k} {step}" for k, step in JUMPS.items()))
    print("C2 missing at 3598-3602, C1 outlier at 4400, common clock step at 4800")
    print(f"{'method':12s} {'hits':>5s} {'extras':>7s}  exact matches")
    for name, detected in masks.items():
        matches = [k for k in JUMPS if detected[k]]
        extras = int(detected.sum()) - len(matches)
        print(f"{name:12s} {len(matches):5d} {extras:7d}  {matches}")


def save_csv(path: Path, obs: xr.Dataset, diagnostics: dict, masks: dict) -> None:
    """Leave untested residuals and limits as NaN."""
    columns = {}
    for name, result in diagnostics.items():
        columns[f"{name}_residual_{result.units}"] = result.residual
        columns[f"{name}_threshold_{result.units}"] = result.threshold
    columns.update({f"flag_{name}": mask.astype(int) for name, mask in masks.items()})
    with path.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["epoch", "seconds", "step_l1_cycles", "step_l2_cycles", *columns])
        for k, values in enumerate(zip(obs.time.values, *columns.values(), strict=True)):
            writer.writerow([k, values[0], *JUMPS.get(k, (0, 0)), *values[1:]])


def save_plot(path: Path, diagnostics: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(diagnostics), 1, figsize=(12, 7), sharex=True, layout="constrained"
    )
    names = {"code_phase": "Phase minus code", "gf_fit": "Geometry-free", "mw_running": "Wide lane"}
    for axis, (name, result) in zip(axes, diagnostics.items(), strict=True):
        x = np.arange(len(result.slips))
        axis.fill_between(
            x, -result.threshold, result.threshold, color="0.88", label="accepted range"
        )
        axis.plot(x, result.residual, lw=0.65, color="#186987", label="residual")
        for i, k in enumerate(JUMPS):
            axis.axvline(k, ls="--", color="0.35", lw=1, label="true jump" if i == 0 else None)
        axis.scatter(
            x[result.slips], result.residual[result.slips], color="#BD431B", s=15, label="candidate"
        )
        axis.set_ylabel(f"{names[name]}\n({result.units})")
    axes[0].legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1))
    axes[-1].set_xlabel("Synthetic epoch")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summarize_file(path: Path, gps: bool, max_gf_step_m: float | None) -> None:
    obs = rp.load(path, use="G" if gps else None, useindicators=True)
    print(f"\n{path.name} (unlabelled observations)")
    for name, options in modes(max_gf_step_m):
        report = qc.detect_slips(obs, bands=(1, 2) if gps else None, **options)
        checks = report["checks_by_sv"]
        checked = sum(any(row.values()) for row in checks.values())
        candidates = sum(map(len, report["slips_by_sv"].values()))
        lli = sum(map(len, report["loss_of_lock_by_sv"].values()))
        print(
            f"{name:12s} {checked}/{len(checks)} SVs tested, {candidates} events including {lli} LLI"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Optional RINEX observations")
    parser.add_argument("--gps", action="store_true", help="Limit real inputs to GPS L1/L2")
    parser.add_argument("--seed", type=int, default=284)
    parser.add_argument("--interval", type=float, default=1, help="Synthetic cadence in seconds")
    parser.add_argument("--code-sigma", type=float, default=0.3, help="Code noise in meters")
    parser.add_argument("--phase-sigma", type=float, default=0.002, help="Phase noise in meters")
    parser.add_argument(
        "--max-gf-step", type=float, help="Also test a GF step limit in meters. Tune to the data."
    )
    parser.add_argument("--csv", type=Path, help="New CSV file for synthetic results")
    parser.add_argument("--save", type=Path, help="Plot synthetic residuals and thresholds")
    args = parser.parse_args()
    if args.interval <= 0 or not np.isfinite(args.interval):
        parser.error("interval must be positive and finite")
    if args.seed < 0 or any(
        x < 0 or not np.isfinite(x) for x in (args.code_sigma, args.phase_sigma)
    ):
        parser.error("seed and noise levels must be nonnegative and finite")
    if args.max_gf_step is not None and (
        args.max_gf_step <= 0 or not np.isfinite(args.max_gf_step)
    ):
        parser.error("max-gf-step must be positive and finite")
    obs = simulate(args.seed, args.interval, args.code_sigma, args.phase_sigma)
    diagnostics, masks = evaluate(obs, args.max_gf_step)
    print(
        f"Seed {args.seed}, {args.interval:g} s sampling, "
        f"{args.code_sigma:g} m code noise, {args.phase_sigma:g} m phase noise"
    )
    scores(masks)
    if args.csv:
        save_csv(args.csv, obs, diagnostics, masks)
    if args.save:
        save_plot(args.save, diagnostics)
    for path in args.files:
        summarize_file(path, args.gps, args.max_gf_step)


if __name__ == "__main__":
    main()
