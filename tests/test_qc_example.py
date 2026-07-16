"""Check the controlled detector experiment and its machine-readable output."""

from __future__ import annotations

import csv
import runpy
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "10_cycle_slips.py"


def test_complementary_detectors_and_exported_epoch_diagnostics(tmp_path):
    experiment = runpy.run_path(str(SCRIPT))
    obs = experiment["simulate"](284, 1, 0.3, 0.002)
    diagnostics, masks = experiment["evaluate"](obs, 0.5)
    # Equal cycle steps cancel in MW. The 9/7 pair nearly cancels in GF.
    assert masks["gf_fit"][1200] and not masks["mw_running"][1200]
    assert masks["mw_running"][1800] and not masks["gf_fit"][1800]
    assert np.all(masks["gf_or_mw"][list(experiment["JUMPS"])])
    assert masks["adaptive"][3600]  # C2 gap
    assert not masks["adaptive"][1200] and masks["guarded"][1200]
    assert masks["adaptive"].sum() < masks["fixed"].sum()
    assert np.isnan(diagnostics["mw_running"].threshold[3600])
    output = tmp_path / "slips.csv"
    experiment["save_csv"](output, obs, diagnostics, masks)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == obs.sizes["time"]
    assert rows[1200]["step_l1_cycles"] == rows[1200]["step_l2_cycles"] == "12"
    assert rows[1800]["flag_gf_fit"] == "0" and rows[1800]["flag_mw_running"] == "1"
    assert abs(float(rows[1800]["gf_fit_residual_m"])) < 0.03
    assert np.isnan(float(rows[3600]["mw_running_threshold_cycles"]))
