"""Exercise both reference-code combinations in the TEC example."""

from __future__ import annotations

import csv
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture
from .test_code_leveled_tec import _METRES_PER_TECU, _dated

_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "12_slant_tec.py"


def _ionex(first):
    def row(value, label):
        return f"{value:<60}{label}\n"

    epochs = ["  2018     7    19     0     0     0", "  2018     7    19     0     1     0"]
    text = (
        row("     1.0            IONOSPHERE MAPS    GPS", "IONEX VERSION / TYPE")
        + row(epochs[0], "EPOCH OF FIRST MAP")
        + row(epochs[1], "EPOCH OF LAST MAP")
        + row("    60", "INTERVAL")
        + row("     2", "# OF MAPS IN FILE")
        + row("  6371.0", "BASE RADIUS")
        + row("   450.0 450.0   0.0", "HGT1 / HGT2 / DHGT")
        + row("     1.0  -1.0  -2.0", "LAT1 / LAT2 / DLAT")
        + row("    -1.0   1.0   2.0", "LON1 / LON2 / DLON")
        + row("DIFFERENTIAL CODE BIASES", "START OF AUX DATA")
        + row("Reference observables for GPS: C1W-C2W", "COMMENT")
        + row("   G07     4.000     0.050", "PRN / BIAS / RMS")
        + row(f"Reference observables for TEST 12345M001 (G): {first}-C2W", "COMMENT")
        + row("   G  TEST 12345M001          -1.000     0.050", "STATION / BIAS / RMS")
        + row("DIFFERENTIAL CODE BIASES", "END OF AUX DATA")
        + row("", "END OF HEADER")
    )
    for number, epoch in enumerate(epochs, 1):
        text += row(f"{number:6d}", "START OF TEC MAP") + row(epoch, "EPOCH OF CURRENT MAP")
        for lat in (1, -1):
            text += row(f"  {lat:6.1f}  -1.0   1.0   2.0 450.0", "LAT/LON1/LON2/DLON/H")
            text += "  140  140\n"
        text += row(f"{number:6d}", "END OF TEC MAP")
    return text + row("", "END OF FILE")


@pytest.mark.parametrize(("code", "sat_ns"), [("C1W", 4), ("C1C", 2)])
def test_known_zenith_and_reversed_bias_controls(tmp_path, monkeypatch, code, sat_ns):
    ionex = tmp_path / "map.inx"
    ionex.write_text(_ionex(code))
    output = tmp_path / "links.csv"

    # Only the orbit geometry is controlled. The first point is below
    # the mask. All others look straight up through a constant 14 TECU.
    def geometry(obs, nav, *, codes, receiver_ecef_m):
        assert codes == code
        return xr.Dataset(
            {
                "elevation_deg": (("time", "sv"), np.array([30] + [90] * 6)[:, None]),
                "reception_frame_position": (
                    ("time", "sv", "xyz"),
                    np.broadcast_to([26_600_000, 0, 0], (7, 1, 3)),
                ),
            },
            coords={"time": obs.time, "sv": obs.sv},
        )

    monkeypatch.setattr(rp, "gps_transmit_states", geometry)
    metre = 0.299792458
    obs = _dated(np.full(7, 14), bias=(sat_ns - 1) * metre)
    obs["time"] = obs.time + np.timedelta64(18, "s")
    obs.attrs.update(
        position=[6_378_137, 0, 0], marker_number="12345M001", version=3.05, time_system="GPS"
    )
    extra = []
    if code == "C1C":
        obs = obs.rename(C1W="C1C")
        path = tmp_path / "P1C11807.DCB"
        path.write_text("DIFFERENTIAL (P1-C1) CODE BIASES\nG07    2.000    0.050\n")
        extra = ["--p1c1", str(path)]
    source = rp.to_rinex_obs(obs, tmp_path / "test.rnx")
    args = [
        str(_SCRIPT),
        str(source),
        "--nav",
        str(fixture("14601736.18n")),
        "--ionex",
        str(ionex),
        "--min-samples",
        "3",
        "--check-signs",
        "--csv",
        str(output),
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(_SCRIPT), run_name="__main__")
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert rows[0]["time_utc"].startswith("2018-07-19T00:00:01")
    for row in rows:
        assert row["p1"] == code and row["station"] == "TEST"
        assert float(row["map_stec"]) == pytest.approx(14)
        assert float(row["dcb_m"]) == pytest.approx((sat_ns - 1) * metre)
        assert float(row["level"]) == pytest.approx(14, abs=0.01)
        factor = metre / _METRES_PER_TECU
        assert float(row["flip_sat"]) == pytest.approx(14 - 2 * sat_ns * factor, abs=0.01)
        assert float(row["flip_rx"]) == pytest.approx(14 + 2 * factor, abs=0.01)
