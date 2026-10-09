"""Compare July 2018 PPP zenith delays to TU Wien's station-wise VMF3_OP series.

VMF3 provides independent numerical weather model delays at 00, 06, 12
and 18 UT. The daily PPP runs start at midnight, so the first sample is
excluded consistently. Both water conversions share a GPT2w climatological
column temperature. The result measures product agreement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import rinexpy as rp

Reference = list[tuple[np.datetime64, float, float]]


def zenith_delays(source: Path) -> dict[str, Reference]:
    """Read station, MJD and hydrostatic and wet delays in metres from a daily .vmf3_g file."""
    rows = np.loadtxt(
        source,
        usecols=(0, 1, 4, 5),
        ndmin=1,
        dtype=[("site", "U4"), ("mjd", "f8"), ("dry", "f8"), ("wet", "f8")],
    )
    selected = rows[rows["mjd"] % 1 != 0]
    seconds = np.rint(selected["mjd"] * 86400).astype("timedelta64[s]")
    epochs = rp.utc_to_gpst(np.datetime64("1858-11-17") + seconds)
    by_station: dict[str, Reference] = {}
    for row, epoch in zip(selected, epochs, strict=True):
        by_station.setdefault(str(row["site"]), []).append(
            (epoch, float(row["dry"]), float(row["wet"]))
        )
    return by_station


@dataclass
class WaterCheck:
    expected: int = 0
    invalid: int = 0
    delays: list[tuple[float, float]] = field(default_factory=list)
    pairs: list[tuple[float, float]] = field(default_factory=list)

    def compare(self, trace: list[dict], reference: Reference) -> None:
        """Sample PPP at the reference epoch with at most a 60 s interpolation span."""
        times = np.array([row["epoch"] for row in trace], dtype="datetime64[ns]")
        values = np.array(
            [
                (row["zhd_m"], row["zwd_m"], row["weighted_mean_temperature_k"], row["pwv_mm"])
                for row in trace
            ]
        )
        self.expected += len(reference)
        self.invalid += int(np.count_nonzero(~np.isfinite(values[:, 3])))
        for epoch, model_zhd, model_zwd in reference:
            i = int(np.searchsorted(times, epoch))
            if i == len(times):
                continue
            if epoch == times[i]:
                dry, wet, tm, water = values[i]
            else:
                if i == 0 or times[i] - times[i - 1] > np.timedelta64(60, "s"):
                    continue
                weight = (epoch - times[i - 1]) / (times[i] - times[i - 1])
                dry, wet, tm, water = (1 - weight) * values[i - 1] + weight * values[i]
            if np.isfinite([dry, wet, model_zhd, model_zwd]).all():
                self.delays.append((1000 * (dry - model_zhd), 1000 * (wet - model_zwd)))
            model_water = rp.precipitable_water_vapor(model_zwd, tm)
            if np.isfinite([water, model_water]).all():
                self.pairs.append((water, float(model_water)))

    def report(self) -> None:
        print(
            f"VMF3_OP  {len(self.delays)}/{self.expected} epochs at 06, 12 and 18 UTC, "
            f"{len(self.pairs)} water comparisons, "
            f"{self.invalid} PPP updates without valid precipitable water"
        )
        if self.delays:
            dry_mm, wet_mm = np.array(self.delays).T
            for label, errors in [
                ("hydrostatic", dry_mm),
                ("wet", wet_mm),
                ("total", dry_mm + wet_mm),
            ]:
                median, p95, maximum = np.percentile(abs(errors), [50, 95, 100])
                print(
                    f"Absolute {label} delay difference in mm  {median:.3f}  {p95:.3f}  {maximum:.3f}"
                )
        if not self.pairs:
            return
        water, model_water = np.array(self.pairs).T
        print("Product agreement with shared GPT2w column temperature")
        median, p95, maximum = np.percentile(abs(water - model_water), [50, 95, 100])
        print(
            f"Absolute precipitable water difference in mm  {median:.3f}  {p95:.3f}  {maximum:.3f}"
        )
        if np.ptp(water) and np.ptp(model_water):
            print(f"Water correlation  {np.corrcoef(water, model_water)[0, 1]:.3f}")
