"""Compare GPS ionospheric variability across stations on a single day.

Supply local RINEX observations and broadcast navigation for the same date.
For example, on 10 May 2024 (day of year 131):

    uv run python examples/11_roti.py *2024131*MO.crx.gz \
        --nav BRDM00DLR_S_20241310000_01D_MN.rnx.gz --hourly --csv day131.csv

Daily summaries are printed by default. --links writes one row per
complete window for mapping the tracks on a 350 km shell. Time labels
are GPS time, 18 seconds ahead of UTC in May 2024. Keep the sampling
interval, elevation mask and signal pair consistent across days. Each
file begins a fresh track. A daily comparison excludes windows through
midnight. This is a variability proxy, also affected by the receiver,
multipath, unreported cycle slips and changing line-of-sight geometry.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

import rinexpy as rp


def station_rates(path: Path, nav: xr.Dataset, elevation_deg: float) -> xr.Dataset:
    """Mask low elevations before differencing to prevent mixed windows."""
    obs = rp.rinexobs(path, use="G", meas=["C1", "P1", "L1", "L2"], useindicators=True)
    receiver = obs.attrs.get("position")
    if receiver is None:
        raise ValueError(f"{path} lacks approximate receiver coordinates")
    states = rp.gps_transmit_states(obs, nav, receiver_ecef_m=receiver)
    screened = obs.where(states.elevation_deg >= elevation_deg)
    result = rp.roti(screened, bands=(1, 2))
    result["elevation_deg"] = states.elevation_deg
    result["pierce_latitude"], result["pierce_longitude"] = (
        (("time", "sv"), values)
        for values in rp.pierce_point_ecef(receiver, states.reception_frame_position.values)
    )
    result.attrs["station"] = str(obs.attrs.get("marker_name", path.stem)).strip()
    return result


def write_links(data: xr.Dataset, writer: Any) -> None:
    """Write geolocated samples, including the actual signal identifiers."""
    station = data.attrs["station"]
    n, sv = np.nonzero(np.isfinite(data.roti.values))
    timestamp = np.datetime_as_string(data.time.values, unit="ns")
    columns = [
        data[name].values[n, sv]
        for name in ("elevation_deg", "pierce_latitude", "pierce_longitude", "rot", "roti")
    ]
    writer.writerows(
        zip(
            np.broadcast_to(station, n.size),
            timestamp[n],
            data.sv.values[sv],
            data.l1.values[sv],
            data.l2.values[sv],
            *columns,
            strict=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", nargs="+", type=Path)
    parser.add_argument("--nav", type=Path, required=True)
    parser.add_argument("--elevation", type=float, default=30, help="Minimum elevation in degrees")
    parser.add_argument("--hourly", action="store_true", help="Group windows by ending hour")
    parser.add_argument("--csv", type=Path, help="New summary CSV file")
    parser.add_argument("--links", type=Path, help="New geolocated sample CSV file")
    args = parser.parse_args()
    if not 0 <= args.elevation < 90:
        parser.error("--elevation must be between 0 and 90 degrees, excluding 90")
    nav = rp.rinexnav(args.nav, use="G", records=True)
    print("Station       Period GPST     Windows   Median     P95     P99 (TECU/min)")
    with ExitStack() as stack:
        summary = tracks = None
        if args.csv:
            summary = csv.writer(
                stack.enter_context(args.csv.open("x", newline="", encoding="utf-8"))
            )
            summary.writerow(["station", "period_gps", "windows", "median", "p95", "p99"])
        if args.links:
            tracks = csv.writer(
                stack.enter_context(args.links.open("x", newline="", encoding="utf-8"))
            )
            tracks.writerow(
                [
                    "station",
                    "time_gps",
                    "sv",
                    "l1",
                    "l2",
                    "elevation_deg",
                    "pierce_lat_deg",
                    "pierce_lon_deg",
                    "rot_tecu_per_min",
                    "roti_tecu_per_min",
                ]
            )
        for path in args.observations:
            data = station_rates(path, nav, args.elevation)
            station = data.attrs["station"]
            if tracks is not None:
                write_links(data, tracks)
            periods = data.time.values.astype("datetime64[h]" if args.hourly else "datetime64[D]")
            for period in np.unique(periods):
                rates = data.roti.values[periods == period]
                valid = rates[np.isfinite(rates)]
                quantiles = np.quantile(valid, [0.5, 0.95, 0.99]) if len(valid) else [np.nan] * 3
                print(
                    f"{station[:12]:<12} {period!s:15} {len(valid):8d} "
                    + " ".join(f"{value:8.4f}" for value in quantiles)
                )
                if summary is not None:
                    summary.writerow([station, str(period), len(valid), *quantiles])


if __name__ == "__main__":
    main()
