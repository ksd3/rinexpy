"""Withhold CODE receiver biases and estimate them from two GPS pseudoranges.

    uv run python benchmarks/check_receiver_dcb.py --download --week
    uv run python benchmarks/check_receiver_dcb.py --week
    uv run python benchmarks/check_receiver_dcb.py --site CEBR --day 200

July 16-22, 2018. Inputs are checksum-verified, and downloads are opt-in.
No receiver bias enters the estimator. Compare full estimates and separate
odd/even PRN estimates with the published DCBs. A missing CODE estimate
appears as nan and is excluded from the summary. These are consistency
checks because the CODE global maps and satellite biases draw on the same
network. Map error and monthly P1-C1 transfer error can affect the result.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy.dcb import read_code_dcb
from rinexpy.ionex import mslm_mapping
from rinexpy.tec import estimate_receiver_dcb

if __package__:
    from .igs_2018 import DAYS, DEFAULT_FOLDER, STATIONS, product, station_file
else:
    from igs_2018 import DAYS, DEFAULT_FOLDER, STATIONS, product, station_file


def mapped_tec(
    obs: xr.Dataset, nav: xr.Dataset, maps: xr.Dataset, code: str, mask: float
) -> xr.DataArray:
    """Retain only high-elevation GPS links and map in UTC."""
    xyz = obs.attrs["position"]
    states = rp.gps_transmit_states(obs, nav, receiver_ecef_m=xyz, codes=code)
    el = states.elevation_deg.values
    row, col = np.nonzero(el >= mask)
    lat, lon = rp.pierce_point_ecef(
        xyz,
        states.reception_frame_position.values[row, col],
        height_km=maps.attrs["height_km"],
        earth_radius_km=maps.attrs["BASE RADIUS"],
    )
    utc = np.asarray(rp.gpst_to_utc(obs.time.values))
    vtec = rp.interp_tec(maps, lat, lon, utc[row], rotate=True)
    reference = xr.full_like(obs[code], np.nan, dtype=float)
    reference.attrs = {"units": "TECU"}
    reference.values[row, col] = vtec * mslm_mapping(el[row, col])
    return reference


def satellite_bias(
    obs: xr.Dataset, daily: rp.BiasIndex, monthly: rp.BiasIndex, code: str
) -> xr.DataArray:
    """Use P1-P2 directly, or subtract P1-C1 to form C1-P2 as in example 12."""
    utc = rp.gpst_to_utc(obs.time.values)
    result = xr.full_like(obs[code], np.nan, dtype=float)
    result.attrs = {"units": "m"}
    for j, sv in enumerate(obs.sv.values):
        sat = daily.values(utc, prn=sv, obs1="C1W", obs2="C2W")
        if code == "C1C":
            sat -= monthly.values(utc, prn=sv, obs1="C1W", obs2="C1C")
        result.values[:, j] = sat
    return result


def report(label: str, errors: list[float]) -> None:
    if errors:
        delta = np.asarray(errors)
        median, p95 = np.percentile(abs(delta), [50, 95])
        rms = np.sqrt(np.mean(delta**2))
        print(
            f"{label} ({len(delta)}) median absolute {median:.3f} ns, p95 {p95:.3f} ns, RMS {rms:.3f} ns"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--site", choices=STATIONS, action="append")
    parser.add_argument("--day", type=int, choices=DAYS, default=200)
    parser.add_argument("--week", action="store_true")
    parser.add_argument("--elevation", type=float, default=20)
    args = parser.parse_args()
    if not 10 <= args.elevation < 90:
        parser.error("use an elevation from 10 up to 90 degrees, excluding 90")

    def source(name: str) -> Path:
        return product(args.folder, name, args.download)

    monthly = rp.BiasIndex(r for r in read_code_dcb(source("P1C11807.DCB.Z")) if not r["station"])
    errors: list[float] = []
    splits: list[float] = []
    timings: list[float] = []
    print("Day Site Pair      PRNs   Samples    Fit ns    Odd ns   Even ns   CODE ns")
    for day in DAYS if args.week else (args.day,):
        nav = rp.rinexnav(source(f"BRDC00IGS_R_2018{day}0000_01D_MN.rnx.gz"), use="G", records=True)
        path = source(f"CODG{day}0.18I.Z")
        maps = rp.load_ionex(path)
        rows = rp.read_ionex_dcb(path)
        daily = rp.BiasIndex(r for r in rows if not r["station"])
        known = {r["station"]: r for r in rows if r["prn"] == "G" and r["station"]}
        for site in args.site or STATIONS:
            rinex = station_file(args.folder, site, day, args.download)
            obs = rp.rinexobs(rinex, use="G", meas=["C1W", "C1C", "C2W"])
            if obs.attrs["marker_name"][:4].upper() != site:
                raise ValueError(f"{site} marker differs from filename")
            # Choose the pair from the receiver file alone.
            first = "C1W" if "C1W" in obs else "C1C"
            codes = (first, "C2W")
            ref = mapped_tec(obs, nav, maps, first, args.elevation)
            sat = satellite_bias(obs, daily, monthly, first)
            start = perf_counter()
            result = estimate_receiver_dcb(obs, ref, codes=codes, satellite_dcb_m=sat)
            timings.append(perf_counter() - start)
            value = result.receiver_dcb_ns.item()
            odd = np.array([int(sv[1:]) % 2 == 1 for sv in obs.sv.values])
            halves = [
                estimate_receiver_dcb(
                    obs.isel(sv=use),
                    ref.isel(sv=use),
                    codes=codes,
                    satellite_dcb_m=sat.isel(sv=use),
                ).receiver_dcb_ns.item()
                for use in (odd, ~odd)
            ]
            if not np.all(np.isfinite([value, *halves])):
                raise ValueError(f"insufficient data for {site} on day {day}")
            published = np.nan
            if site in known:
                row = known[site]
                if (
                    row.get("domes") != obs.attrs.get("marker_number")
                    or (row["obs1"], row["obs2"]) != codes
                ):
                    raise ValueError(f"{site} monument or code pair differs from CODE")
                published = row["value"]
                errors.append(value - published)
                splits.extend(half - published for half in halves)
            count = result.eligible.sum().item()
            samples = result.n_samples.where(result.eligible, 0).sum().item()
            print(
                f"{day} {site} {'-'.join(codes)} {count:6d} {samples:9d} "
                f"{value:9.3f} {halves[0]:9.3f} {halves[1]:9.3f} {published:9.3f}"
            )
    report("All PRNs", errors)
    report("Odd/even PRNs", splits)
    print(f"Median estimation after geometry and bias lookup {1000 * np.median(timings):.3f} ms")


if __name__ == "__main__":
    main()
