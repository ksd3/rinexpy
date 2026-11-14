"""Replay the F9P drive from RTK Explorer with its companion RTKLIB solution.

Download the ZIP from https://rtkexplorer.com/download/car-data-u-blox-f9p-and-u-blox-m8t/
and build convbin from the EX branch of rtklibexplorer/RTKLIB (c89aadd88).

    uv run python benchmarks/check_car_track.py car.zip --convbin /path/to/convbin
    uv run python benchmarks/check_car_track.py car.zip --convbin /path/to/convbin --sweep

convbin supplies the broadcast ephemeris. rinexpy reads both raw observation
streams, retaining the rover's 5 Hz lock history between 1 Hz base samples.
The published combined multi-band, four-constellation trajectory is an
independent processing result from the same observations, not surveyed truth.
Statistics cover only common epochs with a published Q=1 reference fix.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy.geodesy import lla_to_ecef
from rinexpy.ubx import iter_messages

if __package__:
    from .check_ubx import _check
else:
    from check_ubx import _check

_SHA256 = "be916fe60b7cb3e86300d6b53dcf7f7c4310035d79105ad89e015800190de460"


def _reference(text: str) -> tuple[np.ndarray, np.ndarray]:
    times, llh = [], []
    for line in text.splitlines():
        if not line.strip() or line.startswith("%"):
            continue
        day, stamp, lat, lon, height, status, *_ = line.split()
        if status == "1":
            times.append(day.replace("/", "-") + "T" + stamp)
            llh.append((float(lat), float(lon), float(height)))
    epochs = np.array(times, dtype="datetime64[ns]")
    if not times or np.isnat(epochs).any() or np.any(epochs[1:] <= epochs[:-1]):
        raise ValueError("expected increasing epochs with fixed reference solutions")
    return epochs, np.asarray(lla_to_ecef(*np.asarray(llh).T)).T


def _convert(exe: Path, path: Path, *args: str) -> xr.Dataset:
    out = path.with_suffix(".obs")
    subprocess.run(
        [str(exe), *args, "-v", "3.04", "-od", "-os", "-o", str(out), str(path)],
        cwd=path.parent,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=True,
    )
    return rp.rinexobs(out, useindicators=True)


def _replay(converter: Path, folder: Path) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    rover_file, station = folder / "rover.ubx", folder / "base.rtcm3"
    nav = folder / "rover.nav"
    expected = _convert(
        converter,
        rover_file,
        "-r",
        "ubx",
        "-ro",
        "-MULTICODE -MAX_STD_CP=14 -TADJ=0.2",
        "-n",
        str(nav),
    )
    raw = rp.load_ubx(rover_file, strict=True)
    rover = rp.align_receiver_clock(raw, 0.2, max_offset_s=0.005)
    np.testing.assert_array_equal(rover.time, expected.time)
    restored = rp.apply_receiver_clock(rover, undo=True)
    for name in raw.data_vars:
        np.testing.assert_allclose(restored[name], raw[name], rtol=0, atol=1e-7)
    # EX computes the correction from floating point seconds of GPS week.
    # Reproduce its rounding separately to isolate the 20-26 ps discrepancy.
    with rover_file.open("rb") as stream:
        ticks = np.array([m["rcv_tow"] for m in iter_messages(stream) if m.get("n_meas")]) / 0.2
    offset = (ticks - np.floor(ticks + 0.5)) * 0.2
    difference_ps = np.max(np.abs(offset - rover.receiver_clock_offset.values)) * 1e12
    print(f"Maximum grid correction difference vs convbin {difference_ps:.3f} ps")
    compatible = rp.apply_receiver_clock(raw, offset)
    # RINEX 3.04 stores the epoch to 100 ns. Round before comparing.
    ns = compatible.time.values.astype("i8")
    rounded = ((ns + 50) // 100 * 100).astype("datetime64[ns]")
    print("Rover", dict(_check(compatible.assign_coords(time=rounded), expected, reference=True)))
    base = rp.load_rtcm3(station, reference_time="2018-11-29")
    expected = _convert(converter, station, "-r", "rtcm3", "-tr", "2018/11/28", "23:46:00")
    # RTKLIB stores Doppler in a float field before the RINEX conversion.
    compatible = base.copy(deep=False)
    for name in base.data_vars:
        if str(name).startswith("D"):
            compatible[name] = base[name].astype("f4").astype("f8")
    print("Base", dict(_check(compatible, expected, reference=True)))
    return rover, base, rp.rinexnav(nav, use="G", records=True)


def _statistics(errors: np.ndarray) -> str:
    good = errors[np.isfinite(errors)]
    if not good.size:
        return "0 - - -"
    return f"{good.size} " + " ".join(f"{e:.3f}" for e in np.percentile(good, [50, 95, 100]))


def compare(
    rover: xr.Dataset,
    base: xr.Dataset,
    nav: xr.Dataset,
    epochs: np.ndarray,
    xyz: np.ndarray,
    *,
    sweep: bool = False,
    partial_history: bool = False,
) -> None:
    """Report ECEF discrepancies in metres and the counts that produced them."""
    common = np.intersect1d(rover.time.values, base.time.values)
    paired, rows, reference = np.intersect1d(rover.time.values, epochs, return_indices=True)
    count = np.intersect1d(common, paired).size
    if not count:
        raise ValueError("no synchronized epochs with a reference fix")
    print(f"{common.size} shared epochs, {count} with a reference fix")
    print(
        "C/N0  mask  solve(s)  all (n median P95 max)  fixed (n median P95 max)  differences in m"
    )
    options = product([0, 30, 33, 35, 37, 40, 42], [5, 10, 15, 20]) if sweep else [(0, 10)]
    for threshold, elevation in options:
        r, b = rover, base
        if threshold:
            r, b = (x.assign(C1C=x.C1C.where(threshold <= x.S1C)) for x in (rover, base))
        start = perf_counter()
        track = rp.rtk_from_rinex(
            r, b, nav, elevation_mask_deg=elevation, partial_history=partial_history
        )
        seconds = perf_counter() - start
        errors = np.linalg.norm(track.position.values[rows] - xyz[reference], axis=1)
        fixed = track.status.values[rows] == "fixed"
        if not np.isfinite(errors).any():
            raise ValueError("no positions at reference epochs")
        print(
            f"{threshold:4d} {elevation:4d} {seconds:9.3f}  "
            f"{_statistics(errors):24s} {_statistics(errors[fixed])}",
            flush=True,
        )
        if not sweep:
            partial = track.status.values[rows] == "partial"
            print(f"Partial positions (m)  {_statistics(errors[partial])}")


def compare_velocity(
    rover: xr.Dataset, nav: xr.Dataset, epochs: np.ndarray, xyz: np.ndarray, lags: list[int]
) -> None:
    """Compare interval means with the same two published fixed endpoints."""
    _, rows, reference = np.intersect1d(rover.time.values, epochs, return_indices=True)
    track = rp.spp_from_rinex(rover, nav)
    target = np.full_like(track.position.values, np.nan, dtype=float)
    target[rows] = xyz[reference]
    print("Mean velocity discrepancy in mm/s for identical reference intervals")
    print("Steps  valid  common  TDCP (n median P95 max)    differenced code positions")
    for lag in lags:
        result = rp.tdcp_from_rinex(rover, nav, lag=lag, receiver_ecef_m=track.position)
        dt = result.interval_s.values[lag:, None]
        expected = (target[lag:] - target[:-lag]) / dt
        code = (track.position.values[lag:] - track.position.values[:-lag]) / dt
        tdcp = result.velocity_m_s.values[lag:]
        errors = np.linalg.norm(tdcp - expected, axis=1) * 1000
        baseline = np.linalg.norm(code - expected, axis=1) * 1000
        common = np.isfinite(errors) & np.isfinite(baseline)
        valid = int(np.isfinite(tdcp).all(axis=1).sum())
        if not common.any():
            raise ValueError(f"no complete reference intervals at lag {lag}")
        print(
            f"{lag:5d}  {valid:5d}  {common.sum():6d}  "
            f"{_statistics(errors[common]):30s} {_statistics(baseline[common])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--convbin", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true", help="try 28 signal and elevation cutoffs")
    parser.add_argument(
        "--partial-history", action="store_true", help="use float history for partial fixes"
    )
    parser.add_argument(
        "--velocity-lags", nargs="+", type=int, help="also compare velocity over these step counts"
    )
    args = parser.parse_args()
    if args.velocity_lags and min(args.velocity_lags) < 1:
        parser.error("velocity step counts must be positive")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _SHA256:
            parser.error("unexpected ZIP checksum, use the RTK Explorer November 2018 drive")
    with TemporaryDirectory() as tmp, ZipFile(args.archive) as archive:
        folder = Path(tmp)
        (folder / "rover.ubx").write_bytes(archive.read("rov_f9_2346.ubx"))
        (folder / "base.rtcm3").write_bytes(archive.read("base_f9_2346.rtcm3"))
        reference = _reference(archive.read("f9_post_2346.pos").decode("ascii"))
        data = _replay(args.convbin.resolve(), folder)
        compare(*data, *reference, sweep=args.sweep, partial_history=args.partial_history)
        if args.velocity_lags:
            compare_velocity(data[0], data[2], *reference, args.velocity_lags)


if __name__ == "__main__":
    main()
