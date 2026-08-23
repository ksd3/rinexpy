"""Check a disputed GLONASS orbit against independent station ranges.

Use local products. The script does no downloads. To reproduce the R12
discrepancy on 31 December 2016, use these files:

- https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2016/366/BRDC00WRD_R_20163660000_01D_MN.rnx.gz
- https://www.aiub.unibe.ch/download/CODE/2016/COD19296.EPH.Z
- https://igs.bkg.bund.de/root_ftp/IGS/obs/2016/366/wtzr3660.16d.Z
- https://igs.bkg.bund.de/root_ftp/IGS/obs/2016/366/BRUX00BEL_R_20163660000_01D_30S_MO.crx.gz
- https://igs.bkg.bund.de/root_ftp/IGS/obs/2016/366/MCHL00AUS_R_20163660000_01D_30S_MO.crx.gz
- https://igs.bkg.bund.de/root_ftp/IGS/obs/2016/366/WIND00NAM_R_20163660000_01D_30S_MO.crx.gz

Example: uv run python benchmarks/check_glonass_ranges.py NAV SP3 OBS1 OBS2 --sv R12
Repeat with --sv R01 as a control.

Use each station's approximate RINEX position and C1C or C1 pseudoranges.
Evaluate both products at the same signal emission times with the same
broadcast satellite clocks and Earth rotation model. For each product,
subtract the median range residual of at least three *other* GLONASS
satellites at that epoch to remove the common receiver clock. Compare only
epochs with matching orbit coverage. The target never sets the reference.

This test distinguishes large inconsistencies. Atmosphere, antenna offsets,
code biases, subsecond time-system offsets and frame transformations are
unmodelled. A small residual does not establish precise orbit accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from rinexpy import GlonassEphemeris, interpolate_sp3, load_sp3, rinexnav, rinexobs
from rinexpy.gpstime import _nominal_gpst, gpst_to_utc
from rinexpy.spp import _receive_frame

_C = 299_792_458.0


def _positions(
    model: GlonassEphemeris,
    sp3: xr.Dataset,
    sv: np.ndarray,
    receive: np.ndarray,
    ranges: np.ndarray,
    step_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return broadcast clocks and both positions at the same transmit times."""
    measured_s = ranges / _C
    tx = receive - np.rint(measured_s * 1e9).astype("timedelta64[ns]")
    first = model.state(sv, gpst_to_utc(tx, leap_second="nat"))
    bias = np.where(first["valid"], first["clock_bias_s"], 0.0)
    tx = receive - np.rint((measured_s + bias) * 1e9).astype("timedelta64[ns]")
    orbit = model.state(sv, gpst_to_utc(tx, leap_second="nat"))
    broadcast = orbit["position_m"]
    precise = np.full_like(broadcast, np.nan)
    for label in np.unique(sv):
        rows = sv == label
        interpolated = interpolate_sp3(
            sp3.sel(sv=[label]), tx[rows], order=10, extrapolate=False, max_gap=step_s
        )
        precise[rows] = interpolated.position.values[:, 0] * 1000.0
    return orbit["clock_bias_s"], broadcast, precise


def _report(residuals: np.ndarray) -> None:
    for product, values in zip(("FDMA", "SP3"), residuals, strict=True):
        p50, p95, worst = np.percentile(np.abs(values), [50, 95, 100])
        print(f"  {product:4s}    {p50:11.3f}    {p95:11.3f}    {worst:11.3f}")


def _station(
    path: Path, target: str, model: GlonassEphemeris, sp3: xr.Dataset, step_s: float
) -> np.ndarray:
    obs = rinexobs(path, use={"R"}, meas=["C1"])
    station = path.name[:4].upper()
    site = np.asarray(obs.attrs.get("position"), dtype=float)
    if site.shape != (3,) or not np.isfinite(site).all() or not np.any(site):
        raise ValueError(f"{path} lacks a receiver position")
    if not obs.attrs.get("time_system"):
        raise ValueError(f"{path} lacks an observation time system")
    scale = obs.attrs["time_system"]
    time = _nominal_gpst(obs.time.values, scale)
    labels = np.intersect1d(obs.sv.values, sp3.sv.values)
    code = "C1C" if "C1C" in obs else "C1"
    if code not in obs or target not in labels:
        print(f"{station} skipped, no shared {target} C1C/C1 code")
        return np.empty((2, 0))
    ranges = obs[code].sel(sv=labels).transpose("time", "sv").values
    observed = np.isfinite(ranges) & (ranges > 0) & (ranges < _C)
    i, j = np.nonzero(observed)
    clocks, broadcast, precise = _positions(model, sp3, labels[j], time[i], ranges[i, j], step_s)
    available = np.zeros_like(observed)
    available[i, j] = np.isfinite(clocks)
    common = np.zeros_like(observed)
    common[i, j] = np.isfinite(clocks) & np.isfinite(precise).all(axis=1)

    column = int(np.flatnonzero(labels == target)[0])
    others = labels != target
    matched = common[:, column] & (common[:, others].sum(axis=1) >= 3)
    missing_fdma = np.count_nonzero(observed[:, column] & ~available[:, column])
    missing_sp3 = np.count_nonzero(available[:, column] & ~common[:, column])
    missing_refs = np.count_nonzero(common[:, column] & ~matched)
    print(
        f"{station} {code} matched {matched.sum()}/{observed[:, column].sum()}, "
        f"missing FDMA {missing_fdma}, missing SP3 {missing_sp3}, insufficient references {missing_refs}"
    )
    if not matched.any():
        return np.empty((2, 0))

    residuals = np.empty((2, matched.sum()))
    for k, positions in enumerate((broadcast, precise)):
        geometric = np.linalg.norm(_receive_frame(positions, site) - site, axis=1)
        residual = np.full_like(ranges, np.nan, dtype=float)
        residual[i, j] = ranges[i, j] + _C * clocks - geometric
        residual[~common] = np.nan
        receiver = np.nanmedian(residual[matched][:, others], axis=1)
        residuals[k] = residual[matched, column] - receiver
    _report(residuals)
    return residuals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nav", type=Path)
    parser.add_argument("sp3", type=Path)
    parser.add_argument("obs", type=Path, nargs="+")
    parser.add_argument("--sv", default="R12", help="Target GLONASS slot")
    args = parser.parse_args()
    nav = rinexnav(args.nav, records=True, use={"R"})
    model = GlonassEphemeris(nav)
    sp3 = load_sp3(args.sp3, mask_missing=True)
    if sp3.attrs.get("time_system") != "GPS":
        parser.error("use a GPS-time SP3 orbit")
    if args.sv not in nav.sv.values or args.sv not in sp3.sv.values:
        parser.error(f"both products must include {args.sv}")
    steps = np.diff(sp3.time.values) / np.timedelta64(1, "s")
    if steps.size < 10 or (steps <= 0).any():
        parser.error("use at least eleven strictly increasing SP3 epochs")
    step_s = float(np.median(steps))
    print(f"{args.sv} absolute single-difference code residuals [m]")
    print(f"  {'Orbit':6s}  {'Median':>11s}    {'p95':>11s}    {'Maximum':>11s}")
    results = [_station(path, args.sv, model, sp3, step_s) for path in args.obs]
    all_rows = np.concatenate(results, axis=1)
    if not all_rows.size:
        parser.error("no matching ranges with three reference satellites")
    if len(results) > 1:
        print(f"All {all_rows.shape[1]:,} matched observations")
        _report(all_rows)


if __name__ == "__main__":
    main()
