"""Compare a month of GPS signal-in-space errors with Figure 5 of
Montenbruck and Steigenberger (2025), GPS Solutions 29:33.

Run from the source checkout. The first command lists public source
URLs. Store each file in the same directory under its original name.
The second command reads local files only and writes CSV to stdout.

    uv run python -m benchmarks.gps_sisre_month 2024-04 igs20_2309.atx --urls
    uv run python -m benchmarks.gps_sisre_month 2024-04 igs20_2309.atx \
        --directory /path/to/products > april.csv

Use a precise ANTEX catalogue covering all PRN assignments in the
month, including any changes partway through. The broadcast model is
igs20_2290.atx. April 2024 requires the G01 reassignment in igs20_2309.
See benchmarks/check_gps_sisre.py for assumptions about time, frame,
clocks, antennas, GPS signals and TGD/ISC and CAS bias corrections.

Each day uses 00:00 through 23:55 GPST at five-minute spacing. Pool
individual finite samples for the monthly RMS and percentile. The
denominator covers all GPS columns present in each CODE product and
can change daily. The seven exclusion counts partition the missing
combined samples. Missing or invalid source days are reported to
stderr and cause a nonzero exit status, even if a partial CSV is
available. A blank metric means no eligible samples for that statistic.

For LNAV, compare the latest eligible transmissions with and without
excluding every contradictory copy of an issue and models with all
15 orbit coefficients duplicated across PRNs. This is an offline
diagnostic. It does not require the precise measurements to decide
what to exclude. The paired columns use only satellite-epochs with
finite SISRE in both policies, keeping each policy's epoch clock
datum. On the screened rows, "lost" and "gained" count changes in
availability, while "replaced" counts matches with a different orbit,
raw clock difference or age. CNAV rows use one policy. No outliers
are clipped. The study does not specify identical conflict handling.
https://doi.org/10.1007/s10291-024-01793-6

By default each case searches only healthy broadcasts. Add
--respect-health-updates to stop using an older message after
a transmission fails the health checks. For example, on April 3,
2024, a new unhealthy LNAV transmission from G17 at 15:12:36 GPST
supersedes a healthy model whose two-hour age limit is 18:00:00.
This option appends "+health_updates" to the policy labels.
"""

from __future__ import annotations

import argparse
import csv
import sys
from calendar import monthrange
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr
from benchmarks import check_gps_sisre as study

import rinexpy as rp

_IGS = "https://igs.bkg.bund.de/root_ftp/IGS"
_CODE = "https://www.aiub.unibe.ch/download/CODE_MGEX/CODE"
_ANTEX = "https://files.igs.org/pub/station/general/pcv_archive"
_BROADCAST = "igs20_2290.atx"
_ONE_DAY = timedelta(days=1)


def _days(month: str) -> list[date]:
    first = date.fromisoformat(month + "-01")
    if not date(2024, 2, 1) <= first <= date(2025, 1, 1):
        raise ValueError("use a full month in the WGS84(G2296) and IGS20 overlap")
    count = monthrange(first.year, first.month)[1]
    return [first + timedelta(days=i) for i in range(count)]


def _navigation(day: date) -> str:
    return f"{_IGS}/BRDC/{day:%Y/%j}/BRD400DLR_S_{day:%Y%j}0000_01D_MN.rnx.gz"


def _products(day: date) -> tuple[str, str]:
    week = (day - date(1980, 1, 6)).days // 7
    return (
        f"{_CODE}/{day:%Y}/COD0MGXFIN_{day:%Y%j}0000_01D_05M_ORB.SP3.gz",
        f"{_IGS}/products/{week}/CAS0OPSRAP_{day:%Y%j}0000_01D_01D_DCB.BIA.gz",
    )


def urls(month: str, precise: str) -> Iterator[str]:
    """List exact file locations with an extra navigation day at each edge."""
    days = _days(month)
    yield f"{_ANTEX}/{_BROADCAST}"
    yield f"{_ANTEX}/{precise}"
    yield _navigation(days[0] - _ONE_DAY)
    for day in days:
        yield _navigation(day)
        yield from _products(day)
    yield _navigation(days[-1] + _ONE_DAY)


@dataclass
class _Samples:
    total: int
    skips: dict[str, int]
    orbit: np.ndarray
    combined: np.ndarray
    paired: np.ndarray
    peak: float
    sv: str
    epoch: str
    lost: int = 0
    gained: int = 0
    replaced: int = 0


def _samples(result: xr.Dataset, paired: np.ndarray | None) -> _Samples:
    values = result.sisre.values
    combined = values[np.isfinite(values)]
    skips = study.skip_counts(result)
    if values.size != sum(skips.values()) + combined.size:
        raise ValueError("inconsistent SISRE exclusion counts")
    if combined.size:
        i, j = np.unravel_index(np.nanargmax(values), values.shape)
        peak, sv, epoch = float(values[i, j]), str(result.sv.values[j]), str(result.time.values[i])
    else:
        peak, sv, epoch = -np.inf, "", ""
    orbit = result.orbit_only.values
    return _Samples(
        values.size,
        skips,
        orbit[np.isfinite(orbit)],
        combined,
        values[paired] if paired is not None else combined,
        peak,
        sv,
        epoch,
    )


def _rms(values: np.ndarray) -> str:
    return f"{np.sqrt(np.mean(values**2)):.6f}" if values.size else ""


def _summary(period: str, case: str, policy: str, days: list[_Samples]) -> dict[str, str | int]:
    orbit = np.concatenate([day.orbit for day in days])
    combined = np.concatenate([day.combined for day in days])
    paired = np.concatenate([day.paired for day in days])
    worst = max(days, key=lambda day: day.peak)
    return {
        "period": period,
        "case": case,
        "policy": policy,
        "days": len(days),
        "samples": sum(day.total for day in days),
        **{k: sum(day.skips[k] for day in days) for k in days[0].skips},
        "orbit_n": orbit.size,
        "orbit_rms_m": _rms(orbit),
        "sisre_n": combined.size,
        "sisre_rms_m": _rms(combined),
        "p95_m": f"{np.percentile(combined, 95):.6f}" if combined.size else "",
        "max_m": f"{worst.peak:.6f}" if combined.size else "",
        "max_sv": worst.sv,
        "max_gpst": worst.epoch,
        "paired_n": paired.size,
        "paired_rms_m": _rms(paired),
        "lost": sum(day.lost for day in days),
        "gained": sum(day.gained for day in days),
        "replaced": sum(day.replaced for day in days),
    }


def _day_samples(
    nav: xr.Dataset,
    product: xr.Dataset,
    dcb: rp.BiasIndex,
    broadcast: study._Antennas,
    precise: study._Antennas,
    *,
    respect_health_updates: bool = False,
) -> dict[tuple[str, str], _Samples]:
    result: dict[tuple[str, str], _Samples] = {}
    for case in study._SIGNALS:
        raw = study.evaluate(
            nav,
            product,
            broadcast,
            precise,
            case=case,
            dcb=dcb,
            respect_health_updates=respect_health_updates,
        )
        if study._message(case) == "LNAV":
            checked = study.evaluate(
                nav,
                product,
                broadcast,
                precise,
                case=case,
                dcb=dcb,
                exclude_lnav_conflicts=True,
                respect_health_updates=respect_health_updates,
            )
            before = np.isfinite(raw.sisre.values)
            after = np.isfinite(checked.sisre.values)
            common = before & after
            changed = (
                (raw.age_s.values != checked.age_s.values)
                | (raw.clock_raw.values != checked.clock_raw.values)
                | np.any(raw.ecef_difference.values != checked.ecef_difference.values, axis=-1)
            )
            result[case, "available"] = _samples(raw, common)
            sample = _samples(checked, common)
            sample.lost = int(np.sum(before & ~after))
            sample.gained = int(np.sum(~before & after))
            sample.replaced = int(np.sum(common & changed))
            result[case, "exclude_conflicts"] = sample
        else:
            result[case, "available"] = _samples(raw, None)
    return result


def _run(
    month: str, catalogue: str, directory: Path, *, respect_health_updates: bool = False
) -> int:
    def local(url: str) -> Path:
        return directory / url.rsplit("/", 1)[-1]

    @lru_cache(maxsize=3)
    def navigation(epoch: date) -> xr.Dataset:
        path = local(_navigation(epoch))
        data = rp.rinexnav(path, use="G", records=True, message_types=["LNAV", "CNAV"])
        if not data.sizes.get("record"):
            raise ValueError(f"no usable records in {path.name}")
        return data

    days = _days(month)
    broadcast = rp.load_antex(directory / _BROADCAST, models=study._GPS)
    precise = rp.load_antex(directory / catalogue, models=study._GPS)
    grouped: dict[tuple[str, str], list[_Samples]] = defaultdict(list)
    seen = set()
    writer = None
    failed = False
    for day in days:
        try:
            inputs = [navigation(epoch) for epoch in (day - _ONE_DAY, day, day + _ONE_DAY)]
            nav = xr.concat(
                inputs, dim="record", data_vars="minimal", coords="minimal", compat="override"
            )
            for conflict in study._conflicts(nav):
                if conflict not in seen:
                    print(f"Conflicting LNAV copies for {conflict}", file=sys.stderr)
                    seen.add(conflict)
            sp3, bias = map(local, _products(day))
            ref = rp.load_sp3(sp3, use="G", mask_missing=True, include_flags=True)
            expected = np.datetime64(day) + np.arange(288) * np.timedelta64(5, "m")
            if not np.array_equal(ref.time.values[:288], expected):
                raise ValueError(f"incomplete or unexpected five-minute grid in {sp3.name}")
            dcb = rp.BiasIndex(rp.read_bsx(bias))
            day_results = _day_samples(
                nav, ref, dcb, broadcast, precise, respect_health_updates=respect_health_updates
            )
        except (OSError, ValueError) as exc:
            print(f"Skipped {day} because {exc}", file=sys.stderr)
            failed = True
            continue
        for (case, policy), sample in day_results.items():
            if respect_health_updates:
                policy += "+health_updates"
            if not sample.combined.size:
                print(f"No combined measurements on {day} case {case} {policy}", file=sys.stderr)
                failed = True
            grouped[case, policy].append(sample)
            row = _summary(day.isoformat(), case, policy, [sample])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    if writer is not None:
        for (case, policy), samples in grouped.items():
            writer.writerow(_summary(month, case, policy, samples))
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("month", metavar="YYYY-MM")
    parser.add_argument(
        "precise_antex", help="name of the precise ANTEX catalogue in the directory"
    )
    parser.add_argument("--directory", type=Path, default=Path())
    parser.add_argument("--urls", action="store_true", help="list input URLs and exit")
    parser.add_argument(
        "--respect-health-updates",
        action="store_true",
        help="stop using a prior healthy message after a health failure",
    )
    args = parser.parse_args()
    try:
        if args.urls:
            print(*urls(args.month, args.precise_antex), sep="\n")
            return 0
        return _run(
            args.month,
            args.precise_antex,
            args.directory,
            respect_health_updates=args.respect_health_updates,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
