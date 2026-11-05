"""Compare published station coordinates in two same-epoch CLK products.

For a same-day comparison at two sampling rates, try CODE operations

https://www.aiub.unibe.ch/download/CODE/2024/COD0OPSFIN_20241000000_01D_05S_CLK.CLK.gz
https://www.aiub.unibe.ch/download/CODE/2024/COD0OPSFIN_20241000000_01D_30S_CLK.CLK.gz

    uv run python benchmarks/compare_clock_stations.py *05S_CLK.CLK.gz *30S_CLK.CLK.gz

For an IGS or GFZ four-character catalogue versus CODE, the products
linked in benchmarks/bench_clocks.py are for the same day. Include
--site-code to compare the first four letters case-insensitively.
A nonblank matching monument ID is required in both modes. Ambiguous
key pairs and incomplete positions are excluded. Check epochs and frames
before interpreting any differences. This compares reported coordinates
without applying a frame transformation or propagating station velocities.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import xarray as xr

from rinexpy.clk import clock_stations


def _index(table: xr.Dataset, site_code: bool) -> dict[tuple[str, str], int]:
    labels = table.station.values.tolist()
    if site_code:
        labels = [label[:4].upper() for label in labels]
    keys = list(zip(labels, table.monument.values.tolist(), strict=True))
    counts = Counter(keys)
    complete = np.isfinite(table.position.values).all(axis=1)
    return {
        key: i
        for i, key in enumerate(keys)
        if key[0] and key[1] and counts[key] == 1 and complete[i]
    }


def compare(left: xr.Dataset, right: xr.Dataset, *, site_code: bool = False) -> xr.Dataset:
    """Return left minus right differences for uniquely matched stations."""
    a = _index(left, site_code)
    b = _index(right, site_code)
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError("no unambiguous matches by station and monument")
    i = [a[k] for k in common]
    j = [b[k] for k in common]
    delta = (left.position.values[i] - right.position.values[j]) * 1000
    return xr.Dataset(
        {
            "difference": (("match", "ECEF"), delta, {"units": "mm"}),
            "distance": ("match", np.linalg.norm(delta, axis=1), {"units": "mm"}),
        },
        coords={
            "left_station": ("match", left.station.values[i]),
            "right_station": ("match", right.station.values[j]),
            "monument": ("match", left.monument.values[i]),
            "ECEF": left.ECEF,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--site-code", action="store_true")
    args = parser.parse_args()
    left, right = clock_stations(args.left), clock_stations(args.right)
    for table in left, right:
        print(
            f"{table.attrs['filename']}  {table.attrs.get('reference_frame', 'unknown frame')}"
            f"  {table.station.size} stations, {table.shared_monument.sum().item()} rows"
            " with shared identifiers"
        )
    try:
        result = compare(left, right, site_code=args.site_code)
    except ValueError as exc:
        parser.error(str(exc))
    count = result.sizes["match"]
    print(
        f"{count} pairs, {left.station.size - count} left and {right.station.size - count} right unmatched"
    )
    median, p95, maximum = np.percentile(result.distance.values, [50, 95, 100])
    worst = result.isel(match=int(np.argmax(result.distance.values)))
    print(f"3D differences in mm  median {median:.3f}, p95 {p95:.3f}, maximum {maximum:.3f}")
    print(
        f"Largest difference at {worst.left_station.item()} and {worst.right_station.item()}"
        f" ({worst.monument.item()})  ECEF {np.round(worst.difference.values, 3)} mm"
    )


if __name__ == "__main__":
    main()
