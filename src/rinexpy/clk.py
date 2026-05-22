"""RINEX clock product reader and interpolation in seconds.

The satellite records in IGS files share timestamps. Receiver records can
outnumber satellites many times over. We collect their names without
parsing receiver clock values when reading satellite products.

See the RINEX Clock 3.04 format, Tables A15-A16.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from ._common import fortran_float
from ._io import opener
from ._time import normalize_tlim
from ._types import FileLike, SystemSelection, TimeLimit

log = logging.getLogger(__name__)


def _clock_epoch(parts: list[str]) -> datetime:
    # F9.6. Parsing the fraction separately avoids rounding down by a us.
    seconds, _, fraction = parts[5].partition(".")
    return datetime(
        int(parts[0]),
        int(parts[1]),
        int(parts[2]),
        int(parts[3]),
        int(parts[4]),
        int(seconds),
        int(fraction.ljust(6, "0")),
    )


def load_clk(
    fn: FileLike,
    *,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
) -> xr.Dataset:
    """Read satellite clock biases from a RINEX clock file.

    Parameters
    ----------
    fn:
        Path or open text file. Supports the same compression as :func:`rinexpy.opener`.
    use:
        System letters to keep. All satellite systems are read by default.
    tlim:
        Inclusive time bounds in the file's time system. Accepts datetime
        objects or ISO strings.

    Returns
    -------
    xarray.Dataset
        Satellite ``bias(time, sv)`` in seconds, with missing cells as NaN.
        The ``stations`` attribute lists AR and CR receiver labels in the
        entire file. If records repeat, the last valid bias wins.

    Raises
    ------
    ValueError
        If the time bounds are invalid.
    """
    bounds = normalize_tlim(tlim)
    systems = set(use) if use else None
    rows: dict[datetime, dict[str, float]] = {}
    satellites: set[str] = set()
    stations: set[str] = set()
    header = {"rinextype": "clk"}
    with opener(fn) as f:
        # Clock 3.04 widened the header by five columns. Detect it from
        # the label, since some producers still use the previous layout.
        width = 60
        for line in f:
            if "END OF HEADER" in line:
                break
            if line[65:85] == "RINEX VERSION / TYPE":
                width = 65
            label = line[width:].strip()
            if label:
                header.setdefault(label, line[:width])

        last_fields = None
        for line in f:
            kind = line[:2]
            if kind in {"AR", "CR"}:
                fields = line.split(None, 2)
                if len(fields) == 3:
                    stations.add(fields[1])
                continue
            if kind != "AS":
                continue
            # Shifted columns occur even in final products. Whitespace
            # tokenization accepts both 4- and 9-character name layouts.
            fields = line.split(None, 10)
            if len(fields) < 10:
                continue
            name = fields[1]
            if systems is not None and name[0] not in systems:
                continue
            stamp = fields[2:8]
            try:
                if stamp != last_fields:
                    epoch = _clock_epoch(stamp)
                    last_fields = stamp
                    in_range = bounds is None or bounds[0] <= epoch <= bounds[1]
                if not in_range or int(fields[8]) < 1:
                    continue
                value = fortran_float(fields[9])
            except ValueError as e:
                log.debug("skip clk line %r: %s", line[:80], e)
                continue
            rows.setdefault(epoch, {})[name] = value
            satellites.add(name)

    times = sorted(rows)
    labels = sorted(satellites)
    columns = {sv: i for i, sv in enumerate(labels)}
    bias = np.full((len(times), len(labels)), np.nan)
    for i, epoch in enumerate(times):
        for sv, value in rows[epoch].items():
            bias[i, columns[sv]] = value

    ds = xr.Dataset(
        {"bias": (("time", "sv"), bias, {"units": "s"})},
        coords={
            "time": np.asarray(times, dtype="datetime64[ns]"),
            "sv": np.asarray(labels, dtype=str),
        },
        attrs=header,
    )
    ds.attrs["stations"] = sorted(stations)
    if isinstance(fn, (str, Path)):
        ds.attrs["filename"] = Path(fn).name
    return ds


def interpolate_clk(
    ds: xr.Dataset,
    sv: str,
    epoch: datetime,
) -> float:
    """Linearly interpolate the clock bias of one SV at an arbitrary epoch.

    Parameters
    ----------
    ds:
        Clock dataset from :func:`load_clk`.
    sv:
        Satellite label (e.g. ``"G07"``).
    epoch:
        Time at which to interpolate.

    Returns
    -------
    float
        Clock bias in seconds. Returns NaN outside the dataset's time
        range or when the requested SV is absent.

    Notes
    -----
    Linear interpolation is the IGS-recommended method for 5-minute
    clock files (the products themselves are smoother than that to
    sub-ns level). For 30-second clocks, linear is exact for nearby
    queries.
    """
    if sv not in ds.sv.values:
        return float("nan")
    target = np.datetime64(epoch, "ns")
    times = ds.time.values
    if target < times[0] or target > times[-1]:
        return float("nan")
    after = int(np.searchsorted(times, target))
    before = max(0, after - 1)
    if after >= times.size:
        after = times.size - 1
    series = ds.bias.sel(sv=sv).values
    if before == after:
        return float(series[before])
    span = (times[after] - times[before]).astype("timedelta64[ns]").astype(float)
    if span == 0:
        return float(series[before])
    w = (target - times[before]).astype("timedelta64[ns]").astype(float) / span
    return float(series[before] * (1 - w) + series[after] * w)


__all__ = ["interpolate_clk", "load_clk"]
