"""RINEX clock product reader and interpolation in seconds.

The satellite records in IGS files share timestamps. Receiver records can
outnumber satellites many times over. We collect their names without
parsing receiver clock values when reading satellite products.

See the RINEX Clock 3.04 format, Tables A15-A16.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import numpy as np
import xarray as xr

from ._common import fortran_float
from ._io import opener
from ._time import datetime_to_ns, normalize_tlim, observation_bounds
from ._types import FileLike, SystemSelection, TimeLimit

log = logging.getLogger(__name__)


def _clock_epoch_ns(parts: list[str]) -> int:
    # F9.6 in the standard. Some free-format records carry more digits.
    seconds, _, fraction = parts[5].partition(".")
    if fraction and (not fraction.isdigit() or len(fraction) > 9):
        raise ValueError(f"invalid CLK seconds: {parts[5]!r}")
    stamp = datetime(
        int(parts[0]),
        int(parts[1]),
        int(parts[2]),
        int(parts[3]),
        int(parts[4]),
        int(seconds),
    )
    ns = datetime_to_ns(stamp) + int(fraction.ljust(9, "0"))
    if not -(1 << 63) < ns < (1 << 63):
        raise ValueError(f"CLK time outside datetime64[ns] range: {stamp}")
    return ns


def _clock_header(stream: IO[str]) -> dict[str, Any]:
    """Read legacy and widened clock headers, leaving the stream at the data."""
    width = 60
    header: dict[str, Any] = {"rinextype": "clk"}
    for line in stream:
        if line.rstrip().endswith("END OF HEADER"):
            break
        if "RINEX VERSION / TYPE" in line[59:]:
            width = 65 if line[65:85] == "RINEX VERSION / TYPE" else 60
            header["version"] = float(line[:9])
            header["RINEX VERSION / TYPE"] = line[:width]
            continue
        label = line[width:].strip()
        if label:
            header.setdefault(label, line[:width])
        if label == "TIME SYSTEM ID":
            header["time_system"] = line[:width].strip()
    return header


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
        entire file. If records repeat, the last finite bias wins.
        Unreadable biases and timestamps outside the datetime64[ns] range
        are skipped.

    Raises
    ------
    ValueError
        If the time bounds are invalid.
    """
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    systems = set(use) if use else None
    rows: dict[int, dict[str, float]] = {}
    satellites: set[str] = set()
    stations: set[str] = set()
    with opener(fn) as f:
        header = _clock_header(f)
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
                    epoch = _clock_epoch_ns(stamp)
                    last_fields = stamp
                    in_range = bounds is None or bounds[0] <= epoch <= bounds[1]
                if not in_range or int(fields[8]) < 1:
                    continue
                value = fortran_float(fields[9].replace("d", "e"))
                if not math.isfinite(value):
                    continue
            except (OverflowError, ValueError) as e:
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


def stitch_clk(*paths: FileLike, use: SystemSelection = None, tlim: TimeLimit = None) -> xr.Dataset:
    """Join RINEX satellite clocks from consecutive or overlapping files.

    Parameters
    ----------
    *paths:
        One or more products in descending order of precedence. Use
        products from a consistent reference and analysis series.
    use, tlim:
        Filter constellations and inclusive clock times in each input,
        as in :func:`load_clk`.

    Returns
    -------
    xarray.Dataset
        Clock bias in seconds on sorted unique time and satellite axes.
        At each cell the first finite bias wins, even if a later file
        adds a different satellite at the same time. Gaps remain NaN.
        No interpolation or alignment of clock datums is performed.

    Raises
    ------
    ValueError
        For no inputs or conflicting declared time systems or analysis
        centres.
    """
    if not paths:
        raise ValueError("stitch_clk needs at least one path")
    parts = [load_clk(p, use=use, tlim=tlim) for p in paths]
    if len(parts) == 1:
        return parts[0]
    attrs: dict[str, Any] = {"rinextype": "clk"}
    for name in ("time_system", "ANALYSIS CENTER"):
        known = [part.attrs[name].strip() for part in parts if part.attrs.get(name, "").strip()]
        labels = {value.split()[0].upper() for value in known}
        if len(labels) > 1:
            raise ValueError(f"incompatible CLK {name}: {sorted(labels)}")
        if known:
            attrs[name] = known[0]
    attrs["stations"] = sorted({site for d in parts for site in d.attrs["stations"]})
    times = np.unique(np.concatenate([d.time.values for d in parts]))
    labels_sv = np.unique(np.concatenate([d.sv.values for d in parts]))
    bias = np.full((len(times), len(labels_sv)), np.nan)
    for part in reversed(parts):
        # Overlay higher-priority records last, without clearing cells
        # present only in another file at a shared epoch.
        index = np.ix_(
            np.searchsorted(times, part.time.values),
            np.searchsorted(labels_sv, part.sv.values),
        )
        values = part.bias.values
        bias[index] = np.where(np.isfinite(values), values, bias[index])
    return xr.Dataset(
        {"bias": (("time", "sv"), bias, {"units": "s"})},
        coords={"time": times, "sv": labels_sv},
        attrs=attrs,
    )


_SECONDS = {
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
}


def _bias_scale(ds: xr.Dataset) -> float:
    """Convert declared clock bias units to seconds before combining products."""
    units = str(ds["bias"].attrs.get("units", "s")).strip()
    if units not in _SECONDS:
        raise ValueError(f"unsupported clock bias units {units!r}")
    return _SECONDS[units]


def interpolate_clk(
    ds: xr.Dataset,
    sv: str,
    epoch: datetime | np.datetime64,
    *,
    max_gap: float | None = None,
) -> float:
    """Linearly interpolate one satellite's clock bias.

    Parameters
    ----------
    ds:
        Dataset from :func:`load_clk`, sorted on time. Untagged biases
        are in seconds. Also accepts ms, us, ns and ps.
    sv:
        Satellite identifier.
    epoch:
        Instant in the clock product's time system.
    max_gap:
        Largest span between bracketing samples, in seconds. Default unlimited.

    Returns
    -------
    float
        Bias in seconds or NaN outside coverage, for a missing satellite,
        or when either required sample is missing. Exact matches use only
        the measured sample. For many queries use :func:`interpolate_clocks`.

    Raises
    ------
    ValueError
        If the gap limit is negative or non-finite.
    """
    _check_max_gap(max_gap)
    scale = _bias_scale(ds)
    times = ds["time"].values
    target = np.asarray(epoch, dtype="datetime64[ns]")[()]
    if not times.size or np.isnat(target) or target < times[0] or target > times[-1]:
        return float("nan")
    try:
        j = ds.indexes["sv"].get_loc(sv)
    except KeyError:
        return float("nan")
    idx = int(np.searchsorted(times, target))
    values = ds["bias"].transpose("time", "sv").values
    if times[idx] == target:
        return float(values[idx, j] * scale)
    span = (times[idx] - times[idx - 1]) / np.timedelta64(1, "s")
    if max_gap is not None and span > max_gap:
        return float("nan")
    weight = (target - times[idx - 1]) / (times[idx] - times[idx - 1])
    return float((values[idx - 1, j] * (1 - weight) + values[idx, j] * weight) * scale)


def _check_max_gap(max_gap: float | None) -> None:
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap < 0):
        raise ValueError("max_gap must be finite and nonnegative")


def interpolate_clocks(
    ds: xr.Dataset,
    times: np.ndarray | xr.DataArray | list[datetime],
    *,
    svs: list[str] | np.ndarray | None = None,
    max_gap: float | None = None,
) -> xr.DataArray:
    """Interpolate satellite clocks on a common time grid.

    Parameters
    ----------
    ds:
        Dataset from :func:`load_clk` in strictly increasing time order.
        Untagged biases are in seconds. Also accepts ms, us, ns and ps.
    times:
        One-dimensional query epochs in the clock product's time system.
        Queries may be unsorted or repeated.
    svs:
        Requested satellite order. Missing satellites give NaN columns.
        Defaults to all satellites in the product.
    max_gap:
        Largest bracketing interval in seconds. Use zero to accept only
        measured samples. Default unlimited.

    Returns
    -------
    xarray.DataArray
        Clock bias in seconds, with dimensions ``(time, sv)``. Unavailable
        samples and out-of-range epochs are NaN. This function never
        extrapolates or fills across missing samples.

    Raises
    ------
    ValueError
        If the source time axis is invalid, labels or queries are not
        vectors, or the gap limit is negative or non-finite.
    """
    _check_max_gap(max_gap)
    scale = _bias_scale(ds)
    source = ds["time"].values.astype("datetime64[ns]", copy=False)
    query = np.asarray(times, dtype="datetime64[ns]")
    labels = ds["sv"].values if svs is None else np.asarray(svs, dtype=str)
    if query.ndim != 1 or labels.ndim != 1:
        raise ValueError("times and svs must be one-dimensional")
    if np.isnat(source).any() or (source[1:] <= source[:-1]).any():
        raise ValueError("clock epochs must be strictly increasing")

    out = np.full((query.size, labels.size), np.nan)
    if source.size and ds.sizes["sv"] and query.size and labels.size:
        columns = ds.indexes["sv"].get_indexer(labels)
        values = ds["bias"].transpose("time", "sv").values
        valid = (query >= source[0]) & (query <= source[-1])
        qi = np.flatnonzero(valid)
        right = np.searchsorted(source, query[qi])
        exact = source[right] == query[qi]
        # Taking exact samples directly avoids 0 * NaN when an adjacent
        # clock is unavailable. This is also the usual fast path for PPP.
        out[qi[exact]] = values[right[exact, None], columns]
        if not exact.all():
            qi = qi[~exact]
            right = right[~exact]
            span = source[right] - source[right - 1]
            if max_gap is not None:
                keep = span / np.timedelta64(1, "s") <= max_gap
                qi, right, span = qi[keep], right[keep], span[keep]
            w = ((query[qi] - source[right - 1]) / span)[:, None]
            out[qi] = (
                values[right[:, None] - 1, columns] * (1 - w) + values[right[:, None], columns] * w
            )
        out[:, columns < 0] = np.nan
        if scale != 1.0:
            out *= scale

    return xr.DataArray(
        out,
        dims=("time", "sv"),
        coords={"time": query, "sv": labels},
        name="bias",
        attrs={"units": "s"},
    )


__all__ = ["interpolate_clk", "interpolate_clocks", "load_clk", "stitch_clk"]
