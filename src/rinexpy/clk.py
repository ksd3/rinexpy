"""RINEX clock product reader and interpolation in seconds.

The satellite records in IGS files share timestamps. Receiver records can
outnumber satellites many times over. We collect their names without
parsing receiver clock values when reading satellite products.

See the RINEX Clock 3.04 format, Tables A15-A16.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np
import xarray as xr

from ._common import fortran_float
from ._io import opener
from ._time import datetime_to_ns, normalize_tlim, observation_bounds
from ._types import FileLike, SystemSelection, TimeLimit

log = logging.getLogger(__name__)


def _clock_epoch_ns(parts: list[str]) -> int:
    # F9.6 in the standard. Some free-format records carry more digits.
    if len(parts) != 6:
        raise ValueError("invalid CLK timestamp")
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


# Keep both decoding paths bounded on high-rate files and one-way streams.
_CLOCK_CHUNK_SIZE = 1 << 19


class _ClockBatch(NamedTuple):
    """Retain one timestamp per run, including unsorted or partial epochs."""

    epochs: np.ndarray
    counts: np.ndarray
    names: np.ndarray
    bias: np.ndarray


def _clock_chunks(stream: IO[str]) -> Iterator[str]:
    while text := stream.read(_CLOCK_CHUNK_SIZE):
        if not text.endswith("\n"):
            text += stream.readline()
        yield text


def _fixed_clocks(
    text: str, systems: set[str] | None, bounds: tuple[int, int] | None, stations: set[str]
) -> _ClockBatch | None:
    """Decode equal-width AS/AR/CR blocks from 2.00 to 3.04 (Table A16)."""
    # The epoch shifts by five columns with the longer station identifier.
    # Check the actual layout, since some centres use legacy data columns
    # with a newer header. Any irregular block uses the tolerant parser.
    start = 13 if text[13:17].isdigit() else 8
    width = text.find("\n") + 1
    if width < start + 52 or len(text) % width:
        raise ValueError("variable CLK line lengths")
    raw = text.encode("ascii")
    n = len(raw) // width

    def field(pos: int, size: int = 1) -> np.ndarray:
        return np.ndarray(n, f"S{size}", buffer=raw, offset=pos, strides=(width,))

    if (
        not np.all(field(width - 1) == b"\n")
        or np.count_nonzero(np.frombuffer(raw, "u1") == 10) != n
    ):
        raise ValueError("misaligned CLK rows")
    kinds = field(0, 3)
    sat = kinds == b"AS "
    if not np.all(sat | (kinds == b"AR ") | (kinds == b"CR ")):
        raise ValueError("unsupported fixed CLK record")
    if (
        not np.all(field(start - 1) == b" ")
        or not np.all(field(6, start - 6)[sat] == b" " * (start - 6))
        or not np.all(~sat | ((field(3) > b" ") & (field(4) > b" ") & (field(5) > b" ")))
    ):
        raise ValueError("nonstandard CLK satellite columns")
    count = field(start + 26, 6)
    if not np.all((count == b"  1   ") | (count == b"  2   ")):
        raise ValueError("shifted CLK fields or continuation record")
    if not np.all(field(start + 51) <= b" "):
        raise ValueError("shifted CLK bias")

    # Receiver labels describe the whole file, even under time/system filters.
    if not sat.all():
        names = field(3, start - 3)[~sat].tolist()
        stations.update(name.decode().split()[0] for name in names if name.strip())
    if systems is not None:
        system = field(3)
        sat &= np.isin(system, [s.encode() for s in systems])
    if not sat.any():
        return None

    stamps = field(start, 26)[sat]
    starts = np.r_[0, np.flatnonzero(stamps[1:] != stamps[:-1]) + 1]
    epochs = np.fromiter(
        (_clock_epoch_ns(stamp.decode().split()) for stamp in stamps[starts]),
        dtype=np.int64,
        count=starts.size,
    )
    counts = np.diff(np.append(starts, stamps.size))
    if bounds is not None:
        keep = (bounds[0] <= epochs) & (epochs <= bounds[1])
        if not keep.any():
            return None
        sat[sat] = np.repeat(keep, counts)
        epochs, counts = epochs[keep], counts[keep]

    # Postpone numeric decoding until after both filters. D exponents are
    # uncommon in precise products and need one extra pass when present.
    fields = field(start + 32, 19)[sat]
    try:
        bias = fields.astype(float)
    except ValueError:
        raw_fields = fields.tobytes().replace(b"D", b"E").replace(b"d", b"e")
        bias = np.frombuffer(raw_fields, fields.dtype).astype(float)
    if not np.isfinite(bias).all():
        raise ValueError("nonfinite CLK bias")
    return _ClockBatch(epochs, counts, field(3, 3)[sat], bias)


def _blank_bias(line: str) -> bool:
    # A damaged fixed-width record can retain the optional sigma with
    # its mandatory bias erased. Splitting alone would promote the sigma
    # to a clock correction, overwriting a valid duplicate.
    start = 13 if line[13:17].isdigit() else 8
    return (
        line[start : start + 4].isdigit()
        and line[start + 19 : start + 20] == "."
        and line[start + 29 : start + 32] == "   "
        and line[start + 32 : start + 51].isspace()
    )


def _loose_clocks(
    text: str, systems: set[str] | None, bounds: tuple[int, int] | None, stations: set[str]
) -> _ClockBatch | None:
    """Preserve free-format, malformed and mixed-width product handling."""
    epochs: list[int] = []
    counts: list[int] = []
    names: list[str] = []
    values: list[float] = []
    last_fields = None
    for line in text.splitlines():
        kind = line[:2]
        if kind in {"AR", "CR"}:
            fields = line.split(None, 2)
            if len(fields) == 3:
                stations.add(fields[1])
            continue
        if kind != "AS":
            continue
        fields = line.split(None, 10)
        if len(fields) < 10 or _blank_bias(line):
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
        if not epochs or epochs[-1] != epoch:
            epochs.append(epoch)
            counts.append(0)
        counts[-1] += 1
        names.append(name)
        values.append(value)
    if not names:
        return None
    return _ClockBatch(
        np.asarray(epochs), np.asarray(counts), np.asarray(names), np.asarray(values)
    )


def _clock_grid(batches: list[_ClockBatch]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not batches:
        return np.empty(0, "datetime64[ns]"), np.empty(0, str), np.empty((0, 0))
    times = np.unique(np.concatenate([b.epochs for b in batches]))
    labels = np.unique(np.concatenate([b.names for b in batches]))
    bias = np.full((times.size, labels.size), np.nan)
    for batch in batches:
        rows = np.repeat(np.searchsorted(times, batch.epochs), batch.counts)
        cells = rows * labels.size + np.searchsorted(labels, batch.names)
        if np.any(cells[1:] <= cells[:-1]):
            # Repeated indices in a single advanced assignment have no
            # guaranteed order. Resolve them explicitly, last valid row first.
            _, rev = np.unique(cells[::-1], return_index=True)
            keep = cells.size - 1 - rev
            bias.flat[cells[keep]] = batch.bias[keep]
        else:
            bias.flat[cells] = batch.bias
    return times.view("datetime64[ns]"), labels.astype(str), bias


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
    stations: set[str] = set()
    batches = []
    with opener(fn) as f:
        header = _clock_header(f)
        for text in _clock_chunks(f):
            try:
                batch = _fixed_clocks(text, systems, bounds, stations)
            except (OverflowError, ValueError):
                batch = _loose_clocks(text, systems, bounds, stations)
            if batch is not None:
                batches.append(batch)
    times, labels, bias = _clock_grid(batches)

    ds = xr.Dataset(
        {"bias": (("time", "sv"), bias, {"units": "s"})},
        coords={"time": times, "sv": labels},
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
