"""IONEX reader and interpolation of ionosphere maps.

IONEX 1.0 Appendix A specifies a fixed-width grid. Each latitude record
is followed by up to 16 five-character values per line. The active
exponent scales integer TEC values to TECU. Missing cells occupy the
same width as observations.

https://files.igs.org/pub/data/format/ionex1.pdf
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from numbers import Real
from pathlib import Path

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from . import _native
from ._io import opener
from ._types import FileLike

_NAT_NS = int(np.iinfo(np.int64).min)


def load_ionex(
    fn: FileLike, *, include_rms: bool = False, include_height: bool = False
) -> xr.Dataset:
    """Read an IONEX file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of an ``.inx`` / ``.i`` file.
    include_rms:
        Read associated RMS maps in TECU, when present.
    include_height:
        Read associated single-layer height maps, when present.

    Returns
    -------
    xarray.Dataset
        ``time`` holds UTC map epochs as ``datetime64[ns]``. The latitude
        and east longitude coordinates are in degrees. ``tec`` is in TECU
        (``1 TECU = 1e16 electrons/m^2``). Missing epochs are never
        synthesized. When present, ``attrs["interval"]`` is the file's
        nominal interval in seconds, or zero for a variable cadence.

        Optional ``rms`` and ``height_map`` fields align with the TEC map
        epochs. Missing auxiliary maps are NaN. Height maps give the
        actual height in km relative to the product's base radius, with
        the header's HGT1 reference added to the stored offsets.

        Three-dimensional products retain the ``height`` coordinate in km.
        Their ``tec`` and ``rms`` values refer to individual layers. For
        example, select a single layer with ``ds.sel(height=350)``.
        For products reporting integrated TEC per vertical cell, sum
        using ``ds.tec.sum("height", skipna=False)`` to preserve holes.
    """
    selected = {"tec"}
    for name, include in (("rms", include_rms), ("height_map", include_height)):
        if not isinstance(include, (bool, np.bool_)):
            raise ValueError("include_rms and include_height must be Boolean")
        if include:
            selected.add(name)
    maps: dict[str, dict[datetime, np.ndarray]] = {name: {} for name in selected}
    with opener(fn) as f:
        header = _parse_ionex_header(f)
        for name, epoch, values in _iter_maps(f, header, selected):
            if epoch in maps[name]:
                raise ValueError(f"duplicate IONEX {name} map at {epoch}")
            maps[name][epoch] = values

    epochs = list(maps["tec"])
    times = np.array(epochs, dtype="datetime64[ns]")
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("IONEX TEC map epochs must be strictly increasing")
    lat = header["lat_axis"]
    lon = header["lon_axis"]
    coords = {"time": times, "lat": lat, "lon": lon}
    dims: tuple[str, ...] = ("time", "lat", "lon")
    if "height_axis" in header:
        coords["height"] = header["height_axis"]
        dims = ("time", "height", "lat", "lon")
    shape = tuple(coords[axis].size for axis in dims)
    grid = np.stack(list(maps.pop("tec").values())) if epochs else np.empty(shape)
    ds = xr.Dataset({"tec": (dims, grid, {"units": "TECU"})}, coords=coords)
    if "height" in coords:
        ds.height.attrs["units"] = "km"
        ds.attrs["height_step_km"] = header["dhgt"]
    elif "hgt1" in header:
        ds.attrs["height_km"] = header["hgt1"]
    for name in ("rms", "height_map"):
        if not maps.get(name):
            continue
        auxiliary = maps[name]
        if auxiliary.keys() - set(epochs):
            raise ValueError(f"IONEX {name} map has no corresponding TEC epoch")
        axes = ("time", "lat", "lon") if name == "height_map" else dims
        aligned = np.full(tuple(coords[axis].size for axis in axes), np.nan)
        for i, epoch in enumerate(epochs):
            if epoch in auxiliary:
                aligned[i] = auxiliary[epoch]
        if name == "height_map":
            if "hgt1" not in header:
                raise ValueError("IONEX height maps require an HGT1 reference")
            aligned += header["hgt1"]
        ds[name] = (axes, aligned, {"units": "km" if name == "height_map" else "TECU"})
    ds.lat.attrs["units"] = "degrees_north"
    ds.lon.attrs["units"] = "degrees_east"
    ds.attrs["time_system"] = "UTC"
    for k in ("EXPONENT", "BASE RADIUS", "MAP DIMENSION", "interval"):
        if k in header:
            ds.attrs[k] = header[k]
    if isinstance(fn, Path):
        ds.attrs["filename"] = fn.name
    return ds


def _parse_ionex_header(f) -> dict:
    """Read up to ``END OF HEADER``; return the lat/lon axes and metadata."""
    hdr: dict = {}
    for line in f:
        label = line[60:].strip()
        if label == "END OF HEADER":
            break
        if label == "EPOCH OF FIRST MAP":
            hdr["epoch_first"] = _parse_epoch(line)
        elif label == "EPOCH OF LAST MAP":
            hdr["epoch_last"] = _parse_epoch(line)
        elif label == "INTERVAL":
            hdr["interval"] = int(line[:6])
            if hdr["interval"] < 0:
                raise ValueError("IONEX interval must be nonnegative")
        elif label == "# OF MAPS IN FILE":
            hdr["n_maps"] = int(line[:6])
        elif label == "EXPONENT":
            hdr["EXPONENT"] = int(line[:6])
        elif label == "HGT1 / HGT2 / DHGT":
            hdr["hgt1"], hdr["hgt2"], hdr["dhgt"] = _coordinates(line, 3)
        elif label == "LAT1 / LAT2 / DLAT":
            hdr["lat1"], hdr["lat2"], hdr["dlat"] = _coordinates(line, 3)
        elif label == "LON1 / LON2 / DLON":
            hdr["lon1"], hdr["lon2"], hdr["dlon"] = _coordinates(line, 3)
        elif label == "MAP DIMENSION":
            hdr["MAP DIMENSION"] = int(line[:6])
        elif label == "BASE RADIUS":
            hdr["BASE RADIUS"] = float(line[:8])
            if not math.isfinite(hdr["BASE RADIUS"]) or hdr["BASE RADIUS"] <= 0:
                raise ValueError("IONEX BASE RADIUS must be positive and finite")
    else:
        raise ValueError("missing IONEX END OF HEADER")

    if "lat1" not in hdr or "lon1" not in hdr:
        raise ValueError("IONEX header missing lat/lon axis records")

    if hdr.get("MAP DIMENSION", 2) not in (2, 3):
        raise ValueError("IONEX MAP DIMENSION must be 2 or 3")
    if hdr.get("MAP DIMENSION") == 3:
        if "hgt1" not in hdr:
            raise ValueError("three-dimensional IONEX maps require a height grid")
        hdr["height_axis"] = _build_axis(hdr["hgt1"], hdr["hgt2"], hdr["dhgt"])
    elif "hgt1" in hdr and hdr["hgt1"] != hdr["hgt2"]:
        raise ValueError("single-layer IONEX maps require equal HGT1 and HGT2")
    hdr["lat_axis"] = _build_axis(hdr["lat1"], hdr["lat2"], hdr["dlat"])
    hdr["lon_axis"] = _build_axis(hdr["lon1"], hdr["lon2"], hdr["dlon"])
    hdr.setdefault("EXPONENT", -1)
    return hdr


def _coordinates(line: str, count: int) -> tuple[float, ...]:
    """Parse 2X,nF6.1, including adjacent signed values such as 87.5-180.0."""
    try:
        values = tuple(float(line[i : i + 6]) for i in range(2, 2 + 6 * count, 6))
    except ValueError:
        # Some producers omit the leading 2X and separate all fields.
        values = tuple(map(float, line[:60].split()))
    if len(values) != count or not all(map(math.isfinite, values)):
        raise ValueError(f"invalid IONEX coordinates in {line[:60].strip()!r}")
    return values


def _build_axis(start: float, stop: float, step: float) -> np.ndarray:
    """Inclusive evenly-spaced axis from ``start`` to ``stop`` with ``step``.

    Handles the IONEX convention where ``lat1=87.5, lat2=-87.5, dlat=-2.5``
    yields a descending axis.
    """
    if start == stop:
        return np.array([start])
    count = (stop - start) / step if step else 0
    if not math.isfinite(count) or round(count) < 1 or abs(count - round(count)) > 1e-8:
        raise ValueError(f"inconsistent IONEX grid from {start} to {stop} by {step}")
    # Keep decimal grid coordinates equal to their fixed-width labels.
    return np.linspace(start, stop, round(count) + 1).round(9)


def _scale(exponent: int) -> float:
    if not -323 <= exponent <= 303:
        raise ValueError(f"IONEX exponent {exponent} exceeds floating-point range")
    return 10.0**exponent


def _parse_epoch(line: str) -> datetime:
    """Parse an IONEX epoch line (``yyyy mm dd hh mm ss`` in the first 36 cols)."""
    year, month, day, hour, minute, second = (int(line[i : i + 6]) for i in range(0, 36, 6))
    if (hour, minute, second) == (24, 0, 0):
        try:
            epoch = datetime(year, month, day) + timedelta(days=1)
        except OverflowError as exc:
            raise ValueError("IONEX epoch outside datetime64[ns] range") from exc
    else:
        epoch = datetime(year, month, day, hour, minute, second)
    if _utc_ns(epoch) == _NAT_NS:
        raise ValueError(f"IONEX epoch {epoch} outside datetime64[ns] range")
    return epoch


# Each I5 position contributes its digit times the corresponding power of
# ten. A non-digit larger than the largest other four places in magnitude
# leaves a negative total, directing the field to the general parser.
_I5 = np.full((5, 256), -100_000, dtype=np.int32)
_I5[:, ord(" ")] = 0
_I5[:, ord("0") : ord("9") + 1] = np.arange(10) * np.array([10000, 1000, 100, 10, 1])[:, None]


def _map_values(records: list[str]) -> np.ndarray:
    """Convert one map's fixed-width records without splitting on whitespace."""
    raw = "".join(records).encode("ascii", "replace")
    cells = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 5)
    values = _I5[0, cells[:, 0]]
    unusual = cells[:, -1] == 32
    for j in (1, 2, 3, 4):
        values += _I5[j, cells[:, j]]
        # Only leading blanks belong to ordinary right-aligned fields.
        unusual |= (cells[:, j] == 32) & (cells[:, j - 1] != 32)
    unusual |= values < 0
    if unusual.any():
        # Preserve signed numbers, blanks and malformed cells in place.
        for i in np.flatnonzero(unusual).tolist():
            field = raw[5 * i : 5 * i + 5]
            try:
                values[i] = int(field) if b"_" not in field else 9999
            except ValueError:
                values[i] = 9999
    result = values.astype(float)
    result[values == 9999] = np.nan
    return result


def _assemble_map(
    records: list[str],
    layout: list[tuple[int, tuple[int, ...], float]],
    n_lat: int,
    all_columns: tuple[int, ...],
) -> np.ndarray:
    """Reshape regular grids directly and scatter partial rows by their coordinates."""
    values = _map_values(records)
    shape = n_lat, len(all_columns)
    if len(layout) == n_lat and all(
        row == i and columns is all_columns and scale == layout[0][2]
        for i, (row, columns, scale) in enumerate(layout)
    ):
        values *= layout[0][2]
        return values.reshape(shape)
    grid = np.full(shape, np.nan)
    offset = 0
    for row, columns, scale in layout:
        end = offset + len(columns)
        grid[row, columns] = values[offset:end] * scale
        offset = end
    return grid


_START_MAP = {
    "START OF TEC MAP": "tec",
    "START OF RMS MAP": "rms",
    "START OF HEIGHT MAP": "height_map",
}
_END_MAP = {key.replace("START", "END"): value for key, value in _START_MAP.items()}


def _iter_maps(f, header: dict, selected: set[str]) -> Iterator[tuple[str, datetime, np.ndarray]]:
    """Read TEC and associated maps in either type-major or time-major order."""
    n_lat = header["lat_axis"].size
    n_lon = header["lon_axis"].size
    scale = _scale(header["EXPONENT"])
    latitude = {value: i for i, value in enumerate(header["lat_axis"])}
    longitude = {value: i for i, value in enumerate(header["lon_axis"])}
    height = {value: i for i, value in enumerate(header.get("height_axis", ()))}
    full_row = (header["lon1"], header["lon2"], header["dlon"])
    all_columns = tuple(range(n_lon))
    row_cache: dict[tuple[bool, str], tuple[int, tuple[int, ...]]] = {}
    records: list[str] | None = None
    layout: list[tuple[int, tuple[int, ...], float]] = []
    rows: dict[int, tuple[int, ...]] = {}
    epochs: dict[int, datetime] = {}
    kind: str | None = None
    number: int | None = None
    current: datetime | None = None
    layered = False
    remaining = 0

    for line in f:
        label = line[60:].strip()
        if label == "EXPONENT":
            # Header values remain in force until the next change.
            scale = _scale(int(line[:6]))
            if records is not None and remaining:
                row, columns, prior = layout.pop()
                if len(columns) > remaining:
                    layout.append((row, columns[:-remaining], prior))
                layout.append((row, columns[-remaining:], scale))
        elif label in _START_MAP:
            if kind is not None:
                raise ValueError(f"missing end of IONEX {kind} map before next map")
            kind = _START_MAP[label]
            number = int(line[:6]) if line[:6].strip() else None
            current = None
            records = [] if kind in selected else None
            layered = bool(height) and kind != "height_map"
            remaining = 0
            layout.clear()
            rows.clear()
        elif label in _END_MAP:
            if kind is None or _END_MAP[label] != kind:
                raise ValueError(f"unmatched IONEX {label}")
            if number is not None and line[:6].strip() and int(line[:6]) != number:
                raise ValueError(f"mismatched IONEX {kind} map number")
            if records is not None:
                # A given map number only needs an epoch at its first
                # occurrence. RMS or height may come before or after TEC.
                if current is None and number is not None:
                    current = epochs.get(number)
                if current is None:
                    raise ValueError(f"IONEX {kind} map missing EPOCH OF CURRENT MAP")
                if remaining:
                    records.append(" " * (5 * remaining))
                n_rows = n_lat * len(height) if layered else n_lat
                grid = _assemble_map(records, layout, n_rows, all_columns)
                if layered:
                    grid = grid.reshape(len(height), n_lat, n_lon)
                yield kind, current, grid
            kind, records = None, None
        elif label == "END OF FILE":
            break
        elif label == "EPOCH OF CURRENT MAP" and kind is not None:
            if current is not None:
                raise ValueError(f"repeated EPOCH OF CURRENT MAP within an IONEX {kind} map")
            current = _parse_epoch(line)
            if number is not None:
                if number in epochs and epochs[number] != current:
                    raise ValueError(f"conflicting IONEX epochs for map {number}")
                epochs[number] = current
        elif records is None or label == "COMMENT":
            continue
        elif label == "LAT/LON1/LON2/DLON/H":
            if remaining:
                records.append(" " * (5 * remaining))
            key = layered, line[:32]
            if key not in row_cache:
                lat, lon1, lon2, dlon, h = _coordinates(line, 5)
                try:
                    row = latitude[lat]
                    if layered:
                        row += height[h] * n_lat
                    if (lon1, lon2, dlon) == full_row:
                        columns = all_columns
                    else:
                        columns = tuple(longitude[x] for x in _build_axis(lon1, lon2, dlon))
                except KeyError as exc:
                    raise ValueError(f"IONEX row outside header grid: {line[:32]!r}") from exc
                row_cache[key] = row, columns
            row, columns = row_cache[key]
            occupied = rows.get(row, ())
            if occupied and not set(occupied).isdisjoint(columns):
                raise ValueError(f"repeated IONEX latitude row: {line[:32]!r}")
            rows[row] = occupied + columns
            layout.append((row, columns, scale))
            remaining = len(columns)
        elif remaining and (len(line) >= 80 or line.strip()):
            width = min(remaining, 16) * 5
            records.append(line[:width].rstrip("\r\n").ljust(width))
            remaining -= width // 5
    if kind is not None:
        raise ValueError(f"truncated IONEX file, missing end of {kind} map")


def _tec_grid(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expose coordinates in increasing order while retaining views of the TEC grid."""
    variables = ds.variables
    required = ("time", "lat", "lon")
    grid = variables["tec"]
    if grid.dims != required:
        if "height" in grid.dims:
            raise ValueError("select a layer with ds.sel(height=...) or integrate the TEC layers")
        if set(grid.dims) != set(required) or grid.ndim != 3:
            raise ValueError("TEC requires time, lat and lon dimensions")
        grid = grid.transpose(*required)
    values = grid.values
    time = variables["time"].values
    if time.dtype.kind != "M":
        raise ValueError("IONEX time coordinates must be valid datetimes")
    # A lower-resolution coordinate can represent epochs well outside
    # the nanosecond range. Reject them before a cast can wrap centuries.
    times = _query_times(time)
    if (times == _NAT_NS).any():
        raise ValueError("IONEX time coordinates must be valid datetime64[ns] values")
    lat = np.asarray(variables["lat"].values, dtype=float)
    lon = np.asarray(variables["lon"].values, dtype=float)
    if len(times) > 1 and times[0] > times[-1]:
        times, values = times[::-1], values[::-1]
    if len(lat) > 1 and lat[0] > lat[-1]:
        lat, values = lat[::-1], values[:, ::-1]
    if len(lon) > 1 and lon[0] > lon[-1]:
        lon, values = lon[::-1], values[:, :, ::-1]
    for name, axis in zip(required, (times, lat, lon), strict=True):
        if (
            axis.ndim != 1
            or (axis.size and not (math.isfinite(axis[0]) and math.isfinite(axis[-1])))
            or (axis.size > 1 and not (axis[1:] > axis[:-1]).all())
        ):
            raise ValueError(f"IONEX {name} coordinates must be finite and strictly monotonic")
    return times, lat, lon, values


def _gap_limit_ns(ds: xr.Dataset, max_gap_s: float | None) -> float:
    if max_gap_s is None:
        interval = ds.attrs.get("interval", 0)
        return float(interval) * 1e9 if interval > 0 else math.inf
    if isinstance(max_gap_s, bool) or not isinstance(max_gap_s, Real) or not max_gap_s > 0:
        raise ValueError("max_gap_s must be positive")
    return float(max_gap_s) * 1e9


def _utc_ns(epoch: datetime | np.datetime64) -> int:
    """Preserve exact numpy timestamps and avoid implicit local timezone conversion."""
    if isinstance(epoch, datetime):
        if epoch.tzinfo is not None:
            epoch = epoch.astimezone(UTC).replace(tzinfo=None)
        # pandas.Timestamp and NaT are datetime subclasses. Going through
        # the Python datetime constructor loses the last three digits.
        convert = getattr(epoch, "to_datetime64", None)
        if convert is not None:
            epoch = convert()
    stamp = epoch if isinstance(epoch, np.datetime64) else np.datetime64(epoch)
    try:
        ns = stamp.astype("datetime64[ns]")
        if stamp.dtype != ns.dtype and ns.astype(stamp.dtype) != stamp:
            return _NAT_NS
    except OverflowError:
        return _NAT_NS
    return int(ns.astype(np.int64))


def _bracket(axis: np.ndarray, x: int | float) -> tuple[int, int, float]:
    """Collapse exact coordinates so zero-weight neighbors cannot contaminate a node."""
    right = int(axis.searchsorted(x))
    if axis[right] == x:
        return right, right, 0.0
    left = right - 1
    if axis.dtype == np.int64:
        # Subtract as Python integers before converting to float. A pair
        # of valid nanosecond times can span more than 2**63 - 1 ns.
        lo, hi = int(axis[left]), int(axis[right])
        return left, right, (x - lo) / (hi - lo)
    return left, right, float((x - axis[left]) / (axis[right] - axis[left]))


def _global_seam(lon: np.ndarray) -> bool:
    """Does the last regular longitude cell end at an implicit wraparound node?"""
    if lon.size < 2:
        return False
    step = 360.0 / lon.size
    return abs(lon[-1] - lon[0] + step - 360) < 1e-8 and bool(
        (np.abs(np.diff(lon) - step) < 1e-8).all()
    )


def _longitude(lon: np.ndarray, x: float) -> tuple[int, int, float] | None:
    if not lon[0] <= x <= lon[-1]:
        # Retain an explicitly supplied final node. Map other longitudes
        # to their east-positive equivalent, including 0..360 products.
        x = float((x - lon[0]) % 360 + lon[0])
    if x <= lon[-1]:
        return _bracket(lon, x)
    if _global_seam(lon):
        return len(lon) - 1, 0, float((x - lon[-1]) / (lon[0] + 360 - lon[-1]))
    return None


def _bilinear(
    values: np.ndarray, row: tuple[int, int, float], column: tuple[int, int, float]
) -> float:
    y0, y1, wy = row
    x0, x1, wx = column
    first = float(values[y0, x0])
    if x0 != x1:
        first = first * (1 - wx) + float(values[y0, x1]) * wx
    if y0 == y1:
        return first
    second = float(values[y1, x0])
    if x0 != x1:
        second = second * (1 - wx) + float(values[y1, x1]) * wx
    return first * (1 - wy) + second * wy


def _query_times(epoch: datetime | np.datetime64 | ArrayLike) -> np.ndarray:
    """Convert once per supplied epoch, before broadcasting to all stations or pixels."""
    stamps = np.asarray(epoch)
    if stamps.dtype.kind == "M":
        if isinstance(epoch, (tuple, list)):
            # Promotion of mixed units can already have wrapped inside
            # np.asarray. Check each original time before combining.
            return np.asarray([_query_times(value) for value in epoch])
        try:
            ns = stamps.astype("datetime64[ns]", copy=False)
            if stamps.dtype != ns.dtype:
                ns[ns.astype(stamps.dtype) != stamps] = np.datetime64("NaT", "ns")
            return ns.view(np.int64)
        except OverflowError:
            # A bad element must not invalidate neighboring query times.
            # Some NumPy releases raise on conversion instead of wrapping.
            pass
    elif stamps.dtype.kind not in "OUS" and stamps.size:
        raise ValueError("epoch must contain datetimes")
    return np.fromiter(
        (_utc_ns(t) for t in stamps.flat), dtype=np.int64, count=stamps.size
    ).reshape(stamps.shape)


def _brackets(
    axis: np.ndarray, points: np.ndarray, *, seam: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return indices and upper weights. Invalid points have NaN weights."""
    valid = (points >= axis[0]) & (points <= (axis[0] + 360 if seam else axis[-1]))
    if not valid.all():
        points = np.where(valid, points, axis[0])
    right = axis.searchsorted(points)
    left = right - 1
    if seam:
        right[right == len(axis)] = 0
    exact = points == axis[right]
    left[exact] = right[exact]
    if axis.dtype == np.int64:
        # Ordered nanosecond differences remain exact across the signed
        # boundary when evaluated modulo 2**64.
        points = points.view(np.uint64)
        axis = axis.view(np.uint64)
    span = axis[right] - axis[left]
    if seam:
        span[right < left] += 360
    weights = np.zeros(points.size)
    np.divide(points - axis[left], span, out=weights, where=~exact)
    weights[~valid] = np.nan
    return left, right, weights


def _longitudes(
    lon: np.ndarray, x: np.ndarray, seam: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outside = (x < lon[0]) | (x > lon[-1])
    if outside.any():
        with np.errstate(invalid="ignore"):
            x = np.where(outside, (x - lon[0]) % 360 + lon[0], x)
    return _brackets(lon, x, seam=seam)


def _bilinear_batch(
    grid: np.ndarray,
    index: np.ndarray,
    rows: tuple[np.ndarray, np.ndarray, np.ndarray],
    columns: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    y0, y1, wy = rows
    x0, x1, wx = columns
    first = grid[index, y0, x0]
    blend_x = wx.any()
    if blend_x:
        first = first * (1 - wx) + grid[index, y0, x1] * wx
    if not wy.any():
        return first
    second = grid[index, y1, x0]
    if blend_x:
        second = second * (1 - wx) + grid[index, y1, x1] * wx
    return first * (1 - wy) + second * wy


_NS_PER_DEGREE = 86400e9 / 360  # Mean solar rotation in IONEX equation 3.
_SITE_CELLS = 65_536


def _interp_sites(
    times: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    values: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    shape: tuple[int, ...],
    limit: float,
    seam: bool,
    native: bool,
) -> np.ndarray:
    """Sample each map once per fixed site, then interpolate along time."""
    y, x = np.broadcast_arrays(y, x)
    maps = np.arange(times.size)[:, None]

    def samples(sites: slice) -> np.ndarray:
        rows = _brackets(lat, y.flat[sites])
        columns = _longitudes(lon, x.flat[sites], seam)
        return np.ascontiguousarray(_bilinear_batch(values, maps, rows, columns), dtype=float)

    # Tile both axes. Neither the table of map samples nor the temporary
    # arrays for weighted sums need to span an entire station-day.
    width = min(16_384, _SITE_CELLS // times.size)
    kernel = _native.interpolate_ionex_sites
    if native and kernel is not None and y.size <= width and t.flags.c_contiguous:
        # A single table allows the kernel to write the final matrix in
        # one pass without a second output-sized allocation.
        out = kernel(times, samples(slice(None)), t.reshape(-1), limit)
    else:
        out = np.empty((t.size, y.size))
        stamps = t.reshape(-1) if t.flags.c_contiguous else t.flat
        ticks = times.view(np.uint64)
        for i in range(0, y.size, width):
            sites = slice(i, i + width)
            table = samples(sites)
            height = min(16_384, _SITE_CELLS // table.shape[1])
            scratch = np.empty((min(height, t.size), table.shape[1]))
            for j in range(0, t.size, height):
                epochs = slice(j, j + height)
                before, after, weight = _brackets(times, stamps[epochs])
                if math.isfinite(limit):
                    weight[ticks[after] - ticks[before] > limit] = np.nan
                target = out[epochs, sites]
                # _brackets returns in-bounds indices even for missing queries.
                # The non-raising take mode can write straight to our buffers.
                np.take(table, before, axis=0, out=target, mode="clip")
                if weight.any():
                    target *= (1 - weight)[:, None]
                    second = scratch[: weight.size]
                    np.take(table, after, axis=0, out=second, mode="clip")
                    second *= weight[:, None]
                    target += second

    # Time axes may precede, follow or lie between the spatial axes.
    # Restore their original positions with a view of the matrix.
    time_shape = (1,) * (len(shape) - t.ndim) + t.shape
    order = sorted(range(len(shape)), key=lambda i: time_shape[i] == 1)
    return out.reshape(tuple(shape[i] for i in order)).transpose(np.argsort(order))


def _interp_batch(
    times: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    values: np.ndarray,
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    epoch: datetime | np.datetime64 | ArrayLike,
    limit: float,
    rotate: bool,
) -> float | np.ndarray:
    """Broadcast lazily and keep temporary arrays bounded even for full-day grids."""
    y = np.asarray(lat_deg, dtype=float)
    x = np.asarray(lon_deg, dtype=float)
    t = _query_times(epoch)
    shape = np.broadcast_shapes(y.shape, x.shape, t.shape)
    if not times.size or not lat.size or not lon.size:
        return np.full(shape, np.nan) if shape else math.nan
    seam = _global_seam(lon)
    native = (
        _native.have_interpolate_ionex()
        and values.dtype == np.float64
        and all(a.flags.aligned for a in (times, lat, lon, values, y, x, t))
    )
    # A product of independent time and spatial axes permits reuse.
    # Rotating maps depend on query time even at a fixed station. Keep
    # paired tracks and small queries on the direct interpolation path.
    if (
        not rotate
        and 1 < times.size <= _SITE_CELLS
        and t.size >= 2 * times.size
        and math.prod(shape) >= (16_384 if native else 1024)
        and t.size * math.prod(np.broadcast_shapes(y.shape, x.shape)) == math.prod(shape)
    ):
        return _interp_sites(times, lat, lon, values, y, x, t, shape, limit, seam, native)
    output = np.empty(shape)
    with np.nditer(
        [y, x, t, output],
        flags=["external_loop", "zerosize_ok", "buffered"],
        op_flags=[["readonly"], ["readonly"], ["readonly"], ["writeonly"]],
        buffersize=16_384,
    ) as iterator:
        for latitude, longitude, stamps, out in iterator:
            if native:
                out[:] = _native.interpolate_ionex(
                    times, lat, lon, values, stamps, latitude, longitude, limit, seam, rotate
                )
                continue
            before, after, wt = _brackets(times, stamps)
            rows = _brackets(lat, latitude)
            if rotate and wt.any():
                # Only interior epochs have a nonzero shift. Substitute
                # a valid epoch before differencing to avoid NaT overflow.
                query = np.where(np.isfinite(wt), stamps, times[before])
                ticks = times.view(np.uint64)
                query = query.view(np.uint64)
                x0 = longitude + (query - ticks[before]) / _NS_PER_DEGREE
                x1 = longitude - (ticks[after] - query) / _NS_PER_DEGREE
                columns = _longitudes(lon, x0, seam)
                next_columns = _longitudes(lon, x1, seam)
            else:
                columns = next_columns = _longitudes(lon, longitude, seam)
            first = _bilinear_batch(values, before, rows, columns)
            if wt.any():
                second = _bilinear_batch(values, after, rows, next_columns)
                out[:] = first * (1 - wt) + second * wt
                if math.isfinite(limit):
                    ticks = times.view(np.uint64)
                    out[ticks[after] - ticks[before] > limit] = np.nan
            else:
                out[:] = first
    return output if shape else float(output)


def interp_tec(
    ds: xr.Dataset,
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    epoch: datetime | np.datetime64 | ArrayLike,
    *,
    max_gap_s: float | None = None,
    rotate: bool = False,
) -> float | np.ndarray:
    """Bilinear spatial and linear temporal interpolation of vertical TEC.

    Parameters
    ----------
    ds:
        IONEX maps from :func:`load_ionex`.
    lat_deg, lon_deg:
        Geocentric latitude and east longitude of the ionospheric
        pierce point in degrees. Equivalent longitudes are accepted.
        Regular global grids interpolate across the antimeridian even
        when the last longitude stops one step short of a full circle.
    epoch:
        UTC epoch or array of epochs, as datetime or numpy datetime64.
        Aware datetimes are converted to UTC. Convert GPS observation
        times before use.
    max_gap_s:
        Maximum gap between maps in seconds. Default to the file's
        declared positive interval, with no limit for variable or unknown
        intervals. Use positive infinity to allow all gaps.
    rotate:
        Use rotated interpolation as in equation 3 of IONEX 1.0.
        Evaluate each bracketing map at longitude shifted east by
        15 degrees per hour from that map's epoch to the query epoch.
        This approximates motion with the Sun. Both shifted positions
        must be covered. The default uses fixed longitude (equation 2).

    Returns
    -------
    float or ndarray
        Vertical TEC in TECU. Outside the spatial or temporal domain,
        across a gap or when a required map cell is missing, return NaN.
        Exact grid points use only their own values. Array inputs follow
        NumPy broadcasting and return an array of the broadcast shape.

    Examples
    --------
    Query station positions for every epoch using one call. Supplying
    independent time and spatial axes lets long fixed-site series reuse
    the spatial interpolation of each map.

    >>> interp_tec(ds, station_lats, station_lons, epochs[:, None])  # doctest: +SKIP
    """
    if not isinstance(rotate, (bool, np.bool_)):
        raise ValueError("rotate must be a Boolean")
    times, lat, lon, values = _tec_grid(ds)
    limit = _gap_limit_ns(ds, max_gap_s)
    if not (
        isinstance(lat_deg, Real)
        and isinstance(lon_deg, Real)
        and isinstance(epoch, (datetime, np.datetime64))
    ):
        return _interp_batch(times, lat, lon, values, lat_deg, lon_deg, epoch, limit, rotate)
    target = _utc_ns(epoch)
    latitude, longitude = float(lat_deg), float(lon_deg)
    if (
        not times.size
        or not lat.size
        or not lon.size
        or not times[0] <= target <= times[-1]
        or not lat[0] <= latitude <= lat[-1]
        or not math.isfinite(longitude)
    ):
        return math.nan
    before, after, weight = _bracket(times, target)
    start, stop = int(times[before]), int(times[after])
    if stop - start > limit:
        return math.nan
    row = _bracket(lat, latitude)
    if rotate and before != after:
        column = _longitude(lon, longitude + (target - start) / _NS_PER_DEGREE)
        next_column = _longitude(lon, longitude + (target - stop) / _NS_PER_DEGREE)
    else:
        column = next_column = _longitude(lon, longitude)
    if column is None or next_column is None:
        return math.nan
    first = _bilinear(values[before], row, column)
    if before == after:
        return first
    second = _bilinear(values[after], row, next_column)
    return first * (1 - weight) + second * weight


def _radius_ratio(height_km: float, earth_radius_km: float, station_height_km: float) -> float:
    """Receiver radius divided by ionospheric shell radius."""
    for name, value in (
        ("height_km", height_km),
        ("earth_radius_km", earth_radius_km),
        ("station_height_km", station_height_km),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    earth_radius_km = float(earth_radius_km)
    station_height_km = float(station_height_km)
    height_km = float(height_km)
    if earth_radius_km <= 0 or height_km <= 0:
        raise ValueError("earth_radius_km and height_km must be positive")
    ratio = (earth_radius_km + station_height_km) / (earth_radius_km + height_km)
    if not 0 < ratio < 1:
        raise ValueError("station_height_km must place the receiver inside the shell")
    return ratio


def _pierce_angles(
    latitude: np.ndarray, longitude: np.ndarray, visible: np.ndarray
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Mask invalid paths and normalize east longitude to [-180, 180)."""
    lat = np.where(visible, latitude, np.nan)
    canonical = (longitude >= -180) & (longitude < 180)
    wrapped = np.where(canonical, longitude, (longitude + 180) % 360 - 180)
    lon = np.where(visible, wrapped, np.nan)
    if lat.ndim == 0:
        return float(lat), float(lon)
    return lat, lon


def pierce_point(
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    az_deg: ArrayLike,
    el_deg: ArrayLike,
    *,
    height_km: float = 350.0,
    earth_radius_km: float = 6371.0,
    station_height_km: float = 0.0,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Intersect the satellite direction with a spherical ionospheric shell.

    Parameters
    ----------
    lat_deg, lon_deg:
        Geocentric latitude and east longitude of the receiver, in degrees.
    az_deg, el_deg:
        Azimuth clockwise from north and elevation above the local
        spherical horizon in degrees.
    height_km, earth_radius_km, station_height_km:
        Shell height and station height above the same spherical Earth.
        Defaults are a 350 km shell and a station on a 6371 km sphere.
        Check the map model. For example, CODE often reports 450 km in
        ``ds.attrs["height_km"]``.

    Returns
    -------
    tuple
        Pierce point latitude and east longitude in degrees, with longitude
        in ``[-180, 180)``. Scalar inputs give floats and array inputs follow
        NumPy broadcasting. Nonfinite angles, invalid latitudes and elevations
        outside ``(0, 90]`` give NaN.

    Notes
    -----
    Uses the spherical central angle from IGS SSR v1.00, pp. 21-22.
    For that convention specify ``earth_radius_km=6370``. The longitude
    uses both horizontal components so paths crossing a pole reach the
    opposite meridian.
    """
    ratio = _radius_ratio(height_km, earth_radius_km, station_height_km)
    lat, lon, az, el = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (lat_deg, lon_deg, az_deg, el_deg))
    )
    visible = (np.abs(lat) <= 90) & np.isfinite(lon) & np.isfinite(az) & (el > 0) & (el <= 90)
    with np.errstate(invalid="ignore"):
        phi = np.deg2rad(lat)
        bearing = np.deg2rad(az)
        zenith = np.deg2rad(90 - el)
        central = zenith - np.arcsin(ratio * np.sin(zenith))
        # Project the unit pierce-point vector onto the receiver's
        # east, north and radial directions. Rotate north/radial back
        # into the meridian plane before taking the longitude.
        horizontal = np.sin(central)
        east = horizontal * np.sin(bearing)
        north = horizontal * np.cos(bearing)
        up = np.cos(central)
        sin_lat, cos_lat = np.sin(phi), np.cos(phi)
        radial = up * cos_lat - north * sin_lat
        z = up * sin_lat + north * cos_lat
        # At zenith the receiver may lie exactly on an available node
        # beside a missing cell. Preserve that coordinate bit for bit.
        latitude = np.where(el == 90, lat, np.rad2deg(np.arctan2(z, np.hypot(radial, east))))
        longitude = lon + np.rad2deg(np.arctan2(east, radial))
        return _pierce_angles(latitude, longitude, visible)


def pierce_point_ecef(
    receiver_ecef_m: ArrayLike,
    satellite_ecef_m: ArrayLike,
    *,
    height_km: float = 350.0,
    earth_radius_km: float = 6371.0,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Find the pierce point directly from receiver and satellite positions.

    The inputs are Earth-centered, Earth-fixed Cartesian positions in
    meters, with shape ``(..., 3)``. Leading dimensions broadcast. For
    example, use one receiver of shape ``(3,)`` and satellite positions
    of shape ``(time, sv, 3)``. Convert SP3 positions from km to m first.

    The returned geocentric latitude and east longitude are in degrees.
    Longitude is in ``[-180, 180)``. A valid line of sight starts inside
    the shell above the receiver's local spherical horizon and reaches
    the shell. Other paths and missing positions yield NaN. The radius
    and shell height parameters are in km, as in :func:`pierce_point`.
    """
    _radius_ratio(height_km, earth_radius_km, 0.0)
    radius_m = 1000 * (float(earth_radius_km) + float(height_km))
    receiver = np.asarray(receiver_ecef_m, dtype=float)
    satellite = np.asarray(satellite_ecef_m, dtype=float)
    if receiver.shape[-1:] != (3,) or satellite.shape[-1:] != (3,):
        raise ValueError("ECEF positions must have a final dimension of three coordinates")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        direction = satellite - receiver
        # Solve |receiver + u * direction|² = radius². Use the positive
        # root in a form that avoids subtracting nearly equal distances.
        radial = np.einsum("...i,...i->...", receiver, direction)
        norm2 = np.einsum("...i,...i->...", direction, direction)
        delta = radius_m * radius_m - np.einsum("...i,...i->...", receiver, receiver)
        fraction = delta / (radial + np.sqrt(radial * radial + norm2 * delta))
        visible = (radial > 0) & (delta > 0) & (fraction > 0) & (fraction <= 1)
        hit = receiver + fraction[..., None] * direction
        x, y, z = np.moveaxis(hit, -1, 0)
        latitude = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
        longitude = np.rad2deg(np.arctan2(y, x))
        return _pierce_angles(latitude, longitude, visible)


def mslm_mapping(elevation_deg: ArrayLike) -> float | np.ndarray:
    """Return the CODE modified single-layer model factor for ground stations.

    Multiply vertical TEC at the pierce point by this dimensionless factor
    to obtain slant TEC along the observed ray. Divide by it for the inverse.
    Input is geodetic elevation in degrees. Values at or below the horizon,
    above 90 degrees or nonfinite yield NaN. The published fit uses zenith
    distances up to 80 degrees, so elevations below 10 degrees extrapolate.

    Bernese GNSS Software 5.2 section 13.3, equation 13.8 uses a mean
    Earth radius of 6371 km, effective height 506.7 km and zenith angle
    multiplier 0.9782. CODE computes the actual pierce point at 450 km.
    Use that separate height in :func:`pierce_point_ecef`.

    https://www.bernese.unibe.ch/docs/DOCU52.pdf#page=349
    """
    ratio = 6371.0 / (6371.0 + 506.7)
    scale = math.radians(0.9782)
    if isinstance(elevation_deg, Real):
        if not 0 < elevation_deg <= 90:
            return math.nan
        sine = ratio * math.sin((90.0 - float(elevation_deg)) * scale)
        return 1.0 / math.sqrt(1.0 - sine * sine)
    elevation = np.asarray(elevation_deg, dtype=float)
    valid = (elevation > 0) & (elevation <= 90)
    zenith = np.where(valid, 90.0 - elevation, np.nan)
    sine = ratio * np.sin(zenith * scale)
    factor = 1.0 / np.sqrt(1.0 - sine * sine)
    return float(factor) if factor.ndim == 0 else factor


def slant_tec(
    vertical_tec_tecu: ArrayLike,
    el_deg: ArrayLike,
    *,
    height_km: float = 350.0,
    earth_radius_km: float = 6371.0,
    station_height_km: float = 0.0,
) -> float | np.ndarray:
    """Map vertical TEC at a pierce point to slant TEC in TECU.

    Use the same spherical shell as :func:`pierce_point`. For receiver
    elevation ``E`` in degrees and receiver-to-shell radius ratio ``q``,
    the thin-shell mapping factor is ``1 / sqrt(1 - (q * cos(E))**2)``.
    Both heights are in kilometers relative to the specified Earth radius.

    The legacy 350 km shell and 6371 km Earth radius remain the defaults.
    Use parameters appropriate for the map product. The geometry does
    not include analysis-center-specific empirical mapping corrections.
    For CODE's modified mapping multiply VTEC by :func:`mslm_mapping`.

    Scalar inputs return a float. Arrays broadcast to a common shape.
    Elevations at or below the horizon retain the legacy infinite result.
    Nonfinite elevations or values above 90 degrees give NaN.
    """
    ratio = _radius_ratio(height_km, earth_radius_km, station_height_km)
    if isinstance(vertical_tec_tecu, Real) and isinstance(el_deg, Real):
        elevation = float(el_deg)
        if not math.isfinite(elevation) or elevation > 90:
            return math.nan
        if elevation <= 0:
            return math.inf
        sine = ratio * math.cos(math.radians(elevation))
        return float(vertical_tec_tecu) / math.sqrt(1 - sine * sine)

    vtec, el = np.broadcast_arrays(
        np.asarray(vertical_tec_tecu, dtype=float), np.asarray(el_deg, dtype=float)
    )
    with np.errstate(invalid="ignore"):
        sine = ratio * np.cos(np.deg2rad(el))
        result = np.where(el <= 0, np.inf, vtec / np.sqrt(1 - sine * sine))
        result = np.where(np.isfinite(el) & (el <= 90), result, np.nan)
    return float(result) if result.ndim == 0 else result


def ionospheric_delay(
    slant_tec_tecu: ArrayLike,
    frequency_hz: ArrayLike = 1575.42e6,
) -> float | np.ndarray:
    """Convert slant TEC to first-order code delay in meters.

    For slant content ``S`` in TECU and positive carrier frequency ``f``
    in Hz, the code delay is ``40.3e16 * S / f**2`` (ESA Navipedia,
    *Ionospheric Delay*, equations 10-13). Subtract this delay from
    a pseudorange. The corresponding carrier phase advance has opposite
    sign, so add the same quantity to carrier phase expressed in meters.
    Higher-order ionospheric terms are omitted.

    The default frequency is GPS L1. Use :func:`slant_tec` to map vertical
    TEC to the satellite path first. Both inputs follow NumPy broadcasting.
    Scalar input returns a float.
    """
    frequency = np.asarray(frequency_hz)
    if frequency.dtype.kind not in "iuf" or not (np.isfinite(frequency) & (frequency > 0)).all():
        raise ValueError("frequency_hz must be positive and finite")
    scale = 40.3e16 / np.square(frequency, dtype=float)
    delay = np.asarray(slant_tec_tecu, dtype=float) * scale
    return float(delay) if delay.ndim == 0 else delay


__all__ = [
    "interp_tec",
    "ionospheric_delay",
    "load_ionex",
    "mslm_mapping",
    "pierce_point",
    "pierce_point_ecef",
    "slant_tec",
]
