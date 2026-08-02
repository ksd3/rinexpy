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

from ._io import opener
from ._types import FileLike


def load_ionex(fn: FileLike) -> xr.Dataset:
    """Read an IONEX file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of an ``.inx`` / ``.i`` file.

    Returns
    -------
    xarray.Dataset
        ``time`` holds UTC map epochs as ``datetime64[ns]``. The latitude
        and east longitude coordinates are in degrees. ``tec`` is in TECU
        (``1 TECU = 1e16 electrons/m^2``). Missing epochs are never
        synthesized. When present, ``attrs["interval"]`` is the file's
        nominal interval in seconds, or zero for a variable cadence.
    """
    with opener(fn) as f:
        header = _parse_ionex_header(f)
        maps = list(_iter_tec_maps(f, header))

    times = np.array([m[0] for m in maps], dtype="datetime64[ns]")
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("IONEX TEC map epochs must be strictly increasing")
    lat = header["lat_axis"]
    lon = header["lon_axis"]
    grid = np.stack([m[1] for m in maps]) if maps else np.empty((0, lat.size, lon.size))

    ds = xr.Dataset(
        {"tec": (("time", "lat", "lon"), grid, {"units": "TECU"})},
        coords={"time": times, "lat": lat, "lon": lon},
    )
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
        elif label == "LAT1 / LAT2 / DLAT":
            hdr["lat1"], hdr["lat2"], hdr["dlat"] = _coordinates(line, 3)
        elif label == "LON1 / LON2 / DLON":
            hdr["lon1"], hdr["lon2"], hdr["dlon"] = _coordinates(line, 3)
        elif label == "MAP DIMENSION":
            hdr["MAP DIMENSION"] = int(line[:6])
        elif label == "BASE RADIUS":
            hdr["BASE RADIUS"] = float(line[:8])
    else:
        raise ValueError("missing IONEX END OF HEADER")

    if "lat1" not in hdr or "lon1" not in hdr:
        raise ValueError("IONEX header missing lat/lon axis records")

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
        epoch = datetime(year, month, day) + timedelta(days=1)
    else:
        epoch = datetime(year, month, day, hour, minute, second)
    stamp = np.datetime64(epoch, "s")
    if stamp.astype("datetime64[ns]").astype("datetime64[s]") != stamp:
        raise ValueError(f"IONEX epoch {epoch} outside datetime64[ns] range")
    return epoch


def _iter_tec_maps(f, header: dict) -> Iterator[tuple[datetime, np.ndarray]]:
    """Yield ``(time, grid)`` tuples for each ``START OF TEC MAP`` block.

    ``grid`` is a 2-D ``(n_lat, n_lon)`` float array in TECU. The
    ``EXPONENT`` from the header (or any per-map override) is applied.
    """
    n_lat = header["lat_axis"].size
    n_lon = header["lon_axis"].size
    scale = _scale(header["EXPONENT"])
    latitude = {value: i for i, value in enumerate(header["lat_axis"])}
    longitude = {value: i for i, value in enumerate(header["lon_axis"])}
    full_row = (header["lon1"], header["lon2"], header["dlon"])
    all_columns = tuple(range(n_lon))
    row_cache: dict[str, tuple[int, tuple[int, ...]]] = {}
    cur_grid: np.ndarray | None = None
    cur_time: datetime | None = None
    columns: tuple[int, ...] = ()
    rows: dict[int, tuple[int, ...]] = {}
    pos = 0
    row = 0

    for line in f:
        label = line[60:].strip()
        if label == "EXPONENT":
            # Header values remain in force until the next change.
            scale = _scale(int(line[:6]))
        elif label == "START OF TEC MAP":
            if cur_grid is not None:
                raise ValueError("missing IONEX END OF TEC MAP before next map")
            cur_grid = np.full((n_lat, n_lon), np.nan)
            cur_time = None
            columns = ()
            rows.clear()
        elif label == "END OF TEC MAP":
            if cur_grid is None or cur_time is None:
                raise ValueError("IONEX TEC map missing start or EPOCH OF CURRENT MAP")
            yield cur_time, cur_grid
            cur_grid = None
        elif label == "END OF FILE":
            break
        elif cur_grid is None or label == "COMMENT":
            continue
        elif label == "EPOCH OF CURRENT MAP":
            if cur_time is not None:
                raise ValueError("repeated EPOCH OF CURRENT MAP within an IONEX TEC map")
            cur_time = _parse_epoch(line)
        elif label == "LAT/LON1/LON2/DLON/H":
            key = line[:32]
            if key not in row_cache:
                lat, lon1, lon2, dlon, _ = _coordinates(line, 5)
                try:
                    row = latitude[lat]
                    if (lon1, lon2, dlon) == full_row:
                        columns = all_columns
                    else:
                        columns = tuple(longitude[x] for x in _build_axis(lon1, lon2, dlon))
                except KeyError as exc:
                    raise ValueError(f"IONEX row outside header grid: {key!r}") from exc
                row_cache[key] = row, columns
            row, columns = row_cache[key]
            occupied = rows.get(row, ())
            if occupied and not set(occupied).isdisjoint(columns):
                raise ValueError(f"repeated IONEX latitude row: {key!r}")
            rows[row] = occupied + columns
            pos = 0
        else:
            if not columns or pos >= len(columns) or (len(line) < 80 and not line.strip()):
                continue
            for off in range(0, 5 * min(16, len(columns) - pos), 5):
                # A sentinel, blank or malformed field still consumes
                # exactly one longitude, including at a line boundary.
                col = columns[pos]
                pos += 1
                field = line[off : off + 5]
                if "_" in field:
                    continue
                try:
                    v = int(field)
                except ValueError:
                    continue
                if v != 9999:
                    cur_grid[row, col] = v * scale
    if cur_grid is not None:
        raise ValueError("truncated IONEX file, missing END OF TEC MAP")


def _tec_grid(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expose coordinates in increasing order while retaining views of the TEC grid."""
    variables = ds.variables
    required = ("time", "lat", "lon")
    grid = variables["tec"]
    if grid.dims != required:
        if set(grid.dims) != set(required) or grid.ndim != 3:
            raise ValueError("TEC requires time, lat and lon dimensions")
        grid = grid.transpose(*required)
    values = grid.values
    time = variables["time"].values
    if time.dtype.kind != "M" or np.isnat(time).any():
        raise ValueError("IONEX time coordinates must be valid datetimes")
    times = time.astype("datetime64[ns]", copy=False).view(np.int64)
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
    if isinstance(epoch, datetime) and epoch.tzinfo is not None:
        epoch = epoch.astimezone(UTC).replace(tzinfo=None)
    stamp = epoch if isinstance(epoch, np.datetime64) else np.datetime64(epoch)
    ns = stamp.astype("datetime64[ns]")
    if stamp.dtype != ns.dtype and ns.astype(stamp.dtype) != stamp:
        return int(np.iinfo(np.int64).min)
    return int(ns.astype(np.int64))


def _bracket(axis: np.ndarray, x: int | float) -> tuple[int, int, float]:
    """Collapse exact coordinates so zero-weight neighbors cannot contaminate a node."""
    right = int(axis.searchsorted(x))
    if axis[right] == x:
        return right, right, 0.0
    left = right - 1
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


def interp_tec(
    ds: xr.Dataset,
    lat_deg: float,
    lon_deg: float,
    epoch: datetime | np.datetime64,
    *,
    max_gap_s: float | None = None,
) -> float:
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
        UTC epoch, as a datetime or numpy datetime64. Aware datetimes
        are converted to UTC. Convert GPS observation times before use.
    max_gap_s:
        Maximum gap between maps in seconds. Default to the file's
        declared positive interval, with no limit for variable or unknown
        intervals. Use positive infinity to allow all gaps.

    Returns
    -------
    float
        Vertical TEC in TECU. Outside the spatial or temporal domain,
        across a gap or when a required map cell is missing, return NaN.
        Exact grid points use only their own values.
    """
    times, lat, lon, values = _tec_grid(ds)
    limit = _gap_limit_ns(ds, max_gap_s)
    target = _utc_ns(epoch)
    if (
        not times.size
        or not lat.size
        or not lon.size
        or not times[0] <= target <= times[-1]
        or not lat[0] <= lat_deg <= lat[-1]
        or not math.isfinite(lon_deg)
    ):
        return math.nan
    before, after, weight = _bracket(times, target)
    if times[after] - times[before] > limit:
        return math.nan
    row = _bracket(lat, lat_deg)
    column = _longitude(lon, lon_deg)
    if column is None:
        return math.nan
    first = _bilinear(values[before], row, column)
    if before == after:
        return first
    second = _bilinear(values[after], row, column)
    return first * (1 - weight) + second * weight


def slant_tec(vertical_tec_tecu: float, el_deg: float) -> float:
    """Map vertical TEC to slant TEC for a satellite at elevation ``el_deg``.

    Uses the standard thin-shell mapping function with ionosphere height
    ~ 350 km (the IONEX default). Output is in TECU.

    Parameters
    ----------
    vertical_tec_tecu:
        Vertical TEC at the sub-ionospheric point.
    el_deg:
        Satellite elevation angle in degrees.

    Returns
    -------
    float
        Slant TEC in TECU.
    """
    if el_deg <= 0:
        return float("inf")
    z = np.radians(90.0 - el_deg)
    earth_radius = 6371.0
    iono_h = 350.0
    sin_zp = np.sin(z) * earth_radius / (earth_radius + iono_h)
    cos_zp = np.sqrt(1 - sin_zp**2)
    return float(vertical_tec_tecu / cos_zp)


__all__ = ["interp_tec", "load_ionex", "slant_tec"]
