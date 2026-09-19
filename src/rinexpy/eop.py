"""IERS Earth Orientation Parameter (EOP) C04 reader.

The IERS EOP 14 / 20 C04 series gives daily values (at 0h or 12h UTC) of:

- Polar motion ``x``, ``y`` in arcseconds.
- ``UT1 - UTC`` in seconds.
- Length of day (``LOD``) in seconds.
- Celestial pole offsets ``dX``, ``dY`` in arcseconds.

Plus per-row formal uncertainties (the suffix ``_err`` variables).

These are needed for ECEF <-> ECI transforms whenever a downstream
caller wants to position a satellite in an inertial frame (orbit
integration, ITRF realisations, etc.).

The file format is fixed-width per the spec but whitespace-tokenised
parsing is more robust to small layout drift across versions; we use
that here. Source: https://hpiers.obspm.fr/iers/eop/eopc04/
"""

from __future__ import annotations

from itertools import chain
from typing import Any

import numpy as np
import xarray as xr

from ._io import opener
from ._types import FileLike
from .gpstime import LEAP_SECONDS, _datetime_ns, _transition_ns

_LEGACY = ("x", "y", "ut1_utc", "lod", "dx", "dy")
_MODERN = ("x", "y", "ut1_utc", "dx", "dy", "x_rate", "y_rate", "lod")
_MJD_ORIGIN = np.datetime64("1858-11-17", "D")


def _c04_epochs(table: np.ndarray, modern: bool) -> np.ndarray:
    """Cross-check the printed UTC calendar against its Modified Julian Date."""
    mjd = table[:, 4 if modern else 3]
    if np.any((mjd < 15000) | (mjd > 90000)):
        raise ValueError("unexpected Modified Julian Date in EOP C04 file")
    whole = np.floor(mjd).astype("timedelta64[D]")
    dates = _MJD_ORIGIN + whole
    months = dates.astype("datetime64[M]")
    hours = table[:, 3] if modern else np.zeros(len(mjd))
    if (
        np.any(months.astype(int) // 12 + 1970 != table[:, 0])
        or np.any(months.astype(int) % 12 + 1 != table[:, 1])
        or np.any((dates - months).astype(int) + 1 != table[:, 2])
        or np.any((hours < 0) | (hours >= 24) | (hours != np.rint(hours)))
        or np.any(np.abs((mjd - np.floor(mjd)) - hours / 24) > 0.005)
    ):
        raise ValueError("EOP C04 calendar and Modified Julian Date disagree")
    result = dates + hours.astype("timedelta64[h]")
    if np.any(result[1:] <= result[:-1]):
        raise ValueError("expected strictly increasing EOP C04 times")
    return result.astype("datetime64[ns]")


def load_eop(fn: FileLike) -> xr.Dataset:
    """Read an IERS EOP C04 file in either the legacy or current layout.

    Parameters
    ----------
    fn:
        Path or text stream. Compressed files and the 12h UTC series are
        supported. The input must be in ascending time order.

    Returns
    -------
    xarray.Dataset
        UTC ``time`` plus polar motion ``x`` and ``y``, ``ut1_utc``, ``lod``,
        celestial pole offsets and matching ``_err`` uncertainties. Modern
        files also contain ``x_rate`` and ``y_rate`` in arcseconds per day.
        A header specifying dPsi and dEps selects ``dpsi`` and ``deps``
        instead of the usual ``dx`` and ``dy``.

    Raises
    ------
    ValueError
        For missing data, malformed records or conflicting UTC and MJD dates.
    """
    nutation = False
    with opener(fn) as stream:
        for line in stream:
            label = line.lstrip()
            if label[:4].isdigit() and label[4:5].isspace():
                # Once the table starts, require a consistent layout.
                # Losing a field can otherwise turn LOD into a pole offset.
                table = np.loadtxt(chain([line], stream), ndmin=2)
                break
            if "dpsi" in label.lower():
                nutation = True
        else:
            raise ValueError("no valid EOP rows in file")
    if table.shape[1] not in (16, 21) or not np.isfinite(table).all():
        raise ValueError("expected 16 or 21 finite fields per EOP C04 row")
    modern = table.shape[1] == 21
    times = _c04_epochs(table, modern)
    columns: tuple[str, ...] = _MODERN if modern else _LEGACY
    if nutation:
        columns = tuple({"dx": "dpsi", "dy": "deps"}.get(key, key) for key in columns)
    start = 5 if modern else 4
    attrs = {"rinextype": "eop", "format": "IERS EOP C04", "time_system": "UTC"}
    output = {}
    for i, key in enumerate(columns, start=start):
        unit = "s" if key in {"ut1_utc", "lod"} else "arcsec"
        if key.endswith("_rate"):
            unit = "arcsec/day"
        attrs[key + "_units"] = unit
        output[key] = ("time", table[:, i], {"units": unit})
        output[key + "_err"] = ("time", table[:, i + len(columns)], {"units": unit})
    return xr.Dataset(output, coords={"time": times}, attrs=attrs)


# The GPS table starts in 1981. Nine UTC steps precede it in the C04 era.
# Source: https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat
_EARLY_STEPS = np.array(
    ["1972-07-01", *(f"{year}-01-01" for year in range(1973, 1981))],
    dtype="datetime64[ns]",
).view(np.int64)


def _leap_count(ns: np.ndarray) -> np.ndarray:
    """Whole UTC steps since January 1972, including the boundary itself."""
    edges, _, offsets = _transition_ns(tuple(LEAP_SECONDS))
    late = offsets[np.searchsorted(edges, ns, side="right")] // 1_000_000_000
    return np.searchsorted(_EARLY_STEPS, ns, side="right") + late


def _eop_values(
    eop: xr.Dataset,
    ns: np.ndarray,
    fields: tuple[str, ...],
    max_gap: float | None = None,
) -> dict[str, Any]:
    """Bracket the time axis once for all requested EOP fields."""
    src = _datetime_ns(eop.time.values, utc=True)
    if (
        src.ndim != 1
        or not src.size
        or src[0] == np.iinfo(np.int64).min
        or np.any(src[1:] <= src[:-1])
    ):
        raise ValueError("expected valid strictly increasing EOP times")
    if np.any((ns < src[0]) | (ns > src[-1])):
        raise ValueError("epoch outside EOP range")
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("max_gap must be positive and finite")

    # Make exact knots self-contained even beside missing samples.
    right = np.searchsorted(src, ns)
    exact = src[right] == ns
    left = right - ~exact
    start, stop = src[left], src[right]
    # Subtract integers before converting to seconds. Unsigned differences
    # can also span the full datetime64[ns] range without signed overflow.
    span = np.subtract(stop, start, dtype=np.uint64, casting="unsafe") * 1e-9
    delta = np.subtract(ns, start, dtype=np.uint64, casting="unsafe") * 1e-9
    if max_gap is not None and np.any(span > max_gap):
        raise ValueError("EOP interpolation exceeds max_gap")

    # A straddling interval contains an extra physical second. This also
    # works for 12h products where the UTC step is inside the interval.
    before = _leap_count(start)
    steps = _leap_count(stop) - before
    shift = _leap_count(ns) - before
    weight = (delta + shift) / np.where(exact, 1, span + steps)
    out: dict[str, Any] = {}
    for name in fields:
        if name not in eop or eop[name].dims != ("time",):
            raise ValueError(f"expected EOP {name} along time")
        values = eop[name].values
        base = values[left]
        diff = values[right] - base
        if name == "ut1_utc":
            # Interpolate the continuous UT1-TAI difference and restore
            # the UTC offset actually in force at the query.
            result = base + weight * (diff - steps) + shift
        else:
            result = base + weight * diff
        out[name] = float(result) if ns.ndim == 0 else result
    return out


def interp_eop(eop: xr.Dataset, epoch, *, max_gap: float | None = None) -> dict[str, Any]:
    """Interpolate Earth orientation at one or more UTC epochs.

    Parameters
    ----------
    eop:
        Dataset from :func:`load_eop`, ordered by increasing UTC date.
    epoch:
        A datetime or array of UTC dates. Naive times denote UTC.
    max_gap:
        Optional largest nominal sample separation in seconds for
        interpolation. Exact samples are always retained.

    Returns
    -------
    dict
        Polar coordinates, UT1 minus UTC, length of day and pole offsets
        in arcseconds or seconds. Scalars return floats. Arrays preserve
        the query shape and order. UTC steps since 1972 are applied at
        the boundary. Earlier data use linear interpolation.

    Raises
    ------
    ValueError
        On an invalid time, an out-of-range query or an excessive gap.
    """
    try:
        ns = _datetime_ns(epoch, utc=True, allow_iso=True)
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid epoch or outside EOP time range") from exc
    pole = ("dpsi", "deps") if "dpsi" in eop else ("dx", "dy")
    return _eop_values(eop, ns, ("x", "y", "ut1_utc", "lod", *pole), max_gap)


__all__ = ["interp_eop", "load_eop"]
