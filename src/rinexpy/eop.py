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

from datetime import datetime
from itertools import chain
from typing import Any

import numpy as np
import xarray as xr

from ._io import opener
from ._types import FileLike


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


def interp_eop(eop: xr.Dataset, epoch: datetime | np.datetime64) -> dict[str, Any]:
    """Linearly interpolate EOP parameters at an arbitrary epoch.

    Parameters
    ----------
    eop:
        Dataset from :func:`load_eop`.
    epoch:
        Query time (``datetime`` or ``numpy.datetime64``).

    Returns
    -------
    dict
        ``{"x": ..., "y": ..., "ut1_utc": ..., "lod": ..., "dx": ..., "dy": ...}``
        with all values in their native units (arcsec or seconds).

    Raises
    ------
    ValueError
        If ``epoch`` is outside the dataset's time range.
    """
    if isinstance(epoch, np.datetime64):
        t_ns = epoch
    else:
        # np.datetime64 warns (and drops) tzinfo. EOP / IERS data is
        # always UTC, so coerce a tz-aware datetime to its UTC-naive
        # equivalent before the cast.
        if getattr(epoch, "tzinfo", None) is not None:
            from datetime import timezone as _tz
            epoch = epoch.astimezone(_tz.utc).replace(tzinfo=None)
        t_ns = np.datetime64(epoch, "ns")
    times = eop.time.values.astype("datetime64[ns]")
    if t_ns < times[0] or t_ns > times[-1]:
        raise ValueError(
            f"epoch {t_ns} outside EOP range [{times[0]}, {times[-1]}]"
        )
    # np.interp wants float x-axis.
    t_float = t_ns.astype("int64").astype(float)
    src = times.astype("int64").astype(float)
    out: dict[str, Any] = {}
    for name in ("x", "y", "ut1_utc", "lod", "dx", "dy"):
        out[name] = float(np.interp(t_float, src, eop[name].values))
    return out


__all__ = ["interp_eop", "load_eop"]
