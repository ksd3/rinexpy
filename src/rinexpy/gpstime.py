"""GPS time conversions with leap transitions from IERS Bulletin C.

GPS time runs continuously at TAI minus 19 seconds. The effective
UTC dates and TAI minus UTC offsets come from the IERS table at
https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat. The last known
offset remains in force until a new record is added to ``LEAP_SECONDS``.

Naive UTC inputs are interpreted directly. Aware inputs are converted
to UTC. Returned Python datetimes are naive UTC.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from operator import itemgetter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


def _require_gps_time(scale: str | None, product: str) -> None:
    """Accept missing tags for custom arrays, reject known time scale conflicts."""
    if scale and str(scale).strip().upper() not in {"G", "GPS", "GPST"}:
        raise ValueError(f"{product} requires GPS time, got {scale!r}")


#: GPS epoch (00:00:00 UTC, 1980-01-06).
GPS_EPOCH = datetime(1980, 1, 6)

#: Seconds in one GPS week.
SECONDS_PER_WEEK = 604_800

#: (UTC effective date, TAI minus UTC in seconds). GPS-UTC = TAI-UTC - 19.
LEAP_SECONDS: list[tuple[datetime, int]] = [
    (datetime(1981, 7, 1), 20),
    (datetime(1982, 7, 1), 21),
    (datetime(1983, 7, 1), 22),
    (datetime(1985, 7, 1), 23),
    (datetime(1988, 1, 1), 24),
    (datetime(1990, 1, 1), 25),
    (datetime(1991, 1, 1), 26),
    (datetime(1992, 7, 1), 27),
    (datetime(1993, 7, 1), 28),
    (datetime(1994, 7, 1), 29),
    (datetime(1996, 1, 1), 30),
    (datetime(1997, 7, 1), 31),
    (datetime(1999, 1, 1), 32),
    (datetime(2006, 1, 1), 33),
    (datetime(2009, 1, 1), 34),
    (datetime(2012, 7, 1), 35),
    (datetime(2015, 7, 1), 36),
    (datetime(2017, 1, 1), 37),
]


def _naive_utc(t: datetime) -> datetime:
    return t if t.tzinfo is None else t.astimezone(UTC).replace(tzinfo=None)


@lru_cache(maxsize=2)
def _gps_transitions(
    history: tuple[tuple[datetime, int], ...],
) -> tuple[tuple[datetime, ...], tuple[timedelta, ...]]:
    """Express each UTC boundary in GPST using the offset effective there."""
    offsets = (timedelta(0), *(timedelta(seconds=n - 19) for _, n in history))
    edges = tuple(date + shift for (date, _), shift in zip(history, offsets[1:], strict=True))
    return edges, offsets


def _utc_from_gps_calendar(t: datetime) -> datetime:
    edges, offsets = _gps_transitions(tuple(LEAP_SECONDS))
    index = bisect_right(edges, t)
    utc = t - offsets[index]
    if index < len(LEAP_SECONDS) and utc >= LEAP_SECONDS[index][0]:
        raise ValueError("datetime cannot represent a positive UTC leap second")
    return utc


@lru_cache(maxsize=2)
def _transition_ns(
    history: tuple[tuple[datetime, int], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the two transition axes from the same effective UTC dates."""
    utc = np.array([date for date, _ in history], dtype="datetime64[ns]").view(np.int64)
    offsets = np.array([0, *(n - 19 for _, n in history)], dtype=np.int64) * 1_000_000_000
    return utc, utc + offsets[1:], offsets


def _iso_calendar(label: str | bytes) -> tuple[datetime | np.datetime64, int]:
    """Read an ISO orbit epoch and preserve sub-microsecond digits."""
    from ._time import _PRECISE_SECONDS

    text = (label.decode("ascii") if isinstance(label, bytes) else label).strip()
    if not text or text.upper() == "NAT":
        return np.datetime64("NaT", "ns"), 0
    # Keep NumPy's start-of-month or year meaning for partial ISO labels.
    if len(text) == 4 and text.isdigit():
        text += "-01-01"
    elif len(text) == 7 and text[4] == "-":
        text += "-01"
    stamp = datetime.fromisoformat(text)
    match = _PRECISE_SECONDS.search(text)
    if not match:
        return stamp, 0
    if match[1][9:].rstrip("0"):
        raise ValueError("orbit epochs must be representable exactly as datetime64[ns]")
    return stamp, int(match[1][6:9].ljust(3, "0"))


def _datetime_ns(times: datetime | ArrayLike, *, utc: bool, allow_iso: bool = False) -> np.ndarray:
    """Keep nanoseconds exact and reject dates which wrap during conversion."""
    values = np.asarray(times)
    if not values.size:
        return np.empty(values.shape, dtype=np.int64)
    if isinstance(times, (tuple, list)) and values.dtype.kind == "M":
        # Mixed datetime64 units in a sequence can promote to ns and wrap
        # before the bounds check. Inspect the original inputs in that case.
        return np.asarray([_datetime_ns(t, utc=utc) for t in times])
    if values.dtype.kind == "O" or (allow_iso and values.dtype.kind in "SU"):
        from ._time import datetime_to_ns

        # Python datetime objects have microsecond precision. Convert
        # individually here to handle timezone-aware UTC inputs without
        # reducing the precision of any datetime64 values in the array.
        result = np.empty(values.shape, dtype=np.int64)
        low, high = np.iinfo(np.int64).min, np.iinfo(np.int64).max
        flat = result.reshape(-1)
        for i, value in enumerate(values.flat):
            extra_ns = 0
            if allow_iso:
                if value is None:
                    flat[i] = low  # NaT
                    continue
                if isinstance(value, (str, bytes)):
                    value, extra_ns = _iso_calendar(value)
            if isinstance(value, datetime):
                if value.tzinfo is not None and not utc:
                    raise ValueError("non-UTC calendar labels must be timezone-naive")
                if type(value) is datetime:
                    stamp = datetime_to_ns(_naive_utc(value)) + extra_ns
                    if not low < stamp <= high:
                        raise ValueError("times cannot be represented exactly as datetime64[ns]")
                    flat[i] = stamp
                    continue
                # Timestamp and NaT from pandas are datetime subclasses.
                value = _naive_utc(value)
                convert = getattr(value, "to_datetime64", None)
                value = convert() if convert is not None else np.datetime64(value)
            if not isinstance(value, np.datetime64):
                raise ValueError("times must contain datetimes")
            flat[i] = _datetime_ns(value, utc=utc).item()
        return result
    if values.dtype.kind != "M":
        raise ValueError("times must contain datetimes")
    try:
        ns = values.astype("datetime64[ns]", copy=False)
        if ns.dtype != values.dtype and np.any(
            ~np.isnat(values) & (ns.astype(values.dtype) != values)
        ):
            raise ValueError("times cannot be represented exactly as datetime64[ns]")
    except OverflowError as exc:
        # Newer NumPy releases reject some overflowing casts directly.
        # Keep the same public error as for a failed round trip.
        raise ValueError("times cannot be represented exactly as datetime64[ns]") from exc
    return ns.view(np.int64)


def _calendar_conversion(
    times: datetime | ArrayLike,
    *,
    to_utc: bool,
    leap_second: Literal["raise", "nat"] = "raise",
) -> np.datetime64 | np.ndarray:
    original = _datetime_ns(times, utc=not to_utc)
    values = original.reshape(-1)
    utc, gps, offsets = _transition_ns(tuple(LEAP_SECONDS))
    axis = gps if to_utc else utc
    # Typical observation files lie entirely after the last leap. One
    # integer shift suffices. NaT takes the general path with offset zero.
    if axis.size and (values >= axis[-1]).all():
        delta = offsets[-1]
        shifted = values - delta if to_utc else values + delta
    else:
        indices = axis.searchsorted(values, side="right")
        if to_utc:
            shifted = values - offsets[indices]
            # A positive leap would place the UTC candidate at or beyond
            # the next UTC transition while the previous offset applies.
            possible = np.flatnonzero(indices < utc.size)
            leap = possible[shifted[possible] >= utc[indices[possible]]]
            if leap.size and leap_second == "raise":
                raise ValueError(
                    "datetime64 cannot represent a positive UTC leap second. "
                    "Use leap_second='nat' to mark those epochs missing."
                )
            shifted[leap] = np.iinfo(np.int64).min
        else:
            shifted = values + offsets[indices]
    if not to_utc and (shifted < values).any():
        raise ValueError("GPST result outside datetime64[ns] range")
    result = shifted.view("datetime64[ns]").reshape(original.shape)
    return result[()] if result.ndim == 0 else result


def utc_to_gpst(times: datetime | ArrayLike) -> np.datetime64 | np.ndarray:
    """Convert UTC timestamps to GPS calendar readings at nanosecond precision.

    Accepts datetime64 scalars and arrays or Python datetimes. Aware
    Python datetimes are converted to UTC before applying the offset.
    Returns a datetime64[ns] scalar or array of the same shape. NaT is
    preserved. The labels use GPS time, for example for a GPS SP3 orbit.
    Use :func:`datetime_to_gps` for a week and seconds-of-week pair.
    """
    return _calendar_conversion(times, to_utc=False)


def gpst_to_utc(
    times: datetime | ArrayLike,
    *,
    leap_second: Literal["raise", "nat"] = "raise",
) -> np.datetime64 | np.ndarray:
    """Convert GPS calendar labels to UTC for products such as IONEX.

    Pass datetime64 scalars or arrays, or naive Python datetimes. Verify
    that the input already uses GPS time. A GLONASS navigation epoch in
    UTC needs no such conversion. This function preserves the input shape,
    nanoseconds and NaT. Separate sub-nanosecond residuals are unchanged.

    A GPST instant corresponding to UTC 23:59:60 cannot be represented
    by datetime64[ns]. By default such an input raises ValueError. Set
    ``leap_second="nat"`` to mark only the affected instants missing.
    """
    if leap_second not in ("raise", "nat"):
        raise ValueError("leap_second must be 'raise' or 'nat'")
    return _calendar_conversion(times, to_utc=True, leap_second=leap_second)


def _nominal_gpst(times: datetime | ArrayLike, time_system: str | None) -> np.ndarray:
    """Align RINEX calendar labels for orbit geometry on a nominal GPS grid.

    RINEX 4.02 section 4.1 defines the integer-second relationships.
    Reported GLO epochs follow UTC, including its leap seconds. BDT
    trails GPS by 14 s. NavIC time started 13 s ahead of UTC in 1999,
    matching GPS at that epoch and subsequently. GAL, QZS and IRN
    therefore share the GPS integer offset. Unlabelled input assumes GPS.

    This deliberately omits sub-microsecond system-time corrections.
    Keep the native time scale for evaluating broadcast clock polynomials.
    """
    scale = (time_system or "").strip().upper()
    if scale in ("UTC", "GLO"):
        return np.asarray(utc_to_gpst(times))
    if scale not in ("", "GPS", "GPST", "G", "GAL", "QZS", "IRN", "BDT"):
        raise ValueError(f"unsupported orbit time system {time_system!r}")
    stamps = _datetime_ns(times, utc=False)
    values = stamps.view("datetime64[ns]")
    if scale == "BDT":
        if (stamps > np.iinfo(np.int64).max - 14_000_000_000).any():
            raise ValueError("GPST result outside datetime64[ns] range")
        return np.asarray(values + np.timedelta64(14, "s"))
    return values


def leap_seconds_at(t: datetime) -> int:
    """Return TAI-UTC in seconds for UTC datetime ``t``.

    Returns 19 (= GPS offset) for any time before the GPS epoch.
    """
    index = bisect_right(LEAP_SECONDS, _naive_utc(t), key=itemgetter(0))
    return LEAP_SECONDS[index - 1][1] if index else 19


def datetime_to_gps(t: datetime) -> tuple[int, float]:
    """Convert UTC datetime to ``(gps_week, seconds_into_week)``.

    Parameters
    ----------
    t:
        Datetime, assumed UTC when naive.

    Returns
    -------
    week:
        GPS week number (no roll-over correction).
    sow:
        Seconds into the GPS week, in [0, 604800).
    """
    t = _naive_utc(t)
    delta = t - GPS_EPOCH
    # Keep whole weeks out of floating-point arithmetic so fractional
    # seconds retain their precision even far from the GPS epoch.
    seconds = delta.days * 86400 + delta.seconds + leap_seconds_at(t) - 19
    week, sow = divmod(seconds, SECONDS_PER_WEEK)
    return week, sow + delta.microseconds / 1e6


def gps_to_datetime(week: int, sow: float) -> datetime:
    """Convert ``(gps_week, seconds_of_week)`` to a UTC ``datetime``.

    Inverts :func:`datetime_to_gps` to within microsecond precision.
    A GPS instant during the UTC second labelled 23:59:60 raises
    ValueError because Python datetimes cannot represent that second.
    """
    gps_t = GPS_EPOCH + timedelta(weeks=float(week), seconds=float(sow))
    return _utc_from_gps_calendar(gps_t)


def datetime_to_gps_seconds(t: datetime) -> float:
    """Return continuous GPS-seconds since the GPS epoch (no week wrap)."""
    t = _naive_utc(t)
    delta = t - GPS_EPOCH + timedelta(seconds=leap_seconds_at(t) - 19)
    return delta.total_seconds()


def gps_seconds_to_datetime(s: float) -> datetime:
    """Inverse of :func:`datetime_to_gps_seconds`. Leap seconds raise ValueError."""
    return _utc_from_gps_calendar(GPS_EPOCH + timedelta(seconds=float(s)))


def gps_week_rollover(week_mod_1024: int, reference: datetime) -> int:
    """Resolve a rollover-ambiguous 10-bit GPS week against a reference date.

    GPS broadcasts the week number modulo 1024; older receivers and some
    file formats only store the low 10 bits. This helper returns the most
    plausible full week number close to ``reference``.
    """
    ref_week, _ = datetime_to_gps(reference)
    ref_era = ref_week // 1024
    candidates = (
        (ref_era - 1) * 1024 + week_mod_1024,
        ref_era * 1024 + week_mod_1024,
        (ref_era + 1) * 1024 + week_mod_1024,
    )
    return min(candidates, key=lambda w: abs(w - ref_week))


__all__ = [
    "GPS_EPOCH",
    "LEAP_SECONDS",
    "SECONDS_PER_WEEK",
    "datetime_to_gps",
    "datetime_to_gps_seconds",
    "gps_seconds_to_datetime",
    "gps_to_datetime",
    "gps_week_rollover",
    "gpst_to_utc",
    "leap_seconds_at",
    "utc_to_gpst",
]
