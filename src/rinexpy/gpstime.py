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
    "leap_seconds_at",
]
