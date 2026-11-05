"""Resolve RTCM multi-signal observation epochs on a continuous GPS time axis."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from datetime import timedelta
from typing import Any, Literal

import numpy as np

from ._types import TimeBound
from .gpstime import GPS_EPOCH, LEAP_SECONDS, _datetime_ns
from .rtcm3 import _MSM_SYSTEM_LETTER

_GPS_MS = int(np.datetime64(GPS_EPOCH, "ms").astype(np.int64))
_DAY_MS = 86_400_000
_WEEK_MS = 7 * _DAY_MS
_UTC_LEAPS = tuple((stamp - GPS_EPOCH) // timedelta(milliseconds=1) for stamp, _ in LEAP_SECONDS)
_BeiDouTime = Literal["BDT", "GPS"]


def _anchor(reference_time: TimeBound) -> int:
    stamp = _datetime_ns(reference_time, utc=False, allow_iso=True)
    if stamp.ndim or stamp.item() < _GPS_MS * 1_000_000:
        raise ValueError("reference_time must be a single GPS calendar date since 1980-01-06")
    return int(stamp.item()) // 1_000_000 - _GPS_MS


def _nearest(part: int, anchor: int, period: int) -> int:
    """Resolve a repeating counter by proximity, choosing the earlier time on ties."""
    return part + ((anchor - part + (period - 1) // 2) // period) * period


def _epoch_ms(system: str, tag: int, anchor: int, beidou_time: _BeiDouTime) -> int:
    if system == "R":
        # The apparent 30-bit field is actually DF416 and DF034. The
        # GLONASS day starts three hours before the corresponding UTC day.
        day, tod = divmod(tag, 1 << 27)
        if not 0 <= day <= 6 or tod >= _DAY_MS:
            raise ValueError("unknown GLONASS day or invalid time of day")
        utc = _nearest(day * _DAY_MS + tod - 10_800_000, anchor, _WEEK_MS)
        leaps = bisect_right(_UTC_LEAPS, utc)
        return utc + 1000 * (LEAP_SECONDS[leaps - 1][1] - 19 if leaps else 0)
    if not 0 <= tag < _WEEK_MS:
        raise ValueError("invalid RTCM time of week")
    if system == "C" and beidou_time == "BDT":
        tag += 14_000
    return _nearest(tag, anchor, _WEEK_MS)


def _stamp(ms: int) -> np.datetime64:
    if ms < 0 or (ms + _GPS_MS) * 1_000_000 > 2**63 - 1:
        raise ValueError("resolved RTCM epoch outside supported GPS calendar")
    return np.datetime64((ms + _GPS_MS) * 1_000_000, "ns")


def msm_time(
    message: Mapping[str, Any],
    reference_time: TimeBound,
    *,
    beidou_time: _BeiDouTime = "BDT",
) -> np.datetime64:
    """Resolve one RTCM3 multi-signal message to its nearest GPS calendar time.

    Parameters
    ----------
    message:
        An MSM1 through MSM7 dictionary from :class:`rinexpy.RTCM3Decoder`.
        The raw ``tow_ms`` field includes a day number for GLONASS.
    reference_time:
        A nearby GPS calendar label, e.g. a station log date or the previous
        resolved timestamp. Use a timezone-naive datetime, datetime64 or ISO
        string within half a week of the measurement.
    beidou_time:
        Standard BeiDou time (BDT) trails GPS by 14 seconds. Choose "GPS"
        only for a known feed encoding a GPS counter in BeiDou messages.

    Returns
    -------
    numpy.datetime64
        GPS calendar time. Uses nominal whole-second offsets and the
        package leap-second table for GLONASS. A GLONASS message with
        unknown weekday cannot be placed in a particular week.
    """
    if beidou_time not in {"BDT", "GPS"}:
        raise ValueError("beidou_time must be 'BDT' or 'GPS'")
    system = _MSM_SYSTEM_LETTER.get(message.get("msg_id", -1))
    if system is None or "tow_ms" not in message or message.get("payload_truncated"):
        raise ValueError("expected a complete RTCM multi-signal message")
    tag = message["tow_ms"]
    if not isinstance(tag, (int, np.integer)) or isinstance(tag, bool):
        raise ValueError("expected an integer RTCM time tag")
    return _stamp(_epoch_ms(system, int(tag), _anchor(reference_time), beidou_time))


def _lock_min(index: int) -> int:
    """Minimum DF407 lock time in ms. Each new block doubles the resolution."""
    if index < 64:
        return index
    block, offset = divmod(index, 32)
    return (32 + offset) << (block - 1)


# RTCM 10403.3 §3.5.16. The last lock interval has no upper bound.
_SHORT_LOCK = (0,) + tuple(1 << (i + 4) for i in range(1, 16)) + (float("inf"),)
_LONG_LOCK = tuple(_lock_min(i) for i in range(705)) + (float("inf"),)


def msm_lock_bounds(msg_id: int, lock_time: int) -> tuple[float, float]:
    """Convert a phase lock indicator into a range of possible durations.

    Parameters
    ----------
    msg_id:
        RTCM3 message ID for MSM2 through MSM7.
    lock_time:
        Encoded ``lock_time`` of one observation. MSM2 through MSM5 have four-bit
        indicators, MSM6 and MSM7 use ten bits with a different scale.

    Returns
    -------
    tuple of float
        Inclusive minimum and exclusive maximum duration in seconds. A
        saturated counter has an infinite upper bound. For example,
        ``msm_lock_bounds(1074, 1)`` returns ``(0.032, 0.064)``.
    """
    if msg_id not in _MSM_SYSTEM_LETTER or msg_id % 10 == 1:
        raise ValueError("expected an MSM2 through MSM7 message ID")
    table = _LONG_LOCK if msg_id % 10 >= 6 else _SHORT_LOCK
    if (
        isinstance(lock_time, bool)
        or not isinstance(lock_time, (int, np.integer))
        or not 0 <= lock_time < len(table) - 1
    ):
        raise ValueError("invalid or reserved lock time indicator")
    index = int(lock_time)
    return table[index] / 1000.0, table[index + 1] / 1000.0
