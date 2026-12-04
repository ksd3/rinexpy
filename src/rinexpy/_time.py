"""Date/time helpers tuned for RINEX line parsing.

The bulk of a RINEX read is consumed by *one* hot operation: parsing an
ASCII timestamp into a Python ``datetime``. The implementations here are
deliberately small and avoid keyword-argument calls (which are measurably
slower than positional calls inside CPython's ``datetime``).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import lru_cache

import numpy as np
import xarray as xr
from dateutil.parser import parse as _date_parse

from ._types import TimeBound, TimeLimit

_UNIX_EPOCH_ORDINAL = datetime(1970, 1, 1).toordinal()


def _fraction_ns(digits: str) -> int:
    """Read the seven digits after the F11.7 decimal, allowing short fields."""
    if digits == "0000000":
        return 0
    digits = digits.rstrip()
    if digits and not digits.isdigit():
        raise ValueError(f"invalid fractional seconds: {digits!r}")
    # Going through float seconds can turn 30.2 into 30.199999... and
    # move an epoch just outside a time window.
    return int(digits.ljust(7, "0")) * 100


@lru_cache(maxsize=48)
def _obs2_hour(prefix: str) -> tuple[datetime, int]:
    """Validate each distinct RINEX 2 calendar hour once, including the year pivot."""
    year = int(prefix[1:3])
    year += 2000 if year < 80 else 1900
    stamp = datetime(year, int(prefix[4:6]), int(prefix[7:9]), int(prefix[10:12]))
    return stamp, (stamp.toordinal() - _UNIX_EPOCH_ORDINAL) * 86400 + stamp.hour * 3600


def parse_obs2_epoch(line: str) -> datetime:
    """Parse a RINEX-2 OBS epoch line into a ``datetime``.

    Parameters
    ----------
    line:
        Full text of the epoch header line (cols 1-32+).

    Returns
    -------
    datetime
        Naive datetime in the file's time system.

    Raises
    ------
    ValueError
        If the year, month, or day fields fail to parse, or the epoch flag
        is not one of the valid values (0 = OK, 1 = power-failure, 5 = ext.
        event, 6 = cycle-slip).

    Notes
    -----
    Two-digit RINEX-2 years are interpreted with the canonical pivot of 1980:
    ``00..79`` map to ``2000..2079`` and ``80..99`` map to ``1980..1999``.
    """
    hour, _ = _obs2_hour(line[:12])
    epoch = hour.replace(
        minute=int(line[13:15]),
        second=int(line[16:18]),
        microsecond=_fraction_ns(line[19:26]) // 1000,
    )

    flag = int(line[28:29])
    if flag not in {0, 1, 5, 6}:
        raise ValueError(f"{epoch}: epoch flag {flag}")
    return epoch


def parse_obs2_epoch_ns(line: str) -> int:
    """Read a RINEX 2 epoch directly on its 100 ns grid, preserving F11.7."""
    _, hour_s = _obs2_hour(line[:12])
    minute = int(line[13:15])
    second = int(line[16:18])
    if not (0 <= minute < 60 and 0 <= second < 60):
        raise ValueError("invalid RINEX 2 minute or second")
    if line[28:29] not in ("0", "1", "5", "6"):
        raise ValueError(f"invalid RINEX 2 epoch flag {line[28:29]!r}")
    return (hour_s + minute * 60 + second) * 1_000_000_000 + _fraction_ns(line[19:26])


def parse_obs3_epoch(line: str) -> datetime:
    """Parse a RINEX-3 OBS epoch line (``"> YYYY MM DD ..."``) into a ``datetime``.

    Parameters
    ----------
    line:
        Full text of the epoch header line (must start with ``"> "``).

    Returns
    -------
    datetime
        Naive datetime in the file's time system.

    Raises
    ------
    ValueError
        If the line does not start with ``"> "`` (RINEX 3 OBS epoch marker).
    """
    if not line.startswith("> "):
        raise ValueError("RINEX 3 epoch line must begin with '> '")
    return datetime(
        int(line[2:6]),
        int(line[7:9]),
        int(line[10:12]),
        int(line[13:15]),
        int(line[16:18]),
        int(line[19:21]),
        _fraction_ns(line[22:29]) // 1000,
    )


@lru_cache(maxsize=48)
def _obs3_hour_seconds(prefix: str) -> int:
    """Validate the common marker, date and hour once per observed prefix."""
    if not prefix.startswith("> "):
        raise ValueError("RINEX 3 epoch line must begin with '> '")
    hour = int(prefix[13:15])
    day = datetime(int(prefix[2:6]), int(prefix[7:9]), int(prefix[10:12]), hour)
    return (day.toordinal() - _UNIX_EPOCH_ORDINAL) * 86400 + hour * 3600


def parse_obs3_epoch_ns(line: str) -> int:
    """Parse a RINEX-3 OBS epoch line directly into nanoseconds-since-1970.

    This is the bulk-friendly companion to :func:`parse_obs3_epoch`: the
    return is a plain ``int`` so callers can collect into a Python list
    and convert with ``np.asarray(lst, dtype='int64').view('datetime64[ns]')``,
    which is ~40x faster than ``np.array(lst, dtype='datetime64[ns]')``
    on a list of ``datetime`` objects.

    Parameters
    ----------
    line:
        Full text of the RINEX-3 OBS epoch header line.

    Returns
    -------
    int
        Nanoseconds since the Unix epoch (1970-01-01T00:00:00 UTC).

    Raises
    ------
    ValueError
        For an invalid date, timestamp outside the ``datetime64[ns]`` range,
        or a line without the ``"> "`` observation marker.
    """
    # A one-second receiver repeats this prefix 3600 times per hour.
    # Cache only the first 15 characters, never an entire record.
    hour_s = _obs3_hour_seconds(line[:15])
    mi = int(line[16:18])
    s = int(line[19:21])
    fraction = _fraction_ns(line[22:29])
    if not 0 <= mi < 60:
        raise ValueError("minute must be in 0..59")
    # Keep second 60 for UTC observations at a leap second, mapped to the
    # following minute because NumPy has no distinct leap-second timestamp.
    if not 0 <= s <= 60:
        raise ValueError(f"invalid observation second {s}")
    ns = (hour_s + mi * 60 + s) * 1_000_000_000 + fraction
    if not -(1 << 63) < ns < (1 << 63):
        raise ValueError("observation time outside datetime64[ns] range")
    return ns


def datetime_to_ns(dt: datetime) -> int:
    """Convert a Python ``datetime`` to nanoseconds-since-Unix-epoch.

    Used by the readers to coerce user-supplied ``tlim`` bounds and
    ``interval`` deltas into the integer space used by the int-based
    parser path.
    """
    days = dt.toordinal() - _UNIX_EPOCH_ORDINAL
    return (
        days * 86400 + dt.hour * 3600 + dt.minute * 60 + dt.second
    ) * 1_000_000_000 + dt.microsecond * 1000


def parse_nav2_epoch(line: str) -> datetime:
    """Parse a RINEX-2 NAV epoch line into a ``datetime``.

    Parameters
    ----------
    line:
        Full text of the epoch header line (cols 1-22+).

    Returns
    -------
    datetime
        Naive datetime in the file's time system.

    Raises
    ------
    ValueError
        If any of the integer fields fail to parse, or the year is in an
        ambiguous out-of-range region.
    """
    year = int(line[3:5])
    if 80 <= year <= 99:
        year += 1900
    elif year < 80:
        year += 2000
    else:
        raise ValueError(f"unknown year format {year}")

    # The F5.1 clock contains decimal tenths. Splitting the field avoids
    # truncating e.g. 12.1 s to 12.099999 s on conversion to microseconds.
    seconds, _, fraction = line[17:22].partition(".")
    usec = int(fraction.strip().ljust(6, "0"))

    return datetime(
        year,
        int(line[6:8]),
        int(line[9:11]),
        int(line[12:14]),
        int(line[15:17]),
        int(seconds),
        usec,
    )


def parse_nav3_epoch(line: str) -> datetime:
    """Parse a RINEX-3 NAV epoch line into a ``datetime``.

    Parameters
    ----------
    line:
        Full text of the epoch header line (cols 4-23+).

    Returns
    -------
    datetime
    """
    return datetime(
        int(line[4:8]),
        int(line[9:11]),
        int(line[12:14]),
        int(line[15:17]),
        int(line[18:20]),
        int(line[21:23]),
    )


def parse_header_epoch(field: str) -> datetime:
    """Parse a ``TIME OF FIRST/LAST OBS`` header field into a ``datetime``.

    Read the F13.7 seconds as decimal digits. The point can shift in
    receiver-generated headers. Keep the first six fractional digits,
    which is the maximum precision of a Python datetime.
    """
    whole, _, digits = field[30:43].strip().partition(".")
    try:
        second = int(whole)
    except ValueError:
        second = 0
    if not 0 <= second <= 59:
        second = 0
    usec = int(digits[:6].ljust(6, "0")) if digits.isdecimal() else 0

    return datetime(
        int(field[:6]),
        int(field[6:12]),
        int(field[12:18]),
        int(field[18:24]),
        int(field[24:30]),
        second,
        usec,
    )


_PRECISE_SECONDS = re.compile(r"[Tt ]\d{2}:?\d{2}:?\d{2}[.,](\d{7,})")


class _PreciseBounds(tuple[datetime, datetime]):
    """Inclusive datetime limits for CLK/NAV plus exact OBS limits.

    A range is normalized before the file type is known. Rounding the
    lower limit up and the upper limit down selects exactly the possible
    microsecond epochs. Preserve the original picoseconds for OBS readers
    even if the interval contains no whole microseconds.
    """

    picoseconds: tuple[int, int]


def _bound_datetime(value: TimeBound) -> tuple[datetime, int]:
    """Parse a bound into a naive datetime and sub-microsecond picoseconds."""
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("time bounds cannot contain NaT")
        value = str(np.datetime_as_string(value, unit="auto"))
    elif isinstance(value, datetime) and getattr(value, "nanosecond", False):
        # pandas.Timestamp is a datetime subclass with three extra digits.
        value = value.isoformat()
    remainder = 0
    if isinstance(value, str):
        match = _PRECISE_SECONDS.search(value)
        if match:
            digits = match[1].rstrip("0")
            if len(digits) > 12:
                raise ValueError("time bounds support at most 12 fractional digits")
            remainder = int(digits[6:].ljust(6, "0"))
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            # Keep accepting partial dates supported by older releases.
            value = _date_parse(value)
    if not isinstance(value, datetime):
        raise TypeError("time bounds must be datetime, numpy.datetime64 or ISO strings")
    if value.utcoffset() is not None:
        value = value.astimezone(UTC).replace(tzinfo=None)
    return value, remainder


def normalize_tlim(tlim: TimeLimit) -> tuple[datetime, datetime] | None:
    """Coerce a ``tlim`` argument into ``(datetime, datetime)`` or ``None``.

    Parameters
    ----------
    tlim:
        Inclusive limits as datetimes, NumPy datetime64 values or ISO
        strings with up to twelve decimal places. Naive values use the
        product's time system. Explicit offsets are converted to UTC and
        the resulting clock reading is compared directly to the file.
        No GPS/UTC leap-second conversion is applied.

    Returns
    -------
    tuple[datetime, datetime] | None
        Bounds for datetime-based readers. Use :func:`observation_bounds`
        to access the exact limits for higher-resolution products.

    Raises
    ------
    ValueError
        If the bounds are out of order, or the input has the wrong shape.
    TypeError
        If a bound has an unsupported type.
    """
    if tlim is None:
        return None
    if isinstance(tlim, _PreciseBounds):
        return tlim
    if len(tlim) != 2:
        raise ValueError(f"time bounds must be a 2-tuple, got length {len(tlim)}")

    (a, a_ps), (b, b_ps) = map(_bound_datetime, tlim)

    if (b, b_ps) < (a, a_ps):
        raise ValueError("stop time must be ≥ start time")
    if not (a_ps or b_ps):
        return a, b

    start = a + timedelta(microseconds=1) if a_ps else a
    bounds = _PreciseBounds((start, b))
    bounds.picoseconds = (datetime_to_ns(a) * 1000 + a_ps, datetime_to_ns(b) * 1000 + b_ps)
    return bounds


def observation_bounds(
    tlim: tuple[datetime, datetime] | None, *, resolution_ps: int
) -> tuple[int, int] | None:
    """Project normalized limits onto the reader's integer timestamp grid."""
    if tlim is None:
        return None
    if isinstance(tlim, _PreciseBounds):
        lo, hi = tlim.picoseconds
    else:
        lo, hi = datetime_to_ns(tlim[0]) * 1000, datetime_to_ns(tlim[1]) * 1000
    return (lo + resolution_ps - 1) // resolution_ps, hi // resolution_ps


def _interval_ticks(interval: float | int | timedelta | None, *, resolution_ps: int) -> int:
    """Minimum separation on an integer time grid, rounded up once.

    A receiver can report instants a fraction of a microsecond apart.
    Converting a user interval to timedelta first rounds off that fraction.
    Interpret floating seconds by their decimal representation so that
    0.1 accepts a sample exactly 100 milliseconds after the last one.
    """
    if interval is None:
        return 0
    if isinstance(interval, timedelta):
        us = (interval.days * 86400 + interval.seconds) * 1_000_000 + interval.microseconds
        # A pandas.Timedelta may carry another three decimal places.
        ps = us * 1_000_000 + int(getattr(interval, "nanoseconds", 0)) * 1000
    elif isinstance(interval, (int, np.integer)) and not isinstance(
        interval, (bool, np.timedelta64)
    ):
        ps = int(interval) * 1_000_000_000_000
    elif isinstance(interval, (float, np.floating)):
        if not np.isfinite(interval):
            raise ValueError("time interval must be finite and non-negative")
        numerator, denominator = Decimal(str(interval)).as_integer_ratio()
        ps = numerator * 1_000_000_000_000
        resolution_ps *= denominator
    else:
        raise TypeError(
            f"interval must be float, int, datetime.timedelta, or None; got {type(interval).__name__}"
        )
    if ps < 0:
        raise ValueError("time interval must be non-negative")
    return (ps + resolution_ps - 1) // resolution_ps


def normalize_interval(interval: float | int | timedelta | None) -> timedelta | None:
    """Coerce an ``interval`` argument into a ``timedelta`` or ``None``.

    Parameters
    ----------
    interval:
        Either ``None`` (no decimation), a non-negative number of seconds, or
        a ``timedelta`` instance.

    Returns
    -------
    timedelta | None

    Raises
    ------
    ValueError
        If the interval is negative or non-finite.
    TypeError
        If ``interval`` is not one of the accepted types.
    """
    if interval is None:
        return None
    _interval_ticks(interval, resolution_ps=1)
    if isinstance(interval, timedelta):
        return interval
    return timedelta(seconds=float(interval))


def to_datetime(times):
    """Convert an ``xarray`` time coord (or anything else) to ``datetime``.

    Parameters
    ----------
    times:
        Anything supporting ``.values.astype("datetime64[us]")``. If not an
        ``xarray.DataArray`` (or similar), it is returned unchanged.

    Returns
    -------
    datetime | numpy.ndarray[datetime]
        A scalar ``datetime`` if the input squeezes down to one element,
        otherwise an object-dtype NumPy array of ``datetime`` instances.
    """
    if not isinstance(times, xr.DataArray):
        return times
    arr = times.values.astype("datetime64[us]").astype(datetime)
    if not isinstance(arr, datetime):
        arr = arr.squeeze()[()]
    return arr


__all__ = [
    "datetime_to_ns",
    "normalize_interval",
    "normalize_tlim",
    "observation_bounds",
    "parse_header_epoch",
    "parse_nav2_epoch",
    "parse_nav3_epoch",
    "parse_obs2_epoch",
    "parse_obs2_epoch_ns",
    "parse_obs3_epoch",
    "parse_obs3_epoch_ns",
    "to_datetime",
]
