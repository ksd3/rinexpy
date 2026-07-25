"""Read signed code and phase biases from Bias-SINEX and legacy CODE files.

Bias-SINEX 1.00 sections 4.8, 5.1 and 5.2 describe the solution columns,
time dependence and satellite/receiver scopes.
https://files.igs.org/pub/data/format/sinex_bias_100.pdf
"""

from __future__ import annotations

import logging
import math
import re
from calendar import isleap
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._io import opener
from ._time import _bound_datetime, datetime_to_ns
from ._types import FileLike, TimeBound

log = logging.getLogger(__name__)
C_M_PER_S = 299_792_458.0
_TYPES = frozenset({"OSB", "DSB", "ISB"})
_PRN = re.compile("[A-Z](?:[0-9]{2})?|-+")
_OBS = re.compile("[CLP][0-9][A-Z0-9]{0,2}")


def _parse_sinex_date(token: str) -> datetime | None:
    """Preserve the product's clock reading, including an open validity limit."""
    year, day, second = token.split(":")
    yr, doy, sod = int(year), int(day), int(second)
    if yr == doy == sod == 0:
        return None
    if len(year) == 2:
        yr += 2000 if yr < 50 else 1900
    if not (1 <= doy <= 365 + isleap(yr) and 0 <= sod <= 86400):
        raise ValueError("invalid SINEX day or second")
    return datetime(yr, 1, 1, tzinfo=UTC) + timedelta(days=doy - 1, seconds=sod)


def _legacy_fields(line: str) -> tuple[str, ...]:
    """Recover records from older, token-separated and shifted layouts."""
    tokens = line.split()
    # Parse outward from the first date. The station and OSB's second
    # observable may be blank or replaced by a run of dashes.
    pos = next((i for i, token in enumerate(tokens[:7]) if ":" in token), -1)
    if pos < 3 or len(tokens) < pos + 4:
        raise ValueError("incomplete bias record")
    kind = tokens[0]
    names = tokens[1:pos]
    if kind == "OSB":
        if not names[-1].strip("-"):
            names.pop()
        obs2 = ""
    else:
        obs2 = names.pop()
    obs1 = names.pop()
    svn = prn = station = ""
    if len(names) == 3:
        svn, prn, station = names
    elif len(names) == 2:
        if _PRN.fullmatch(names[1]) and (names[1].strip("-") or len(names[0]) == 4):
            svn, prn = names
        else:
            prn, station = names
    elif len(names) == 1:
        if _PRN.fullmatch(names[0]):
            prn = names[0]
        else:
            station = names[0]
    else:
        raise ValueError("missing or ambiguous bias scope")
    tail = tokens[pos : pos + 7]
    return kind, svn, prn, station, obs1, obs2, *tail, *([""] * (7 - len(tail)))


def _bias_fields(line: str) -> tuple[str, ...]:
    """Bias-SINEX 1.00 §4.8, retaining the positions of blank fields."""
    if (
        len(line) < 70
        or line[39] != ":"
        or line[54] != ":"
        or line[69] != " "
        or line[91:92].strip()
        or line[103:104].strip()
        or line[125:126].strip()
    ):
        return _legacy_fields(line)
    value = line[70:91].strip()
    if " " in value or " " in line[65:69].strip():
        return _legacy_fields(line)
    return (
        line[1:5].strip(),
        line[6:10].strip(),
        line[11:14].strip(),
        line[15:24].strip(),
        line[25:29].strip(),
        line[30:34].strip(),
        line[35:49],
        line[50:64],
        line[65:69].strip(),
        value,
        line[92:103].strip(),
        line[104:125].strip(),
        line[126:137].strip(),
    )


def _number(field: str) -> float:
    value = float(field.replace("d", "e").replace("D", "E"))
    if not math.isfinite(value):
        raise ValueError("nonfinite bias")
    return value


def read_bsx(path: FileLike) -> list[dict[str, Any]]:
    """Read all Bias-SINEX solution blocks from a path or open text stream.

    Supports compressed products via :func:`rinexpy.opener`. Reads the
    fixed columns of Bias-SINEX 1.00, including blank STATION and OBS2
    fields, and also accepts token-separated files with dash placeholders.

    Returns
    -------
    list of dict
        One entry per valid OSB, DSB or ISB, in file order. The identifiers
        are ``bias_type``, ``svn``, ``prn``, ``station``, ``obs1`` and ``obs2``.
        An empty station identifies a satellite or constellation bias.
        Stations can have four or nine characters. Blank OBS2 denotes OSB.
        The signed ``value``, its ``unit`` and ``stddev`` (NaN if missing) are
        as published. Optional ``slope`` and ``slope_stddev`` use that unit
        per second.

        ``start`` and ``end`` retain the product's civil time labels, using
        UTC-tagged datetimes for compatibility. All-zero open bounds are
        None. The optional ``time_system`` field records TIME_SYSTEM from
        the description. No GPS/UTC leap-second conversion is applied.
        Malformed solution rows are skipped with a warning.
    """
    records: list[dict[str, Any]] = []
    strings: dict[str, str] = {}
    parse_date = lru_cache(maxsize=2048)(_parse_sinex_date)
    time_system = ""
    in_solution = False
    in_description = False
    skipped = 0
    with opener(path) as stream:
        for line in stream:
            if line.startswith("+BIAS/SOLUTION"):
                in_solution = True
                continue
            if line.startswith("-BIAS/SOLUTION"):
                in_solution = False
                continue
            if not in_solution:
                if line.startswith("+BIAS/DESCRIPTION"):
                    in_description = True
                elif line.startswith("-BIAS/DESCRIPTION"):
                    in_description = False
                elif in_description and line.lstrip().startswith("TIME_SYSTEM "):
                    tokens = line.split()
                    time_system = tokens[1] if len(tokens) > 1 else ""
                continue
            if line.startswith("*") or not line.strip():
                continue
            if line[1:4] not in _TYPES and line.lstrip()[:3] not in _TYPES:
                continue
            try:
                (
                    kind,
                    svn,
                    prn,
                    station,
                    obs1,
                    obs2,
                    begin,
                    finish,
                    unit,
                    estimate,
                    sigma,
                    slope,
                    slope_sigma,
                ) = _bias_fields(line)
                start = parse_date(begin)
                end = parse_date(finish)
                if (
                    kind not in _TYPES
                    or not unit
                    or (not station.strip("-") and not prn.strip("-"))
                    or (prn and not _PRN.fullmatch(prn))
                    or not _OBS.fullmatch(obs1)
                    or (kind == "OSB" and obs2)
                    or (kind != "OSB" and not _OBS.fullmatch(obs2))
                    or (start is not None and end is not None and end < start)
                ):
                    raise ValueError("invalid bias fields")
                if not station.strip("-"):
                    station = ""
                record: dict[str, Any] = {
                    "bias_type": strings.setdefault(kind, kind),
                    "svn": strings.setdefault(svn, svn),
                    "prn": strings.setdefault(prn, prn),
                    "station": strings.setdefault(station, station),
                    "obs1": strings.setdefault(obs1, obs1),
                    "obs2": strings.setdefault(obs2, obs2),
                    "start": start,
                    "end": end,
                    "unit": strings.setdefault(unit, unit),
                    "value": _number(estimate),
                    "stddev": _number(sigma) if sigma else math.nan,
                }
                if time_system:
                    record["time_system"] = time_system
                if slope:
                    record["slope"] = _number(slope)
                    record["slope_stddev"] = _number(slope_sigma) if slope_sigma else math.nan
            except (ValueError, OverflowError):
                skipped += 1
                continue
            records.append(record)
    if skipped:
        log.warning("Skipped %d malformed Bias-SINEX solution records", skipped)
    return records


class _Key(NamedTuple):
    owner: str  # Satellite, constellation or empty for an unqualified station.
    station: str
    kind: str
    obs1: str
    obs2: str


_NAT = int(np.iinfo(np.int64).min)
_OPEN_START = _NAT + 1
_OPEN_END = int(np.iinfo(np.int64).max)


def _stamp(value: TimeBound) -> int:
    """Convert a product clock reading to integer nanoseconds without rounding."""
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return _NAT
        ns = value.astype("datetime64[ns]")
        if ns.astype(value.dtype) != value:
            raise ValueError("bias epoch cannot be represented in datetime64[ns]")
        return int(ns.view(np.int64))
    if isinstance(value, datetime) and (value.tzinfo is None or value.tzinfo is UTC):
        stamp = datetime_to_ns(value) + getattr(value, "nanosecond", 0)
    else:
        dt, remainder = _bound_datetime(value)
        if remainder % 1000:
            raise ValueError("bias epochs support at most nanosecond precision")
        stamp = datetime_to_ns(dt) + remainder // 1000
    if not _OPEN_START <= stamp <= _OPEN_END:
        raise ValueError("bias epoch outside datetime64[ns] range")
    return stamp


def _ticks(times: ArrayLike | datetime) -> np.ndarray:
    values = np.asarray(times)
    if values.dtype.kind == "M":
        ns = values.astype("datetime64[ns]", copy=False)
        if ns is not values and not np.all((ns.astype(values.dtype) == values) | np.isnat(values)):
            raise ValueError("bias epochs cannot be represented in datetime64[ns]")
        return ns.view(np.int64)
    return np.fromiter(map(_stamp, values.flat), np.int64, count=values.size).reshape(values.shape)


def _key(prn: str, station: str, system: str, obs1: str, obs2: str, bias_type: str | None) -> _Key:
    owner = (prn or system).upper()
    if not owner and not station:
        raise ValueError("specify a PRN, constellation or station for the bias")
    if system and (len(system) != 1 or not owner.startswith(system.upper())):
        raise ValueError("system must be a single constellation letter consistent with the PRN")
    kind = bias_type.upper() if bias_type else ("DSB" if obs2 else "OSB")
    if kind not in _TYPES or (kind == "OSB") == bool(obs2):
        raise ValueError("OSB needs one observable, DSB and ISB need two")
    return _Key(owner, station.upper(), kind, obs1.upper(), obs2.upper())


def _record_key(record: dict[str, Any]) -> _Key:
    # Legacy files and externally constructed dictionaries may lack
    # bias_type, SVN, OBS2 or a constellation on the receiver record.
    prn = (record.get("prn") or "").strip(" -")
    station = (record.get("station") or "").strip(" -")
    system = record.get("system") or ""
    if not prn and not system:
        svn = record.get("svn") or ""
        if len(svn) == 1 and svn.isalpha():
            system = svn
    return _key(
        prn, station, system, record["obs1"], record.get("obs2") or "", record.get("bias_type")
    )


def _factor(unit: str, key: _Key, wavelength_m: float | None) -> float:
    """Scale a published bias or rate to metres or metres per second."""
    if unit == "ns":
        return C_M_PER_S * 1e-9
    if unit in ("m", "metres", "meters", "metre", "meter"):
        return 1.0
    if unit not in ("cyc", "cycle", "cycles") or not key.obs1.startswith("L"):
        raise ValueError(f"unsupported bias unit {unit!r} for {key.obs1}")
    if wavelength_m is None and key.kind == "OSB":
        from ._signals import _FREQUENCIES

        frequency = _FREQUENCIES.get(key.owner[:1], {}).get(key.obs1[1:2])
        if frequency:
            return C_M_PER_S / frequency
    if wavelength_m is None or not math.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError("cycle bias requires a known carrier or a positive finite wavelength_m")
    return wavelength_m


class _Interval(NamedTuple):
    start: int
    end: int
    reference: int
    value: float
    slope: float
    unit: str


def _interval(record: dict[str, Any]) -> _Interval:
    begin = record.get("start")
    finish = record.get("end")
    start = _OPEN_START if begin is None else _stamp(begin)
    end = _OPEN_END if finish is None else _stamp(finish)
    if start == _NAT or end == _NAT or start > end:
        raise ValueError("bias interval has invalid start or end")
    value = float(record["value"])
    slope = float(record.get("slope") or 0.0)
    if not math.isfinite(value) or not math.isfinite(slope):
        raise ValueError("bias value and slope must be finite")
    if begin is None and finish is None and slope:
        raise ValueError("a sloping bias requires at least one validity bound")
    # Bias-SINEX 1.00 §5.1 defines the slope reference at the midpoint,
    # or the one supplied boundary when an interval is open.
    reference = end if begin is None else start if finish is None else (start + end) // 2
    return _Interval(start, end, reference, value, slope, record["unit"].lower())


def _scalar_bias(
    entries: Sequence[_Interval],
    key: _Key,
    epoch: TimeBound | None,
    wavelength_m: float | None,
) -> float | None:
    if not entries:
        return None
    if epoch is None:
        row = entries[0]
        return row.value * _factor(row.unit, key, wavelength_m)
    stamp = _stamp(epoch)
    best = None
    for row in entries:
        if row.start <= stamp <= row.end and (best is None or row.start > best.start):
            best = row
    if best is None:
        return None
    bias = best.value + best.slope * ((stamp - best.reference) * 1e-9)
    return bias * _factor(best.unit, key, wavelength_m)


def _sample(
    row: _Interval, stamps: np.ndarray, key: _Key, wavelength_m: float | None
) -> float | np.ndarray:
    scale = _factor(row.unit, key, wavelength_m)
    if not row.slope:
        return row.value * scale
    # Subtract whole seconds and fractions separately. Two legal dates
    # can be farther apart than a signed nanosecond interval permits.
    seconds, ns = np.divmod(stamps, 1_000_000_000)
    ref_s, ref_ns = divmod(row.reference, 1_000_000_000)
    elapsed = (seconds - ref_s) + (ns - ref_ns) * 1e-9
    return (row.value + row.slope * elapsed) * scale


class BiasIndex:
    """Index Bias-SINEX values by satellite, receiver, observable and interval.

    Pass records from :func:`read_bsx` or :func:`read_code_dcb`. External
    dictionaries may omit ``bias_type`` (OSB for one observable, DSB for a
    pair), ``station``, ``obs2`` and open validity bounds. Each value must
    have a unit. The index is a snapshot of the supplied records.

    Use epochs in the product's ``time_system`` (empty if unspecified).
    Aware datetimes and ISO offsets normalize to UTC clock readings.
    No leap-second conversion between UTC and GNSS time is applied.
    Intervals include both endpoints. At a shared boundary or during
    overlaps the latest start wins, then the first record in file order.
    """

    def __init__(self, records: Iterable[dict[str, Any]]) -> None:
        self._groups: dict[_Key, list[_Interval]] = {}
        self.time_system = ""
        for record in records:
            scale = (record.get("time_system") or "").upper()
            if scale:
                if self.time_system and self.time_system != scale:
                    raise ValueError("cannot combine bias records with different time systems")
                self.time_system = scale
            key = _record_key(record)
            self._groups.setdefault(key, []).append(_interval(record))

    def get(
        self,
        *,
        prn: str = "",
        station: str = "",
        system: str = "",
        obs1: str,
        obs2: str = "",
        epoch: TimeBound | None = None,
        bias_type: str | None = None,
        wavelength_m: float | None = None,
    ) -> float | None:
        """Return a signed bias in metres, or None when unavailable.

        See :func:`get_bias` for scope, unit and validity conventions.
        """
        key = _key(prn, station, system, obs1, obs2, bias_type)
        return _scalar_bias(self._groups.get(key, ()), key, epoch, wavelength_m)

    def _values(self, stamps: np.ndarray, key: _Key, wavelength_m: float | None) -> np.ndarray:
        entries = self._groups.get(key)
        out = np.full(stamps.shape, np.nan)
        if not entries or not stamps.size:
            return out
        if len(entries) == 1:
            # Most daily code products have a single value per key.
            row = entries[0]
            hit = (stamps >= row.start) & (stamps <= row.end)
            if hit.any():
                out[hit] = _sample(row, stamps[hit] if row.slope else stamps, key, wavelength_m)
            return out

        # Search each interval against the query grid. Assign the most
        # specific interval last, without building an epochs x records mask.
        flat = stamps.ravel()
        order = None if np.all(flat[1:] >= flat[:-1]) else np.argsort(flat)
        epochs = flat if order is None else flat[order]
        # Sort by priority, then apply low priorities first. Equal starts
        # retain input order, so the first record wins in both APIs.
        ordered = sorted(entries, key=lambda r: r.start, reverse=True)
        ordered.reverse()
        left = epochs.searchsorted([r.start for r in ordered])
        right = epochs.searchsorted([r.end for r in ordered], side="right")
        target = out.ravel()
        for row, a, b in zip(ordered, left, right, strict=True):
            if a < b:
                indices = slice(a, b) if order is None else order[a:b]
                target[indices] = _sample(row, epochs[a:b], key, wavelength_m)
        return out

    def values(
        self,
        times: ArrayLike | datetime,
        *,
        prn: str = "",
        station: str = "",
        system: str = "",
        obs1: str,
        obs2: str = "",
        bias_type: str | None = None,
        wavelength_m: float | None = None,
    ) -> np.ndarray:
        """Evaluate :meth:`get` over any epoch shape, with NaN for missing biases.

        Supports unsorted and repeated datetime64 values, datetimes and
        ISO strings. NaT produces NaN. Slopes are evaluated relative to
        the midpoint or the finite endpoint for an open interval.
        """
        key = _key(prn, station, system, obs1, obs2, bias_type)
        return self._values(_ticks(times), key, wavelength_m)

    def osb_m(
        self,
        times: ArrayLike | datetime | None,
        *,
        prn: str,
        obs_code: str,
        station: str = "",
        wavelength_m: float | None = None,
    ) -> np.ndarray:
        """Combine signed satellite and optional receiver OSBs in metres.

        Receiver lookup prefers a station and PRN pair, then a station and
        constellation, then a legacy station without a system. Each missing
        contribution is zero. Subtract the result from the observed range.
        Use :meth:`values` to distinguish unavailable data from a measured
        zero. A scalar epoch returns a zero-dimensional array. Passing
        None takes the first published value per key, independent of time.
        """
        if times is None or isinstance(times, datetime | str | np.datetime64):
            return np.asarray(_osb_scalar(self, times, prn, obs_code, station, wavelength_m))
        satellite = _satellite_key(prn, obs_code)
        stamps = _ticks(times)
        result = self._values(stamps, satellite, wavelength_m)
        result[np.isnan(result)] = 0
        if station:
            missing = np.ones(result.shape, dtype=bool)
            for owner in (satellite.owner, satellite.owner[0], ""):
                key = _Key(owner, station.upper(), "OSB", satellite.obs1, "")
                if key not in self._groups:
                    continue
                values = self._values(stamps, key, wavelength_m)
                use = missing & np.isfinite(values)
                result[use] += values[use]
                missing &= ~use
                if not missing.any():
                    break
        return result


def get_bias(
    records: list[dict[str, Any]] | BiasIndex,
    *,
    prn: str = "",
    station: str = "",
    system: str = "",
    obs1: str,
    obs2: str = "",
    epoch: TimeBound | None = None,
    bias_type: str | None = None,
    wavelength_m: float | None = None,
) -> float | None:
    """Return a signed Bias-SINEX estimate in metres, or None if unavailable.

    Select an exact scope using ``prn`` for a satellite, ``system`` for a
    constellation, ``station`` and ``system`` for a receiver, or ``station``
    and ``prn`` for a satellite-specific receiver bias. An unqualified
    station matches only legacy records with no constellation. This
    prevents a different constellation's receiver bias from being used.

    One observable selects OSB. Two select DSB in the published order,
    unless ``bias_type="ISB"`` is specified. With no epoch, use the first
    matching estimate as published. See :class:`BiasIndex` for overlap and
    time-system handling. Units ns and m are converted to metres. A phase
    OSB in cycles uses the constellation's carrier wavelength. Supply a
    positive ``wavelength_m`` for channel-dependent GLONASS signals, custom
    carriers or a phase combination. Unrecognized units raise ValueError.

    Construct a :class:`BiasIndex` once for repeated queries.
    """
    key = _key(prn, station, system, obs1, obs2, bias_type)
    if isinstance(records, BiasIndex):
        entries = records._groups.get(key, ())
    else:
        # A one-off query needs only its matching key, even on a day
        # with thousands of unrelated station or phase records.
        matches = []
        for row in records:
            if row["obs1"].upper() == key.obs1 and _record_key(row) == key:
                matches.append(_interval(row))
                if epoch is None:
                    break
        entries = matches
    return _scalar_bias(entries, key, epoch, wavelength_m)


def _satellite_key(prn: str, obs_code: str) -> _Key:
    if len(prn) != 3 or not prn[0].isalpha() or not prn[1:].isdigit():
        raise ValueError("OSB combination requires a satellite PRN")
    return _key(prn, "", "", obs_code, "", "OSB")


def _osb_scalar(
    records: list[dict[str, Any]] | BiasIndex,
    epoch: TimeBound | None,
    prn: str,
    obs_code: str,
    station: str,
    wavelength_m: float | None,
) -> float:
    satellite = _satellite_key(prn, obs_code)
    total = get_bias(records, prn=prn, obs1=obs_code, epoch=epoch, wavelength_m=wavelength_m) or 0.0
    if station:
        for owner in (satellite.owner, satellite.owner[0], ""):
            rx = get_bias(
                records,
                prn=owner,
                station=station,
                obs1=obs_code,
                epoch=epoch,
                wavelength_m=wavelength_m,
            )
            if rx is not None:
                total += rx
                break
    return total


def correct_pseudorange(
    pseudorange_m: float,
    *,
    prn: str,
    obs_code: str,
    records: list[dict[str, Any]] | BiasIndex,
    epoch: TimeBound | None = None,
    station: str = "",
) -> float:
    """Subtract the satellite and optional receiver OSBs from a raw range.

    Bias-SINEX 1.00 equations 3c and 5 define an unbiased observation as
    the measured value minus the sum of the two signed biases. Earlier
    versions added these biases, so remove any manual sign reversal used
    to compensate. Provide only biases consistent with the clock product.

    Use :meth:`BiasIndex.osb_m` for a full arc. See that method for station
    scope priority and handling of missing contributions. Differential
    biases (DSB) never substitute for observable-specific ones (OSB).
    """
    return pseudorange_m - _osb_scalar(records, epoch, prn, obs_code, station, None)


# ---------------------------------------------------------------------------
# Legacy CODE DCB (AIUB) reader
# ---------------------------------------------------------------------------
#
# Before the SINEX-BIAS format (~2017), AIUB / CODE published *monthly*
# DCB files in a fixed-column ASCII format:
#
#     P1P2YYMM.DCB  -- P1 - P2 differential code biases (the main one)
#     P1C1YYMM.DCB  -- P1 - C1
#     P2C2YYMM.DCB  -- P2 - C2
#
# A single file usually carries multiple sections (satellite + station
# blocks per bias type). Each data line is:
#
#     PRN_or_STATION(cols 1-20)  VALUE_NS(cols 21-35)  RMS_NS(cols 36-50)
#
# The header above the data identifies which bias-pair the section is
# (e.g. ``P1-P2 DIFFERENTIAL CODE BIASES``). This reader returns records
# in the same shape as :func:`read_bsx`. Query both DSB observables
# explicitly. A difference between two delays does not determine either
# absolute delay needed for an OSB range correction.

#: Translation table: CODE's "P1/P2/C1/C2" -> RINEX-3 observation codes.
_CODE_OBS_TO_RNX3: dict[str, str] = {
    "P1": "C1W",
    "P2": "C2W",
    "C1": "C1C",
    "C2": "C2C",
}


def _detect_dcb_pair(line: str) -> tuple[str, str] | None:
    """Return the (obs1, obs2) RINEX-3 codes implied by a section header,
    or None if the line is not a recognised header."""
    upper = line.upper()
    for tag in ("P1-P2", "P1-C1", "P2-C2", "P1P2", "P1C1", "P2C2"):
        if tag in upper:
            tag = tag.replace("-", "")
            a, b = tag[:2], tag[2:]
            return _CODE_OBS_TO_RNX3.get(a, ""), _CODE_OBS_TO_RNX3.get(b, "")
    return None


def _month_window(year: int, month: int) -> tuple[datetime, datetime]:
    """Return the (start, end) validity window for a monthly DCB file
    as UTC datetimes covering the whole calendar month."""
    start = datetime(year, month, 1, tzinfo=UTC)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=UTC) - timedelta(seconds=1)
    else:
        end = datetime(year, month + 1, 1, tzinfo=UTC) - timedelta(seconds=1)
    return start, end


def read_code_dcb(
    path,
    *,
    year: int | None = None,
    month: int | None = None,
) -> list[dict[str, Any]]:
    """Parse an AIUB CODE monthly DCB file into bias records.

    Each record matches the shape returned by :func:`read_bsx`, with
    ``bias_type="DSB"`` (every CODE DCB is differential), and the
    ``obs1`` / ``obs2`` translated to RINEX-3 codes via
    :data:`_CODE_OBS_TO_RNX3`.

    Parameters
    ----------
    path:
        Path to the (already-decompressed) ``.DCB`` text file.
    year, month:
        Optional year + month for the record's validity window. If
        omitted, an attempt is made to infer them from the filename
        suffix (``P1P2YYMM.DCB``); failing that the window is left at
        an open ``(1900, 2099)`` range.

    Returns
    -------
    list[dict]
        Differential records for :func:`get_bias` with two observables.
    """
    path = Path(path)
    text = path.read_text(errors="ignore")

    # Validity window: explicit args > filename suffix > open range.
    if year is None or month is None:
        stem = path.stem.upper()
        if len(stem) >= 8 and stem[:4] in ("P1P2", "P1C1", "P2C2"):
            try:
                yy = int(stem[4:6])
                mm = int(stem[6:8])
                yr = 2000 + yy if yy < 90 else 1900 + yy
                if 1 <= mm <= 12:
                    year, month = yr, mm
            except ValueError:
                pass
    if year is not None and month is not None:
        start, end = _month_window(int(year), int(month))
    else:
        start = datetime(1900, 1, 1, tzinfo=UTC)
        end = datetime(2099, 12, 31, 23, 59, 59, tzinfo=UTC)

    out: list[dict[str, Any]] = []
    current_pair: tuple[str, str] | None = None
    for raw in text.splitlines():
        if not raw.strip() or raw.startswith("*"):
            continue
        pair = _detect_dcb_pair(raw)
        if pair is not None:
            current_pair = pair
            continue
        if current_pair is None:
            continue
        # Data line: first 4 chars hold a satellite PRN like "G01"
        # (possibly followed by 16 chars of station/site description),
        # or a 4-char station code followed by a longer name. The
        # value (ns) and RMS (ns) follow after a wide space block.
        tokens = raw.split()
        if len(tokens) < 2:
            continue
        ident = tokens[0]
        try:
            value_ns = float(tokens[-2])
        except (ValueError, IndexError):
            try:
                value_ns = float(tokens[-1])
            except ValueError:
                continue
        is_prn = len(ident) == 3 and ident[0] in "GREJCIS" and ident[1:].isdigit()
        record = {
            "bias_type": "DSB",
            "prn": ident if is_prn else "",
            "station": "" if is_prn else ident,
            "obs1": current_pair[0],
            "obs2": current_pair[1],
            "start": start,
            "end": end,
            "unit": "ns",
            "value": value_ns,
        }
        out.append(record)
    return out


__all__ = ["BiasIndex", "correct_pseudorange", "get_bias", "read_bsx", "read_code_dcb"]
