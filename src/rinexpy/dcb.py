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
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from ._io import opener
from ._types import FileLike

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


def get_bias(
    records: list[dict[str, Any]],
    *,
    prn: str = "",
    station: str = "",
    obs1: str,
    obs2: str = "",
    epoch: datetime | None = None,
) -> float | None:
    """Look up a bias value for one (PRN/station, obs1, obs2, epoch).

    Returns the bias in **meters** (converted from nanoseconds via the
    speed of light). For OSB records ``obs2`` is left empty; for DSB
    records both are needed. If no matching record covers the epoch,
    returns ``None``.

    Parameters
    ----------
    records:
        Output of :func:`read_bsx`.
    prn:
        Satellite PRN, e.g. ``"G05"``. Leave empty to match receiver
        records only.
    station:
        4-character station code. Leave empty to match satellite
        records only.
    obs1, obs2:
        RINEX-3 observation codes (e.g. ``"C1W"``, ``"C2W"``).
    epoch:
        Observation epoch. If ``None``, the first record matching the
        identifiers is returned regardless of time.

    Returns
    -------
    float or None
        Bias as a range correction in meters, or ``None`` if no record
        matches.
    """
    if epoch is not None and epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=UTC)
    for r in records:
        if prn and r["prn"] != prn:
            continue
        if station and r["station"] != station:
            continue
        if r["obs1"] != obs1 or r["obs2"] != obs2:
            continue
        if epoch is not None and (
            (r["start"] is not None and epoch < r["start"])
            or (r["end"] is not None and epoch > r["end"])
        ):
            continue
        val_ns = r["value"]
        if r["unit"] == "ns":
            return val_ns * C_M_PER_S * 1e-9
        elif r["unit"] in ("m", "metres", "meters"):
            return val_ns
        else:
            # Unknown unit: best-effort treat as ns.
            return val_ns * C_M_PER_S * 1e-9
    return None


def correct_pseudorange(
    pseudorange_m: float,
    *,
    prn: str,
    obs_code: str,
    records: list[dict[str, Any]],
    epoch: datetime | None = None,
    station: str = "",
) -> float:
    """Subtract satellite (and optional receiver) OSB bias from a pseudorange.

    OSB sign convention (IGS): the published bias value is **added** to
    the raw observation to obtain the bias-corrected observation. This
    function therefore returns ``pseudorange_m + b_sv + b_rx`` where
    ``b_sv`` is the satellite OSB and ``b_rx`` is the receiver OSB
    (the latter only included when ``station`` is given and a matching
    record exists).
    """
    b_sv = get_bias(records, prn=prn, obs1=obs_code, epoch=epoch) or 0.0
    b_rx = 0.0
    if station:
        b_rx = get_bias(records, station=station, obs1=obs_code, epoch=epoch) or 0.0
    return pseudorange_m + b_sv + b_rx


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
# in the same shape as :func:`read_bsx`, so callers can pass them
# straight to :func:`get_bias` / :func:`correct_pseudorange` and to
# ``ppp_solve(dcb_records=...)`` / ``spp_solve(dcb_records=...)``.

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
        Bias records compatible with :func:`get_bias` /
        :func:`correct_pseudorange`.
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


__all__ = ["correct_pseudorange", "get_bias", "read_bsx", "read_code_dcb"]
