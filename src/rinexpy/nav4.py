"""Read RINEX 4 navigation records delimited by ``>`` message headers.

The source in a record header can identify a constellation or a particular
satellite. The epoch of a system message (STO, EOP or ION) starts in
column 5. EPH records repeat the PRN on the epoch line.

References
----------
IGS/RTCM RINEX 4.02, sections 5.4, 8.3 and 8.4, especially Tables A33-A41.
https://files.igs.org/pub/data/format/rinex_4.02.pdf
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

from ._io import opener
from ._time import parse_nav3_epoch
from ._types import FileLike

log = logging.getLogger(__name__)
_KINDS = ("EPH", "STO", "EOP", "ION")
# Number of data lines including the clock epoch, excluding the > header.
_EPH_LINES = {
    "LNAV": 8,
    "INAV": 8,
    "FNAV": 8,
    "D1": 8,
    "D2": 8,
    "FDMA": 5,
    "SBAS": 4,
    "CNAV": 9,
    "CNV1": 10,
    "CNV2": 10,
    "CNV3": 9,
    "L1NV": 9,
    "L1OC": 9,
    "L3OC": 9,
}


class _Header(NamedTuple):
    kind: str
    source: str
    message: str
    subtype: str


def _blocks(stream: Iterable[str], kinds: frozenset[str]) -> Iterator[tuple[_Header, list[str]]]:
    """Never consume the next message to complete a truncated one."""
    header = None
    lines: list[str] = []
    for line in stream:
        if line.startswith(">"):
            if header is not None:
                yield header, lines
            header = None
            parts = line[1:].split(maxsplit=3)
            if len(parts) < 3 or parts[0] not in kinds:
                continue
            source = parts[1]
            if len(source) != 1 and (len(source) != 3 or not source[1:].isdigit()):
                continue
            header = _Header(parts[0], source, parts[2], parts[3].strip() if len(parts) > 3 else "")
            lines = []
        elif header is not None and line[0] not in "\r\n":
            lines.append(line.rstrip("\r\n"))
    if header is not None:
        yield header, lines


def _sv(header: _Header, line: str) -> str | None:
    """Resolve a PRN and check the repeated identifier on EPH records."""
    src = header.source
    if not line[:3].strip():
        if header.kind == "EPH":
            raise ValueError("missing EPH satellite identifier")
        return src if len(src) == 3 else None
    sv = line[:3].replace(" ", "0")
    if not sv.startswith(src) or not sv[1:].isdigit():
        raise ValueError(f"inconsistent satellite identifiers {src!r}, {sv!r}")
    return sv


def _check_size(lines: list[str], expected: int) -> None:
    if len(lines) != expected:
        raise ValueError(f"expected {expected} lines, received {len(lines)}")


def _fields(line: str, count: int, *, start: int = 4) -> list[float]:
    """Read numeric fields using column offsets, including adjacent signs."""
    if not line[start:].strip():
        raise ValueError("missing numeric fields")
    raw = line.replace("D", "E").replace("d", "e")
    return [float(raw[i : i + 19].strip() or "0") for i in range(start, start + 19 * count, 19)]


def _sto(lines: list[str], legacy: bool) -> dict[str, Any]:
    _check_size(lines, 2)
    epoch = lines[0]
    row = _fields(lines[1], 4)
    if legacy:
        # Older rinexpy examples used an explicit PRN on the epoch line
        # and wrote an A0, A1, reference time, week quartet.
        return {
            "utc_id": epoch[23:].strip(),
            "A0_s": row[0],
            "A1_s_per_s": row[1],
            "T_t_s": row[2],
            "W_t_weeks": int(row[3]),
        }
    return {
        "offset_type": epoch[24:42].strip(),
        "sbas_id": epoch[43:61].strip(),
        "utc_id": epoch[62:80].strip(),
        "transmission_time_s": row[0],
        "A0_s": row[1],
        "A1_s_per_s": row[2],
        "A2_s_per_s2": row[3],
    }


def _eop(lines: list[str], legacy: bool) -> dict[str, Any]:
    _check_size(lines, 4 if legacy else 3)
    if legacy:
        x, y = _fields(lines[1], 3), _fields(lines[2], 3)
    else:
        # The Y row has an unused 19-character first column.
        x, y = _fields(lines[0], 3, start=23), _fields(lines[1], 3, start=23)
    ut1 = _fields(lines[-1], 4)
    return {
        "PM_X_arcsec": x[0],
        "PM_X_dot_arcsec_per_day": x[1],
        "PM_X_acc_arcsec_per_day2": x[2],
        "PM_Y_arcsec": y[0],
        "PM_Y_dot_arcsec_per_day": y[1],
        "PM_Y_acc_arcsec_per_day2": y[2],
        "T_EOP_s" if legacy else "transmission_time_s": ut1[0],
        "dUT1_s": ut1[1],
        "dUT1_dot_s_per_day": ut1[2],
        "dUT1_acc_s_per_day2": ut1[3],
    }


def _legacy_ion(header: _Header, lines: list[str]) -> dict[str, Any]:
    """Retain the original PRN-prefixed, explicit model-name input format."""
    model = (lines[0][23:].strip() or header.message).upper()
    rows = [_fields(line, 4) for line in lines[1:]]
    if model.startswith("KLOB"):
        _check_size(lines, 4)
        return {"model": model, "alpha": rows[0], "beta": rows[1], "region_code": int(rows[2][0])}
    if model.startswith("NEQ"):
        _check_size(lines, 2)
        a0, a1, a2, region = rows[0]
        return {"model": model, "a_i0": a0, "a_i1": a1, "a_i2": a2, "region_code": int(region)}
    if model.startswith("BDGIM"):
        _check_size(lines, 4)
        return {"model": model, "alpha": rows[0] + rows[1] + rows[2][:1]}
    return {"model": model, "raw_rows": rows}


def _navic_ion(subtype: str, lines: list[str], issue: float) -> dict[str, Any]:
    """Read regional NavIC L1NV model parameters (RINEX 4.02 A38-A39)."""
    if subtype == "KLOB":
        _check_size(lines, 4)
        bounds = _fields(lines[3], 4)
        return {
            "model": "KLOB",
            "IODK": int(issue),
            "alpha": _fields(lines[1], 4),
            "beta": _fields(lines[2], 4),
            "longitude_bounds_deg": bounds[:2],
            "latitude_bounds_deg": bounds[2:],
        }
    _check_size(lines, 7)
    regions = []
    for i in (1, 3, 5):
        row = _fields(lines[i], 4)
        bounds = _fields(lines[i + 1], 4)
        regions.append(
            {
                "a_i0": row[0],
                "a_i1": row[1],
                "a_i2": row[2],
                "IDF": int(row[3]),
                "longitude_bounds_deg": bounds[:2],
                "modip_bounds_deg": bounds[2:],
            }
        )
    return {"model": "NEQN", "IODN": int(issue), "regions": regions}


def _ion(header: _Header, lines: list[str]) -> dict[str, Any]:
    system = header.source[0]
    msg = header.message
    first = _fields(lines[0], 3, start=23)
    if system == "I" and msg == "L1NV" and header.subtype in {"KLOB", "NEQN"}:
        return _navic_ion(header.subtype, lines, first[0])
    if system == "R" and msg == "LXOC":
        _check_size(lines, 1)
        return {"model": "LXOC", "c_A": first[0], "c_F10_7": first[1], "c_Ap": first[2]}
    if (system in {"G", "J", "I"} and msg in {"LNAV", "CNVX"}) or (system == "C" and msg == "D1D2"):
        _check_size(lines, 3)
        row = _fields(lines[1], 4)
        return {"model": "KLOB", "alpha": first + row[:1], "beta": row[1:] + _fields(lines[2], 1)}
    if system == "E" and msg in {"IFNV", "LEG"}:
        _check_size(lines, 2)
        return {
            "model": "NEQG",
            "a_i0": first[0],
            "a_i1": first[1],
            "a_i2": first[2],
            "disturbance_flags": int(_fields(lines[1], 1)[0]),
        }
    if system == "C" and msg == "CNVX":
        _check_size(lines, 3)
        return {"model": "BDGIM", "alpha": first + _fields(lines[1], 4) + _fields(lines[2], 2)}
    return {"model": msg, "raw_rows": [first] + [_fields(row, 4) for row in lines[1:]]}


def _decode(header: _Header, lines: list[str]) -> dict[str, Any]:
    if not lines:
        raise ValueError("missing epoch")
    head = lines[0]
    result: dict[str, Any] = {
        "type": header.kind,
        "system": header.source[0],
        "sv": _sv(header, head),
        "message_type": header.message,
        "epoch": parse_nav3_epoch(head),
    }
    if header.subtype:
        result["message_subtype"] = header.subtype
    legacy = bool(head[:3].strip())
    if header.kind == "EPH":
        expected = _EPH_LINES.get(header.message)
        if expected is not None:
            _check_size(lines, expected)
        raw = head[23:] + "".join(line[4:] for line in lines[1:])
        result["raw_data"] = raw.replace("D", "E").replace("d", "e")
    elif header.kind == "STO":
        result.update(_sto(lines, legacy))
    elif header.kind == "EOP":
        result.update(_eop(lines, legacy))
    elif header.kind == "ION":
        result.update(_legacy_ion(header, lines) if legacy else _ion(header, lines))
    return result


def iter_nav4_records(
    fn: FileLike, *, kinds: Iterable[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Stream RINEX 4 messages in their original order.

    Parameters
    ----------
    fn:
        A RINEX 4 navigation path or an open text stream.
    kinds:
        A message class or iterable drawn from EPH, STO, EOP and ION.
        By default all four classes are included. Filtering to system
        messages avoids allocating or decoding the ephemeris bodies.

    Yields
    ------
    dict
        Each record has ``type``, ``system``, ``sv``, ``message_type``, and
        ``epoch``. A constellation-wide message has ``sv=None``. If present,
        the RINEX 4.02 subtype is in ``message_subtype``. Malformed records
        are logged and skipped at the next header.

    Raises
    ------
    ValueError
        If an unsupported message class is requested.
    """
    if isinstance(kinds, str):
        kinds = [kinds]
    wanted = frozenset(_KINDS if kinds is None else kinds)
    if not wanted.issubset(_KINDS):
        raise ValueError(f"unknown NAV 4 message class: {wanted.difference(_KINDS)}")
    with opener(fn) as f:
        for line in f:
            if "END OF HEADER" in line:
                break
        for header, lines in _blocks(f, wanted):
            try:
                record = _decode(header, lines)
            except (OverflowError, ValueError) as exc:
                log.warning("skipping invalid %s %s: %s", header.kind, header.source, exc)
                continue
            yield record


def load_nav4(fn: FileLike) -> dict[str, list[dict[str, Any]]]:
    """Group RINEX 4 EPH, STO, EOP and ION navigation records.

    Parameters
    ----------
    fn:
        A RINEX 4 navigation path or an open text stream.

    Returns
    -------
    dict
        Lists by record class. EPH retains all clock and orbit fields in
        ``raw_data``. STO separates the time-system pair (``offset_type``)
        and UTC proxy (``utc_id``) from transmission time and polynomial
        coefficients. EOP returns polar motion in arcseconds and dUT1 in
        seconds, with derivatives per day. ION identifies the model from
        the constellation and message type. RINEX 4.02 models include
        NavIC L1NV regional Klobuchar and NeQuick-N (three ``regions``),
        and GLONASS CDMA LXOC. See :func:`iter_nav4_records`
        for the common fields.
    """
    out: dict[str, list[dict[str, Any]]] = {kind: [] for kind in _KINDS}
    for record in iter_nav4_records(fn):
        out[record["type"]].append(record)
    return out


__all__ = ["iter_nav4_records", "load_nav4"]
