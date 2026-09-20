"""Differential code biases in IONEX auxiliary blocks.

IONEX 1.0 Appendix B defines the signed satellite bias and fixed-width
record. CODE also publishes receiver biases with observable labels in
COMMENT records. These labels can differ from the satellite labels.

https://files.igs.org/pub/data/format/ionex1.pdf#page=14
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC
from typing import Any

from ._io import opener
from ._types import FileLike
from .ionex import _parse_epoch

_SYSTEMS = {
    "GPS": "G",
    "GLONASS": "R",
    "GALILEO": "E",
    "BEIDOU": "C",
    "QZSS": "J",
    "IRNSS": "I",
    "SBAS": "S",
}
_SCOPE = str | tuple[str, str]
_PAIR = tuple[str, str]
_CODE = re.compile(r"C[1-9][A-Z]?|P[12]")
_RECEIVER = re.compile(r"([A-Z0-9]{4})\s+([A-Z0-9]{9})?\s*\(([A-Z])\)")
_AUX_NAME = "DIFFERENTIAL CODE BIASES"


def _validate_pair(pair: _PAIR) -> _PAIR:
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or pair[0] == pair[1]
        or any(not isinstance(code, str) or not _CODE.fullmatch(code) for code in pair)
    ):
        raise ValueError(f"expected two distinct RINEX code observables, got {pair!r}")
    return pair


def _reference(text: str) -> tuple[_SCOPE, str, _PAIR]:
    """Parse CODE's explicit satellite-system or receiver declaration."""
    name, _, values = text.removeprefix("Reference observables for ").partition(":")
    first, _, second = values.partition("-")
    pair = _validate_pair((first.strip(), second.strip()))
    name = name.strip()
    receiver = _RECEIVER.fullmatch(name)
    if receiver:
        station, domes, system = receiver.groups()
        return (system, station), domes or "", pair
    system = _SYSTEMS.get(name, name)
    if not re.fullmatch("[A-Z]", system):
        raise ValueError(f"unknown IONEX bias reference {name!r}")
    return system, "", pair


def _decode_bias(
    line: str,
    receiver: bool,
    references: dict[_SCOPE, tuple[str, _PAIR]],
    defaults: Mapping[_SCOPE, _PAIR],
) -> dict[str, Any]:
    # Appendix B permits a blank system in the GPS satellite field.
    system = line[3] if receiver else line[3].strip() or "G"
    if not re.fullmatch("[A-Z]", system):
        raise ValueError("invalid constellation in IONEX bias")
    scope: _SCOPE
    if receiver:
        # CODE extension: 3X,A1,2X,A4,1X,A9,6X,2F10.3.
        station, domes = line[6:10], line[11:20].strip()
        if not re.fullmatch("[A-Z0-9]{4}", station) or (
            domes and not re.fullmatch("[A-Z0-9]{9}", domes)
        ):
            raise ValueError("invalid receiver in IONEX bias")
        prn, scope, offset = system, (system, station), 26
    else:
        station = domes = ""
        number = line[4:6].strip()
        if not re.fullmatch("[0-9]{1,2}", number) or not int(number):
            raise ValueError("invalid PRN in IONEX bias")
        prn, scope, offset = system + number.zfill(2), system, 6
    if scope in references:
        identifier, pair = references[scope]
        if identifier != domes:
            raise ValueError(f"IONEX bias monument mismatch for {scope}")
    elif scope in defaults:
        pair = _validate_pair(defaults[scope])
    else:
        raise ValueError(f"missing IONEX reference observables for {scope!r}, supply default_pairs")

    bias = float(line[offset : offset + 10])
    rms = line[offset + 10 : offset + 20].strip()
    sigma = float(rms) if rms else math.nan
    if not math.isfinite(bias) or (rms and (not math.isfinite(sigma) or sigma < 0)):
        raise ValueError("invalid IONEX bias or RMS")
    row = {
        "bias_type": "DSB",
        "svn": "",
        "prn": prn,
        "station": station,
        "obs1": pair[0],
        "obs2": pair[1],
        "unit": "ns",
        "value": bias,
        "stddev": sigma,
        "time_system": "UTC",
    }
    if domes:
        row["domes"] = domes
    return row


def read_ionex_dcb(
    fn: FileLike, *, default_pairs: Mapping[_SCOPE, _PAIR] | None = None
) -> list[dict[str, Any]]:
    """Read the satellite and station DCBs from an IONEX header.

    The result is a list of signed DSB records for :class:`BiasIndex`.
    Values and RMS are in ns. A blank RMS becomes NaN. The inclusive
    validity bounds are the first and last map epochs in UTC. A product
    without a differential-code-bias block returns an empty list.

    CODE's reference comments specify the exact code pair separately
    for each constellation and each station. Satellite and receiver pairs
    need not agree. For products without such labels, pass independently
    verified pairs in ``default_pairs``, keyed by constellation for satellites
    or by (constellation, station) for receivers. For example,
    ``{"G": ("C1W", "C2W"), ("G", "ABCD"): ("C1C", "C2W")}``.
    Defaults never override published pairs. Missing labels raise ValueError.

    For a matching observable pair the signed bias in metres is subtracted
    from the observed first-minus-second code difference. Use both the
    satellite and receiver contributions when correcting an entire link.
    """
    rows = []
    first = last = None
    block = None
    references: dict[_SCOPE, tuple[str, _PAIR]] = {}
    defaults = {} if default_pairs is None else default_pairs
    with opener(fn) as stream:
        for line in stream:
            label, value = line[60:].strip(), line[:60].strip()
            if label == "END OF HEADER":
                if block is not None:
                    raise ValueError("missing IONEX END OF AUX DATA")
                break
            if label == "EPOCH OF FIRST MAP":
                first = _parse_epoch(line).replace(tzinfo=UTC)
            elif label == "EPOCH OF LAST MAP":
                last = _parse_epoch(line).replace(tzinfo=UTC)
            elif label == "START OF AUX DATA":
                if block is not None:
                    raise ValueError("nested IONEX auxiliary blocks")
                block = value
                references.clear()
            elif label == "END OF AUX DATA":
                if block is None or (value and block != value):
                    raise ValueError("mismatched IONEX END OF AUX DATA")
                block = None
            elif block == _AUX_NAME:
                if label == "COMMENT" and value.startswith("Reference observables for "):
                    scope, domes, pair = _reference(value)
                    if references.setdefault(scope, (domes, pair)) != (domes, pair):
                        raise ValueError(f"conflicting IONEX bias references for {scope}")
                elif label in ("PRN / BIAS / RMS", "STATION / BIAS / RMS"):
                    rows.append(
                        _decode_bias(line, label.startswith("STATION"), references, defaults)
                    )
            elif block is None and label in ("PRN / BIAS / RMS", "STATION / BIAS / RMS"):
                raise ValueError("IONEX bias outside auxiliary block")
        else:
            raise ValueError("missing IONEX END OF HEADER")
    if rows:
        if first is None or last is None or first > last:
            raise ValueError("IONEX biases require valid first and last map epochs")
        for row in rows:
            row.update(start=first, end=last)
    return rows
