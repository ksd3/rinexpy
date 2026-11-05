"""Carrier phase alignment records in RINEX 3 observation files.

The corrections describe how the recorded phases were generated. They
must never be added to measurements when reading or rewriting the file.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import xarray as xr

_LABEL = "SYS / PHASE SHIFT"
# The plural spelling occurs in receiver exports including the gAGE samples.
_SHIFT_LABELS = {_LABEL, "SYS / PHASE SHIFTS"}
log = logging.getLogger(__name__)

# System, phase code, PRN (or * for all). An empty system table means
# unknown alignment. A blank per-code correction denotes a reference.
_Assignments = dict[str, float | None]
_PhaseTable = dict[str, dict[str, _Assignments]]


def _record(line: str) -> str:
    if len(line) > 60 or not line.isascii() or not line.isprintable():
        raise ValueError(f"invalid {_LABEL} record")
    return line.ljust(60)


def _satellites(line: str, system: str) -> list[str]:
    labels = []
    for start in range(18, 58, 4):
        field = line[start : start + 4]
        if not field.strip():
            continue
        number = field[2:].strip()
        if field[:2] != " " + system or not number.isdigit() or int(number) == 0:
            raise ValueError(f"invalid {_LABEL} satellite {field!r} for {system}")
        labels.append(f"{system}{int(number):02d}")
    if line[58:].strip():
        raise ValueError(f"trailing text in {_LABEL}")
    return labels


def _insert(
    values: _Assignments, labels: list[str], correction: float | None, system: str, code: str
) -> None:
    """Allow disjoint subsets of a constellation to have different corrections."""
    message = f"conflicting {_LABEL} corrections for {system} {code}"
    if "*" in values:
        if values["*"] != correction:
            raise ValueError(message)
    elif labels:
        for sv in labels:
            if values.setdefault(sv, correction) != correction:
                raise ValueError(f"{message} on {sv}")
    else:
        if any(value != correction for value in values.values()):
            raise ValueError(message)
        values.clear()
        values["*"] = correction


def _phase_code(field: str) -> str:
    # A number of 3.03 receiver exports (e.g. CEBR and KOUR) report
    # just the band and attribute in this three-character field.
    short = field.strip()
    return "L" + short if re.fullmatch("[0-9][A-Z0-9]", short) else field


def _parse_shifts(raw: object) -> _PhaseTable:
    """Decode RINEX 3.05 Table A2, including 18X continuation records."""
    if not isinstance(raw, str):
        raise ValueError(f"{_LABEL} must contain text records")
    shifts: _PhaseTable = {}
    rows = iter(raw.split("\n"))
    for row in rows:
        if not row.strip():
            continue
        line = _record(row)
        system = line[0]
        if not "A" <= system <= "Z" or line[1] != " ":
            raise ValueError(f"invalid {_LABEL} system or orphan continuation")
        codes = shifts.setdefault(system, {})
        if not line[2:].strip():
            continue
        code = _phase_code(line[2:5])
        if not re.fullmatch("L[0-9][A-Z0-9]", code) or line[5] != " " or line[14:16].strip():
            raise ValueError(f"invalid {_LABEL} phase record for {system}")
        value = line[6:14].strip()
        if value and not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]{0,5})?|\.[0-9]{1,5})", value):
            raise ValueError(f"invalid {_LABEL} correction {value!r}")
        correction = float(value) if value else None
        if correction is not None and len(f"{correction:8.5f}") != 8:
            raise ValueError(f"{_LABEL} exceeds F8.5 width")
        number = line[16:18].strip() or "0"
        if not number.isdigit():
            raise ValueError(f"invalid {_LABEL} satellite count")
        count = int(number)
        labels = _satellites(line, system)
        while len(labels) < count:
            cont = _record(next(rows, ""))
            # Some receivers repeat a zero in the count field on continuations.
            if cont[:16].strip() or cont[16:18].strip() not in ("", "0", "00"):
                raise ValueError(f"missing {_LABEL} continuation")
            extra = _satellites(cont, system)
            if not extra:
                raise ValueError(f"missing {_LABEL} satellites")
            labels.extend(extra)
        if len(labels) != count or len(set(labels)) != count:
            raise ValueError(f"inconsistent {_LABEL} satellite list")
        _insert(codes.setdefault(code, {}), labels, correction, system, code)
    return shifts


def _header_shifts(records: list[str], fields: Mapping[str, Sequence[str]]) -> str:
    """Keep valid signals when a receiver emits an incorrect satellite count."""
    try:
        shifts = _parse_shifts("\n".join(records))
    except ValueError:
        # A damaged annotation cannot justify altering measured phases.
        # Reject every assignment for the damaged code, even if only one
        # subset is malformed, but keep unrelated signals and systems.
        groups: dict[str, list[str]] = {}
        group = ""
        for row in records:
            if row[:1] != " ":
                group = row[:1] + " " + _phase_code(row[2:5])
            groups.setdefault(group, []).append(row)
        shifts = {}
        for group, block in groups.items():
            try:
                valid = _parse_shifts("\n".join(block))
            except ValueError as exc:
                log.warning("ignoring invalid %s metadata for %s: %s", _LABEL, group, exc)
                continue
            for system, codes in valid.items():
                shifts.setdefault(system, {}).update(codes)
    return "\n".join(_shift_lines(shifts, fields))


def _shift_lines(
    shifts: _PhaseTable, fields: Mapping[str, Sequence[str]] | None = None
) -> Iterator[str]:
    """Emit normalized records for the selected systems and phase codes."""
    for system, phases in shifts.items():
        allowed = fields.get(system, ()) if fields is not None else None
        if not phases and (allowed is None or any(code.startswith("L") for code in allowed)):
            yield system
        for code, assignments in phases.items():
            if allowed is not None and code not in allowed:
                continue
            groups: dict[float | None, list[str]] = {}
            for sv, value in assignments.items():
                groups.setdefault(value, []).append(sv)
            for correction, labels in groups.items():
                value_field = " " * 8 if correction is None else f"{correction:8.5f}"
                prefix = f"{system} {code} {value_field}"
                if labels == ["*"]:
                    yield prefix.rstrip()
                else:
                    prefix += f"  {len(labels):02d}"
                    for start in range(0, len(labels), 10):
                        yield prefix + "".join(f" {sv}" for sv in labels[start : start + 10])
                        prefix = " " * 18


def _export_shifts(
    raw: object,
    fields: Mapping[str, Sequence[str]],
    satellites: set[str],
    bds_renames: Mapping[str, str],
) -> Iterator[str]:
    """Write only selected 3.05 corrections, preserving unknown alignment explicitly."""
    shifts = _parse_shifts(raw)
    original = {target: source for source, target in bds_renames.items()}
    selected: _PhaseTable = {}
    for system, codes in fields.items():
        for code in codes:
            if not code.startswith("L"):
                continue
            # Section 5.2.12 specifies a system-only record when the
            # alignment is unknown. Never invent a zero correction.
            group = selected.setdefault(system, {})
            key = original.get(code, code) if system == "C" else code
            assignments = shifts.get(system, {}).get(key, {})
            relevant = {
                sv: value for sv, value in assignments.items() if sv == "*" or sv in satellites
            }
            # The empty list would mean all satellites on disk.
            if relevant:
                group[code] = relevant
    yield from _shift_lines(selected, fields)


def _rename_bds_shifts(raw: object, renames: Mapping[str, str]) -> str:
    """Match the RINEX 3.02 B1 rename when joining mixed revisions."""
    shifts = _parse_shifts(raw)
    if "C" in shifts:
        shifts["C"] = {renames.get(k, k): v for k, v in shifts["C"].items()}
    return "\n".join(_shift_lines(shifts))


def _joined_shifts(sources: list[tuple[xr.Dataset, frozenset[str] | None]]) -> str:
    """Only report corrections consistent across every file observing an SV."""
    records = [part.attrs.get("phase_shifts", "") for part, _ in sources]
    if not records:
        return ""
    if all(text == records[0] for text in records):
        return records[0]
    tables = [_parse_shifts(text) for text in records]
    combined: _PhaseTable = {system: {} for table in tables for system in table}
    changed = []
    for system in combined:
        signals = sorted({code for table in tables for code in table.get(system, {})})
        for code in signals:
            known: _Assignments = {}
            unknown: set[str] = set()
            for (part, satellites), table in zip(sources, tables):
                if code not in part or system not in part.variables[code].attrs.get(
                    "systems", system
                ):
                    continue
                if satellites is None:
                    # Without SV labels the scope of a change is unknown.
                    known.clear()
                    changed.append(f"{system} {code}")
                    break
                assignments = table.get(system, {}).get(code, {})
                for sv in satellites:
                    if not sv.startswith(system):
                        continue
                    key = "*" if "*" in assignments else sv
                    if (
                        key not in assignments
                        or known.setdefault(sv, assignments[key]) != assignments[key]
                    ):
                        unknown.add(sv)
            if known.keys() & unknown:
                changed.append(f"{system} {code}")
            stable = {sv: known[sv] for sv in sorted(known.keys() - unknown)}
            if stable:
                combined[system][code] = stable
    if changed:
        log.warning(
            "%s varies or is incomplete for %s. Affected corrections are unknown. "
            "Recorded phase values are unchanged.",
            _LABEL,
            ", ".join(changed),
        )
    return "\n".join(_shift_lines(combined))


def phase_shift_cycles(obs: xr.Dataset, signal: str) -> xr.DataArray:
    """Look up the phase correction already applied to each satellite in RINEX 3.

    Parameters
    ----------
    obs:
        Observation dataset with a one-dimensional ``sv`` coordinate. Only
        the header and labels are needed, including for deferred arrays.
    signal:
        Carrier phase observation name, for example ``"L2W"``.

    Returns
    -------
    xarray.DataArray
        Correction in cycles in the original satellite order. The
        ``phase_shift_source`` coordinate distinguishes a numeric correction
        (``reported``, including explicit zero), a blank reference signal
        (``reference``, zero cycles), ``unknown`` and ``not_declared``.
        Both of the latter return NaN.

    Notes
    -----
    RINEX 3.05 section 5.2.12 and Table A2 describe alignment of phases
    before recording them. Do not add this value to the observation.
    Subtracting a known correction undoes the reported converter shift.
    An explicit zero can mean the receiver had already aligned the signal.
    Receiver-internal corrections cannot be reconstructed from this field.
    The GLONASS code/phase bias in metres is a separate variable attribute,
    ``glonass_code_phase_bias_m``. It is excluded from this cycle correction.
    RINEX 2 lacks these records and RINEX 4 section 5.2.12 deprecates them.
    Both return unknown for declared signals.
    """
    if (
        not isinstance(signal, str)
        or not re.fullmatch(r"L[0-9][A-Z0-9]?", signal)
        or signal not in obs.data_vars
    ):
        raise ValueError("signal must name a carrier phase observation")
    if "sv" not in obs.coords or obs.sv.dims != ("sv",) or not obs.get_index("sv").is_unique:
        raise ValueError("observations require a unique one-dimensional sv coordinate")
    version = float(obs.attrs.get("version", 3))
    table = _parse_shifts(obs.attrs.get("phase_shifts", "")) if 3 <= version < 4 else {}
    systems = obs[signal].attrs.get("systems")
    labels = obs.sv.values.astype(str, copy=False)
    values = np.full(labels.size, np.nan)
    source = np.full(labels.size, "unknown", dtype="U12")
    for i, sv in enumerate(labels):
        if not re.fullmatch("[A-Z][0-9]{2}", sv):
            raise ValueError(f"invalid observation satellite {sv!r}")
        if systems is not None and sv[0] not in systems:
            source[i] = "not_declared"
            continue
        shifts = table.get(sv[0], {}).get(signal, {})
        key = "*" if "*" in shifts else sv
        if key in shifts:
            applied = shifts[key]
            values[i] = 0.0 if applied is None else applied
            source[i] = "reference" if applied is None else "reported"
    return xr.DataArray(
        values,
        dims="sv",
        coords={"sv": obs.sv, "phase_shift_source": ("sv", source)},
        name="phase_shift_cycles",
        attrs={"units": "cycles", "signal": signal, "long_name": "Phase shift already applied"},
    )


__all__ = ["phase_shift_cycles"]
