"""RINEX 2/3 OBS/NAV header parsing and the public :func:`rinexinfo` helper.

The public surface of this module is small:

- :func:`rinexinfo`: peek at a file (or text stream) and return basic metadata
  (version, file type, system code, file kind).
- :func:`obsheader2`, :func:`obsheader3`: parse a complete OBS header dict.
- :func:`navheader2`, :func:`navheader3`: parse a complete NAV header dict.
- :func:`rinexheader`: dispatch to the right header parser based on
  :func:`rinexinfo`.

All parsers return ``dict``s rather than dataclasses to remain a drop-in
replacement for georinex; downstream code routinely indexes these dicts by
the literal RINEX header label (e.g. ``"APPROX POSITION XYZ"``).
"""

from __future__ import annotations

import logging
from collections.abc import Hashable
from math import ceil
from pathlib import Path
from typing import IO, Any

import numpy as np

from ._common import fortran_float
from ._io import opener
from ._obs import _APPLIED_FIELDS, applied_corrections
from ._time import parse_header_epoch
from ._types import FileLike, MeasSelection
from ._version import (
    _SP3_PREFIXES,
    detect_filetype,
    detect_systems,
    first_nonblank_line,
    rinex_version,
)
from .clk import _clock_header
from .glonass import _BIAS_ATTR, _BIAS_LABEL, _parse_code_phase_biases, _parse_slot_freq
from .met import _parse_header as _met_header
from .netcdf import netcdf_info
from .phase_shifts import _SHIFT_LABELS, _header_shifts

log = logging.getLogger(__name__)

try:
    from pymap3d import ecef2geodetic as _ecef2geodetic
except ImportError:
    _ecef2geodetic = None


def rinexinfo(fn: FileLike) -> dict[Hashable, Any]:
    """Return a small dict describing a RINEX, CRINEX, SP3, or NetCDF file.

    Parameters
    ----------
    fn:
        Path to a file, or an already-open text stream.

    Returns
    -------
    dict
        Always contains ``rinextype`` (one of ``"obs"``, ``"nav"``, ``"met"``, ``"clk"``, ``"sp3"``,
        or — for ``.nc`` inputs — a list of types found). For RINEX/CRINEX/SP3
        also contains ``version``, ``filetype``, and ``systems``. For Compact RINEX
        this fast probe reports the compression wrapper. Use :func:`rinexheader`
        for the underlying RINEX revision and constellation.

    Raises
    ------
    ValueError
        If the file is unrecognisable as a RINEX-family file.
    """
    if isinstance(fn, (str, Path)):
        path = Path(fn).expanduser()
        if path.suffix.lower() == ".nc":
            return netcdf_info(path)

        with opener(path, header=True) as stream:
            return rinexinfo(stream)

    # A bare pipe can be consumed only once. Use opener to retain the
    # prefix when inspecting and then reading the same stream.
    try:
        with opener(fn, header=True) as handle:
            line = first_nonblank_line(handle)
    except (TypeError, AttributeError, ValueError) as e:
        raise ValueError(f"not a known/valid RINEX file: {e}") from e

    return _type_record(line)


def _type_record(line: str) -> dict[Hashable, Any]:
    """Decode the physical first line or a compact file's embedded version record."""
    # SP3 short-circuit.
    if line.startswith(_SP3_PREFIXES):
        return {"version": line[1], "rinextype": "sp3"}

    try:
        version, _ = rinex_version(line)
    except ValueError as e:
        raise ValueError(f"not a known/valid RINEX file: {e}") from e

    if len(line) < 41:
        raise ValueError("incomplete RINEX type record")
    kind = detect_filetype(line, version)
    return {
        "version": version,
        "filetype": "C" if kind == "clk" else line[20],
        "rinextype": kind,
        "systems": "" if kind == "met" else detect_systems(line, version),
    }


def _require_product(
    info: dict[Hashable, Any], expected: str, versions: tuple[int, ...] = ()
) -> None:
    """Keep an incompatible input from turning into an empty product."""
    if info["rinextype"] != expected or (versions and int(info["version"]) not in versions):
        name = "observation" if expected == "obs" else "navigation"
        family = "/".join(map(str, versions)) + " " if versions else ""
        raise ValueError(
            f"expected a RINEX {family}{name} file, got {info['rinextype']} {info['version']}"
        )


def _embedded_obs_version(hdr: dict[Hashable, Any], versions: tuple[int, ...]) -> None:
    """Keep the CRINEX revision separate from the RINEX observation layout."""
    if hdr["filetype"] != "C":
        return
    line = hdr.get("RINEX VERSION / TYPE")
    if line is None:
        raise ValueError("Compact RINEX header lacks RINEX VERSION / TYPE")
    inner = _type_record(line)
    _require_product(inner, "obs", versions)
    if inner["filetype"] != "O":
        raise ValueError("invalid RINEX VERSION / TYPE inside Compact RINEX")
    hdr["crinex_version"] = hdr["version"]
    hdr.update(inner)


def _iter_header_lines(stream: IO[str]):
    """Yield header lines until ``END OF HEADER`` is seen (consuming it)."""
    for line in stream:
        # Comments can quote the terminator. Retain support for a bare
        # terminator in files whose writers stripped leading whitespace.
        if "END OF HEADER" in line and (
            line[60:80].strip() == "END OF HEADER" or line.strip() == "END OF HEADER"
        ):
            return
        yield line


def _maybe_compute_geodetic(hdr: dict[Hashable, Any]) -> None:
    """Populate ``hdr['position_geodetic']`` from ECEF if pymap3d is available."""
    if "position" not in hdr or _ecef2geodetic is None or len(hdr["position"]) != 3:
        return
    hdr["position_geodetic"] = _ecef2geodetic(*hdr["position"])


def _glonass_slots(hdr: dict[Hashable, Any]) -> None:
    """Decode the optional table while preserving the literal header value."""
    label = "GLONASS SLOT / FRQ #"
    if hdr.get(label, "").strip():
        try:
            hdr["glonass_channels"] = _parse_slot_freq(hdr[label])
        except ValueError as exc:
            log.warning("ignoring invalid %s header: %s", label, exc)


def _observation_scales(
    records: list[str], fields: dict[str, list[str]], *, legacy: bool = False
) -> dict[str, dict[str, int]]:
    """Resolve stored-value divisors against the complete signal declaration.

    RINEX 3.05 and 4.02 Table A2 assign up to twelve signals per record.
    The RINEX 2.20 LEO extension uses one list for all constellations.
    https://lists.igs.org/pipermail/igsmail/2001/004654.html
    """
    label = "OBS SCALE FACTOR" if legacy else "SYS / SCALE FACTOR"
    prefix = 12 if legacy else 10
    factors: dict[str, dict[str, int]] = {}
    lines = iter(records)
    for line in lines:
        system = "*" if legacy else line[0]
        if legacy:
            value, count = line[:6].strip(), line[6:12].strip()
        else:
            if line[1].strip() or line[6:8].strip():
                raise ValueError(f"invalid {label} record {line!r}")
            value, count = line[2:6].strip(), line[8:10].strip() or "0"
        if not value.isdecimal() or not count.isdecimal() or not system.strip():
            raise ValueError(f"invalid {label} record {line!r}")
        divisor = int(value)
        total = int(count)
        if divisor == 0 or (not legacy and divisor not in (1, 10, 100, 1000)):
            raise ValueError(f"invalid {label} divisor {divisor}")
        codes = line[prefix:].split()
        while len(codes) < total:
            continuation = next(lines, "")
            if not continuation or continuation[:prefix].strip():
                raise ValueError(f"incomplete {label} for {system}")
            codes.extend(continuation[prefix:].split())
        # Some published examples include extra SBAS codes or obsolete
        # labels with factor one. Those records cannot change a value.
        if len(codes) != total and divisor != 1:
            raise ValueError(f"incorrect {label} signal count for {system}")
        declared = fields.get(system, [])
        if not total and not legacy:
            codes = declared
        if divisor != 1 and (not codes or not set(codes).issubset(declared)):
            raise ValueError(f"missing or undeclared {label} signal for {system}")
        assigned = factors.setdefault(system, {})
        for code in codes:
            if assigned.setdefault(code, divisor) != divisor:
                raise ValueError(f"conflicting {label} for {system} {code}")
    return {
        system: {code: factor for code, factor in mapping.items() if factor != 1}
        for system, mapping in factors.items()
        if any(factor != 1 for factor in mapping.values())
    }


def obsheader2(
    f: FileLike,
    *,
    useindicators: bool = False,
    meas: MeasSelection = None,
) -> dict[Hashable, Any]:
    """Parse a RINEX-2 OBS header.

    Parameters
    ----------
    f:
        Path or open text stream positioned at the start of the file.
    useindicators:
        If True, multiplies the ``Nobsused`` count by 3 so the caller knows
        how many output columns to allocate (one for value + LLI + SSI).
    meas:
        Optional list of measurement-label prefixes to *keep*. Other
        measurements stay in ``hdr["fields"]`` but are filtered out via
        ``hdr["fields_ind"]``.

    Returns
    -------
    dict
        Header dict with the original RINEX label keys plus the derived
        keys ``systems``, ``Nobs``, ``Nl_sv``, ``Nobsused``, ``fields``,
        ``fields_ind``, optionally ``t0``, ``t1``, ``interval``, ``rxmodel``,
        ``position``, ``position_geodetic``, ``glonass_channels``. For RINEX 2.20,
        ``scale_factors["*"]`` maps signals to non-unit divisors when present.
    """
    if isinstance(f, (str, Path)):
        with opener(f, header=True) as h:
            return obsheader2(h, useindicators=useindicators, meas=meas)

    f.seek(0)

    if isinstance(meas, str):
        meas = [meas]
    if not meas or not meas[0].strip():
        meas = None

    hdr = rinexinfo(f)
    _require_product(hdr, "obs", (1, 2))
    n_obs = 0
    scale_records: list[str] = []

    for line in _iter_header_lines(f):
        label = line[60:80].strip()
        content = line[:60]

        if label == "OBS SCALE FACTOR":
            scale_records.append(content)
        if label == "# / TYPES OF OBSERV":
            if n_obs == 0:
                n_obs = int(content[:6])
                hdr[label] = content[6:].split()
            else:
                hdr[label] += content[6:].split()
        elif label not in hdr:
            hdr[label] = content
        else:
            hdr[label] += " " + content

    _embedded_obs_version(hdr, (2,))
    if not hdr["systems"].strip():
        # A blank satellite system in a RINEX 2 observation file means GPS.
        hdr["systems"] = "G"

    _glonass_slots(hdr)
    if scale_records:
        scales = _observation_scales(
            scale_records, {"*": hdr.get("# / TYPES OF OBSERV", [])}, legacy=True
        )
        if scales:
            hdr["scale_factors"] = scales
    hdr["Nobs"] = n_obs
    hdr["Nl_sv"] = ceil(n_obs / 5)

    try:
        hdr["position"] = [float(x) for x in hdr["APPROX POSITION XYZ"].split()]
        _maybe_compute_geodetic(hdr)
    except (KeyError, ValueError):
        pass

    try:
        fields = hdr["# / TYPES OF OBSERV"]
        if hdr["Nobs"] != len(fields):
            log.error(
                "%s: declared Nobs (%d) != number of fields (%d)",
                getattr(f, "name", "<stream>"),
                hdr["Nobs"],
                len(fields),
            )
            hdr["Nobs"] = len(fields)
            hdr["Nl_sv"] = ceil(len(fields) / 5)

        if isinstance(meas, (tuple, list, np.ndarray)):
            mask = np.zeros(len(fields), dtype=bool)
            for prefix in meas:
                for i, field in enumerate(fields):
                    if field.startswith(prefix):
                        mask[i] = True
            hdr["fields_ind"] = np.nonzero(mask)[0]
            hdr["fields"] = [fields[i] for i in hdr["fields_ind"]]
        else:
            hdr["fields_ind"] = np.arange(hdr["Nobs"])
            hdr["fields"] = list(fields)
    except KeyError:
        pass

    hdr["Nobsused"] = hdr["Nobs"]
    if useindicators:
        hdr["Nobsused"] *= 3

    try:
        hdr["# OF SATELLITES"] = int(hdr["# OF SATELLITES"][:6])
    except (KeyError, ValueError):
        pass

    for key in ("TIME OF FIRST OBS", "TIME OF LAST OBS"):
        if key in hdr:
            try:
                hdr["t0" if key == "TIME OF FIRST OBS" else "t1"] = parse_header_epoch(hdr[key])
            except ValueError:
                pass

    if "INTERVAL" in hdr:
        try:
            hdr["interval"] = float(hdr["INTERVAL"][:10])
        except ValueError:
            pass

    if "REC # / TYPE / VERS" in hdr:
        try:
            hdr["rxmodel"] = " ".join(hdr["REC # / TYPE / VERS"].split()[1:-1])
        except ValueError:
            pass

    return hdr


def obsheader3(
    f: FileLike,
    *,
    use: set[str] | None = None,
    meas: MeasSelection = None,
) -> dict[Hashable, Any]:
    """Parse a RINEX-3 OBS header.

    Parameters
    ----------
    f:
        Path or open text stream positioned at the start of the file.
    use:
        Optional set of single-letter system codes to keep (e.g. ``{"G", "E"}``).
    meas:
        Optional list of measurement-label prefixes to keep.

    Returns
    -------
    dict
        Header dict. Notable derived keys: ``fields`` (per-system list of
        observation labels), ``fields_ind`` (per-system NumPy index/slice
        into the per-epoch raw array), ``Fmax`` (max number of observation
        types across all systems, used to size the per-epoch buffer),
        optionally ``t0``, ``t1``, ``interval``, ``position``, ``position_geodetic``
        and ``glonass_channels`` mapping satellite labels to FDMA channels.
        When present, ``scale_factors[system]`` maps signal codes to
        non-unit divisors before any measurement selection.
        ``dcbs_applied`` and ``pcvs_applied`` preserve correction records
        for the selected systems, one fixed-width payload per line.
        In RINEX 3, ``phase_shifts`` stores normalized SYS / PHASE SHIFT
        payloads for selected phase signals. ``glonass_code_phase_bias_m``
        maps GLONASS signal identifiers to corresponding code/phase
        corrections in metres. Both have already been applied.
    """
    if isinstance(f, (str, Path)):
        with opener(f, header=True) as h:
            return obsheader3(h, use=use, meas=meas)

    if isinstance(meas, str):
        meas = [meas]
    if not meas or not meas[0].strip():
        meas = None

    fields: dict[str, list[str]] = {}
    scale_records: list[str] = []
    shift_records: list[str] = []
    corrections: dict[str, list[str]] = {}
    f_max = 0

    hdr = rinexinfo(f)
    _require_product(hdr, "obs", (3, 4))

    for line in _iter_header_lines(f):
        label = line[60:80]
        content = line[:60]

        if "SYS / # / OBS TYPES" in label:
            sys_letter = content[0]
            n_types = int(content[3:6])
            fields[sys_letter] = content[6:60].split()

            n_per_line = 13
            # The first 13 codes are already in hand. Reading one extra
            # record here consumes the next system or even END OF HEADER.
            for _ in range(n_per_line, n_types, n_per_line):
                cont = f.readline()
                if "SYS / # / OBS TYPES" not in cont[60:]:
                    log.warning("OBS-type continuation line missing label: %r", cont[60:])
                fields[sys_letter] += cont[6:60].split()

            f_max = max(f_max, n_types, len(fields[sys_letter]))
            if sys_letter == "S":
                # SBAS may declare additional ranging codes
                if len(fields[sys_letter]) not in {n_types, n_types * 2}:
                    log.warning("SBAS field count mismatch for header line %r", line)
            elif len(fields[sys_letter]) != n_types:
                log.warning("field count mismatch for system %s", sys_letter)
            continue

        key = label.strip()
        if key == "SYS / SCALE FACTOR":
            scale_records.append(content)
        elif key in _SHIFT_LABELS:
            shift_records.append(content)
        elif key in _APPLIED_FIELDS:
            corrections.setdefault(_APPLIED_FIELDS[key], []).extend(
                applied_corrections(content, key)
            )
        if key not in hdr:
            hdr[key] = content
        else:
            hdr[key] += " " + content

    _embedded_obs_version(hdr, (3, 4))
    _glonass_slots(hdr)
    if scale_records:
        scales = _observation_scales(scale_records, fields)
        if scales:
            hdr["scale_factors"] = scales
    try:
        hdr["position"] = [float(x) for x in hdr["APPROX POSITION XYZ"].split()][:3]
        _maybe_compute_geodetic(hdr)
    except (KeyError, ValueError):
        pass

    for key in ("TIME OF FIRST OBS", "TIME OF LAST OBS"):
        if key in hdr:
            try:
                hdr["t0" if key == "TIME OF FIRST OBS" else "t1"] = parse_header_epoch(hdr[key])
            except ValueError:
                pass

    if "INTERVAL" in hdr:
        try:
            hdr["interval"] = float(hdr["INTERVAL"][:10])
        except ValueError:
            pass

    if use:
        if not set(fields) & set(use):
            raise KeyError(f"system type {use} not found in RINEX file")
        fields = {k: fields[k] for k in use if k in fields}

    for attr, records in corrections.items():
        selected = [line for line in records if line[0] in fields]
        if selected:
            hdr[attr] = "\n".join(selected)

    sys_ind: dict[str, Any] = {}
    if isinstance(meas, (tuple, list, np.ndarray)):
        for sk in fields:
            mask = np.zeros(len(fields[sk]), dtype=bool)
            for prefix in meas:
                for i, field in enumerate(fields[sk]):
                    if field.startswith(prefix):
                        mask[i] = True
            fields[sk] = [f for f, keep in zip(fields[sk], mask) if keep]
            # Per-system masks: each obs type uses 3 cells (value, LLI, SSI).
            # Shorter systems have unused cells up to Fmax. They must
            # never be selected, even when this allocation reuses memory.
            row = np.zeros(f_max * 3, dtype=bool)
            row[: mask.size * 3] = mask.repeat(3)
            sys_ind[sk] = row
    else:
        sys_ind = dict.fromkeys(fields, np.s_[:])

    if shift_records and hdr["version"] < 4:
        selected_shifts = _header_shifts(shift_records, fields)
        if selected_shifts:
            hdr["phase_shifts"] = selected_shifts
    if _BIAS_LABEL in hdr and hdr["version"] < 4 and "R" in fields:
        try:
            biases = {
                code: value
                for code, value in _parse_code_phase_biases(hdr[_BIAS_LABEL]).items()
                if code in fields["R"] or "L" + code[1:] in fields["R"]
            }
            if biases:
                hdr[_BIAS_ATTR] = biases
        except ValueError as exc:
            log.warning("ignoring invalid GLONASS code/phase metadata: %s", exc)

    hdr["fields"] = fields
    hdr["fields_ind"] = sys_ind
    hdr["Fmax"] = f_max
    return hdr


def navheader2(f: FileLike) -> dict[Hashable, Any]:
    """Parse a RINEX-2 NAV header into a dict."""
    if isinstance(f, (str, Path)):
        with opener(f, header=True) as h:
            return navheader2(h)

    hdr = rinexinfo(f)
    _require_product(hdr, "nav", (1, 2))
    for line in _iter_header_lines(f):
        label = line[60:].strip()
        hdr[label] = line[:60]
    return hdr


def navheader3(f: FileLike) -> dict[Hashable, Any]:
    """Parse a RINEX-3 NAV header into a dict, decoding correction tables."""
    if isinstance(f, (str, Path)):
        with opener(f, header=True) as h:
            return navheader3(h)

    hdr = rinexinfo(f)
    _require_product(hdr, "nav", (3, 4))

    for line in _iter_header_lines(f):
        label = line[60:].strip()
        content = line[:60]

        if label == "IONOSPHERIC CORR":
            bucket = hdr.setdefault(label, {})
            kind = content[:4].strip()
            n = 3 if kind == "GAL" else 4
            bucket[kind] = [fortran_float(content[5 + i * 12 : 5 + (i + 1) * 12]) for i in range(n)]
        elif label == "TIME SYSTEM CORR":
            bucket = hdr.setdefault(label, {})
            kind = content[:4].strip()
            bucket[kind] = [
                fortran_float(content[5:22]),
                fortran_float(content[22:38]),
                int(content[38:45]),
                int(content[45:50]),
            ]
        else:
            hdr[label] = content
    return hdr


def rinexheader(fn: FileLike) -> dict[Hashable, Any]:
    """Return a parsed header dict for any RINEX-family input.

    Dispatch is purely on the result of :func:`rinexinfo` (version + file
    kind); the caller does not need to know which sub-parser to invoke.

    Parameters
    ----------
    fn:
        Path or open text stream.

    Returns
    -------
    dict
        The RINEX header. For Compact RINEX, ``version``, ``filetype`` and
        ``systems`` describe the embedded observation file. The compression
        revision is ``crinex_version``. For ``.nc`` inputs this is just the
        metadata returned by :func:`rinexinfo`.

    Raises
    ------
    TypeError
        If ``fn`` is not a Path, str, ``StringIO`` or ``TextIOWrapper``.
    ValueError
        If ``fn`` is some other RINEX flavor that we don't have a header
        parser for (e.g. SP3).
    """
    if isinstance(fn, (str, Path)):
        path = Path(fn).expanduser()
        if path.suffix.lower() == ".nc":
            return rinexinfo(path)
        with opener(path, header=True) as h:
            return rinexheader(h)

    if not hasattr(fn, "read") and not hasattr(fn, "readline"):
        raise TypeError(f"unknown RINEX file type {type(fn).__name__}")

    with opener(fn, header=True) as stream:
        return _read_header(stream)


def _read_header(fn: IO[str]) -> dict[Hashable, Any]:
    info = rinexinfo(fn)
    if info["rinextype"] in ("clk", "met"):
        fn.seek(0)
        info.update(_clock_header(fn) if info["rinextype"] == "clk" else _met_header(fn))
        return info
    version = int(info["version"])
    rinex_type = info["rinextype"]

    if version in {1, 2}:
        if rinex_type == "obs":
            return obsheader2(fn)
        if rinex_type == "nav":
            return navheader2(fn)
    elif version in {3, 4}:
        if rinex_type == "obs":
            return obsheader3(fn)
        if rinex_type == "nav":
            return navheader3(fn)

    raise ValueError(f"no header parser for {info}")


__all__ = [
    "navheader2",
    "navheader3",
    "obsheader2",
    "obsheader3",
    "rinexheader",
    "rinexinfo",
]
