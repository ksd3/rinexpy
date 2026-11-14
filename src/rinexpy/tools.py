"""High-level QC and dataset-manipulation tools.

Three helpers, each backed by a CLI subcommand:

- :func:`validate_file` - QC report (header consistency, gaps, jumps).
- :func:`concat_files` - join multiple OBS/NAV files on the time axis.
- :func:`diff_datasets` - find the first divergence between two parsed datasets.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import xarray as xr

from ._obs import (
    _APPLIED_FIELDS,
    _SNR_CODE,
    applied_corrections,
    bds302_renames,
    signal_strength_unit,
    storage_factors,
)
from ._types import MeasSelection, SystemSelection, TimeLimit
from .api import load
from .glonass import (
    _BIAS_ATTR,
    _BIAS_CODES,
    _BIAS_LABEL,
    _code_phase_biases,
    _format_slot_freq,
    _parse_slot_freq,
)
from .headers import rinexheader, rinexinfo
from .phase_shifts import _joined_shifts, _rename_bds_shifts

log = logging.getLogger(__name__)


def validate_file(fn: Path | str) -> dict[str, Any]:
    """Return a small QC report for ``fn``.

    Parameters
    ----------
    fn:
        Path to a RINEX or NetCDF file.

    Returns
    -------
    dict
        Always contains ``ok`` (bool) and ``warnings`` (list[str]).
        Additional keys for the file kind: ``n_epochs``, ``n_sv``,
        ``time_first``, ``time_last``, ``interval_seconds``,
        ``gap_count`` (epochs farther apart than 1.5x interval),
        ``duplicate_count`` (repeated epochs, or repeated satellite and
        timestamp pairs for record-oriented NAV), ``out_of_order_count``.
        For a multi-product archive the report covers the first available
        time series, preferring OBS and then NAV. Multiple navigation
        messages can legitimately have the same satellite and epoch.
    """
    out: dict[str, Any] = {"ok": True, "warnings": []}
    try:
        info = rinexinfo(fn)
        hdr = info if info["rinextype"] == "sp3" else rinexheader(fn)
    except (ValueError, OSError, LookupError) as e:
        out["ok"] = False
        out["warnings"].append(f"header parse failed: {e}")
        return out
    out["info"] = dict(info)

    declared_n_obs = hdr.get("Nobs")
    if declared_n_obs is not None and "fields" in hdr:
        actual = len(hdr["fields"]) if isinstance(hdr["fields"], list) else None
        if actual is not None and declared_n_obs != actual:
            out["warnings"].append(f"declared Nobs ({declared_n_obs}) != #fields ({actual})")

    try:
        products = load(fn, records=info["rinextype"] == "nav")
        try:
            if isinstance(products, dict):
                selected = next(
                    (
                        key
                        for key in ("obs", "nav", *products)
                        if key in products and "time" in products[key].coords
                    ),
                    None,
                )
                if selected is None:
                    out["warnings"].append("no time axis in parsed data")
                    return out
                out["product"] = selected
                ds = products[selected]
            else:
                ds = products
            _validate_time_axis(ds, out)
        finally:
            for ds in products.values() if isinstance(products, dict) else [products]:
                ds.close()
    except (ValueError, LookupError, OSError) as e:
        out["ok"] = False
        out["warnings"].append(f"data parse failed: {e}")
    return out


def _validate_time_axis(ds: xr.Dataset, out: dict[str, Any]) -> None:
    """Separate repeated broadcasts from missing or unordered observations."""
    if "time" not in ds.coords:
        out["warnings"].append("no time axis in parsed data")
        return
    times = ds.time.values
    if times.ndim != 1 or times.dtype.kind != "M" or np.isnat(times).any():
        raise ValueError("expected valid timestamps on a one-dimensional axis")
    if "sv" in ds.coords:
        out["n_sv"] = int(np.unique(ds.sv.values).size)
    ps = np.zeros(times.size, dtype=np.int64)
    if "time_residual_ps" in ds.coords:
        ps = ds.time_residual_ps.values.astype(np.int64)
        if ps.shape != times.shape or np.any((ps < 0) | (ps > 999)):
            raise ValueError("invalid time_residual_ps coordinate")

    if ds.time.dims == ("record",) and "sv" in ds.coords:
        svs = ds.sv.values
        order = np.lexsort((svs, times))
        duplicate = (times[order[1:]] == times[order[:-1]]) & (svs[order[1:]] == svs[order[:-1]])
        times = np.unique(times)
        ps = np.zeros(times.size, dtype=np.int64)
    else:
        order = np.lexsort((ps, times))
        duplicate = (times[order[1:]] == times[order[:-1]]) & (ps[order[1:]] == ps[order[:-1]])
    diffs = np.diff(times) / np.timedelta64(1, "s") + np.diff(ps) * 1e-12
    out["n_epochs"] = int(times.size)
    out["duplicate_count"] = int(np.count_nonzero(duplicate))
    out["out_of_order_count"] = int(np.count_nonzero(diffs < 0))
    if times.size:
        out["time_first"] = str(times[0])
        out["time_last"] = str(times[-1])
    else:
        out["warnings"].append("no epochs in parsed data")
    if out["duplicate_count"]:
        out["warnings"].append(f"{out['duplicate_count']} repeated epoch or broadcast pair(s)")
    if out["out_of_order_count"]:
        out["warnings"].append(f"{out['out_of_order_count']} backward time step(s)")

    positive = diffs[diffs > 0]
    cadence = float(ds.attrs.get("interval", np.nan))
    if positive.size:
        out["interval_seconds"] = float(np.median(positive))
        if not np.isfinite(cadence) or cadence <= 0:
            cadence = out["interval_seconds"]
    out["gap_count"] = 0
    if np.isfinite(cadence) and cadence > 0:
        out["gap_threshold_seconds"] = 1.5 * cadence
        gaps = int(np.count_nonzero(diffs > 1.5 * cadence))
        out["gap_count"] = gaps
        if gaps:
            out["warnings"].append(f"{gaps} time gap(s) larger than 1.5x interval")


def concat_files(
    files: Iterable[Path | str],
    *,
    dim: str = "time",
    strict: bool = False,
    useindicators: bool = False,
    product: str | None = None,
    use: SystemSelection = None,
    meas: MeasSelection = None,
    tlim: TimeLimit = None,
    interval: float | int | timedelta | None = None,
) -> xr.Dataset:
    """Concatenate multiple parsed RINEX files along ``dim``.

    Parameters
    ----------
    files:
        Iterable of file paths. Each is loaded with :func:`load` and the
        results are joined with :func:`xarray.concat`. Files that fail to
        parse are logged and skipped.
    dim:
        Dimension to concatenate along. Default ``"time"``.
    strict:
        Fail on any unreadable input or mismatched observation station.
    useindicators:
        Keep tracking indicators when reading RINEX observations.
    product:
        Select a product such as ``"obs"`` from multi-product archives.
    use, meas, tlim, interval:
        Apply the same selectors as :func:`rinexpy.load` to each input before
        joining. The observation decimation interval restarts for each file.

    Returns
    -------
    xarray.Dataset
        Concatenated dataset, sorted along ``dim`` and with duplicate-
        coordinate entries deduplicated (first occurrence kept).
        For observations, a time join retains the union of each signal's
        declared systems and a common storage divisor for lossless export.
        A GLONASS slot is retained if its channel is known on every input
        observing the satellite. Otherwise use NAV data to resolve it.
        Mixed revisions within RINEX 2 or within RINEX 3/4 use the highest
        input revision. In a mixed 3/4 series, RINEX 3.02 BeiDou B1
        aliases 1I/Q/X become 2I/Q/X. Signal filters apply to source names.
        A missing signal strength unit leaves that Snn column unlabelled
        when other files use dB-Hz. Explicitly incompatible units raise.
        If RINEX 3 phase alignment or GLONASS code/phase metadata changes,
        the affected corrections are marked unknown without altering the
        observations.

    Raises
    ------
    ValueError
        If no file was successfully parsed, or if a time join would mix
        receiver clock states (including differing drift correction records
        in corrected observation files) or incompatible bias or antenna corrections
        for the same observed constellation, or different GLONASS channels
        for one observed satellite. Split the time series at a change,
        even when using ``strict=False``.
    """
    parts: list[xr.Dataset] = []
    if product is not None:
        product = product.lower()
    for f in files:
        try:
            loaded = load(
                f, use=use, meas=meas, tlim=tlim, interval=interval, useindicators=useindicators
            )
            try:
                if isinstance(loaded, dict):
                    if product is None or product not in loaded:
                        raise ValueError(f"{f}: select one of {sorted(loaded)} using product=")
                    ds = loaded[product]
                else:
                    ds = loaded
                if product is not None and ds.attrs.get("rinextype", product) != product:
                    raise ValueError(f"{f}: expected a {product} file")
                if dim not in ds.dims:
                    raise ValueError(f"{f}: missing dimension {dim}")
                parts.append(ds.load())
            finally:
                for source in loaded.values() if isinstance(loaded, dict) else [loaded]:
                    source.close()
        except (ValueError, LookupError, OSError) as e:
            if strict:
                raise
            log.warning("%s: %s", f, e)
    return _combine_products(parts, dim=dim, strict=strict)


def _set_storage_factors(variable: xr.DataArray, factors: dict[str, int]) -> None:
    if factors:
        variable.attrs["scale_factors"] = " ".join(
            f"{s}={factor}" for s, factor in sorted(factors.items())
        )
    else:
        variable.attrs.pop("scale_factors", None)


def _modern_bds_fields(part: xr.Dataset) -> xr.Dataset:
    """Relabel RINEX 3.02 BeiDou signals separately from shared GPS/Galileo columns."""
    labels = part.sv.values.astype(str, copy=False) if "sv" in part else np.array([], dtype=str)
    systems = "".join(sorted({sv[:1] for sv in labels.ravel()}))
    declared = {str(k): v.attrs.get("systems", systems) for k, v in part.data_vars.items()}
    renames = bds302_renames([name for name, active in declared.items() if "C" in active])
    if not renames:
        return part
    # In most recordings the old *1I fields belong exclusively to BeiDou.
    # Keep array storage and Dask graph keys intact in this case.
    simple = {k: v for k, v in renames.items() if declared[k] == "C" and v not in part}
    result = part.rename_vars(simple)
    if "phase_shifts" in part.attrs:
        result.attrs["phase_shifts"] = _rename_bds_shifts(part.attrs["phase_shifts"], renames)
    if len(simple) == len(renames):
        return result
    if "sv" not in part.coords or part.sv.dims != ("sv",):
        raise ValueError("RINEX 3.02 BeiDou B1 needs satellite labels to split shared signals")
    bds = xr.DataArray(np.char.startswith(labels, "C"), dims="sv")
    for old, new in renames.items():
        if old in simple:
            continue
        field = part[old]
        remaining = declared[old].replace("C", "")
        old_factors = (
            storage_factors(field.attrs["scale_factors"], old)
            if "scale_factors" in field.attrs
            else {}
        )
        moved = old_factors.pop("C", None)
        if remaining:
            result[old] = field.where(~bds)
            result[old].attrs["systems"] = remaining
            _set_storage_factors(result[old], old_factors)
        else:
            del result[old]
        if new in part:
            # GPS can legitimately use both 1X and 2X. Replace only the
            # BeiDou entries of an existing 2X column, including indicators.
            result[new] = part[new].where(~bds, field)
            active = "".join(sorted(declared[new] + "C"))
            attrs = part[new].attrs
            factors = (
                storage_factors(attrs["scale_factors"], new) if "scale_factors" in attrs else {}
            )
        else:
            result[new] = field.where(bds)
            active, factors = "C", {}
        result[new].attrs["systems"] = active
        if moved is not None:
            factors["C"] = moved
        _set_storage_factors(result[new], factors)
    return result


def _align_obs_versions(parts: list[xr.Dataset]) -> list[xr.Dataset]:
    """Do not infer tracking codes or reinterpret LLI bits across the 2/3 boundary."""
    if not all(part.attrs.get("rinextype") == "obs" and "version" in part.attrs for part in parts):
        return parts
    try:
        versions = [float(part.attrs["version"]) for part in parts]
    except (ValueError, TypeError):
        # External archives may use their own version labels.
        return parts
    if len(set(versions)) == 1:
        return parts
    revision = max(versions)
    if not (2 <= min(versions) <= revision < 3 or 3 <= min(versions) <= revision < 5):
        return parts
    return [
        (_modern_bds_fields(part) if version == 3.02 else part).assign_attrs(version=revision)
        for part, version in zip(parts, versions)
    ]


def _merge_signals(combined: xr.Dataset, parts: list[xr.Dataset]) -> None:
    """Reconcile signal declarations without reading any deferred measurements."""
    variables = [part.variables for part in parts]
    for name, variable in combined.data_vars.items():
        attrs = [source[name].attrs for source in variables if name in source]
        if len(attrs) < 2:
            continue
        systems = {s for meta in attrs for s in meta.get("systems", "")}
        if systems:
            # An older external archive may not label its variables. In
            # that case the signal could belong to any SV in that file.
            if any("systems" not in meta for meta in attrs):
                for source in variables:
                    if name in source and "systems" not in source[name].attrs and "sv" in source:
                        systems.update(str(sv)[0] for sv in source["sv"].values)
            variable.attrs["systems"] = "".join(sorted(systems))
        factors: dict[str, int] = {}
        for meta in attrs:
            if "scale_factors" not in meta:
                continue
            for system, factor in storage_factors(meta["scale_factors"], str(name)).items():
                # Modern divisors are powers of ten. OBS2 also permits
                # arbitrary positive I6 factors such as 2 and 3.
                common = math.lcm(factors.get(system, 1), factor)
                if common > 999_999:
                    raise ValueError(f"common OBS SCALE FACTOR for {name} exceeds six digits")
                factors[system] = common
        _set_storage_factors(variable, factors)


class _ObservationSource(NamedTuple):
    name: str
    part: xr.Dataset
    satellites: frozenset[str] | None

    @property
    def attrs(self) -> dict[str, Any]:
        return self.part.attrs


def _observation_sources(
    parts: list[xr.Dataset], source_svs: list[np.ndarray] | None, retained: np.ndarray | None
) -> list[_ObservationSource]:
    """Include only files with at least one retained epoch, before SV alignment."""
    sources = []
    end = 0
    for i, part in enumerate(parts):
        start = end
        end += part.sizes["time"]
        if end == start or (retained is not None and not retained[start:end].any()):
            continue
        name = part.attrs.get("filename", f"input {i + 1}")
        satellites = None
        if source_svs is not None or "sv" in part:
            labels = source_svs[i] if source_svs is not None else part.sv.values
            satellites = frozenset(labels.astype(str, copy=False).ravel().tolist())
        sources.append(_ObservationSource(name, part, satellites))
    return sources


def _merge_signal_units(combined: xr.Dataset, sources: list[_ObservationSource]) -> None:
    """Never infer units from just the files that happened to declare them."""
    names = [name for name in combined.data_vars if _SNR_CODE.fullmatch(str(name))]
    if not names:
        return
    units: dict[Any, set[str | None]] = {name: set() for name in names}
    for source in sources:
        labels = source.satellites
        systems = {sv[:1] for sv in labels} if labels is not None else None
        variables = source.part.variables
        for name in names:
            if name not in variables:
                continue
            attrs = variables[name].attrs
            if systems is not None and systems.isdisjoint(attrs.get("systems", systems)):
                continue
            units[name].add(signal_strength_unit(attrs.get("units")))
    for name, declared in units.items():
        if not declared:
            continue
        if len(declared) > 1 and declared != {None, "dB-Hz"}:
            raise ValueError(
                f"conflicting SIGNAL STRENGTH UNIT for {name}. "
                "Split the series or convert to a common unit before joining."
            )
        if None in declared:
            combined[name].attrs.pop("units", None)
        else:
            combined[name].attrs["units"] = declared.pop()


def _merge_corrections(combined: xr.Dataset, sources: list[_ObservationSource]) -> None:
    """A static OBS header must describe each contributing station day."""
    if not sources:
        return
    # In OBS2 through OBS4 an omitted RCV CLOCK OFFS APPL defaults to 0.
    clock = "receiver_clock_offset_applied"
    combined.attrs.pop(clock, None)
    first = sources[0]
    flag = first.attrs.get(clock, 0)
    for source in sources:
        value = source.attrs.get(clock, 0)
        if value not in (0, 1):
            raise ValueError(f"invalid RCV CLOCK OFFS APPL in {source.name}: {value}")
        if flag != value:
            raise ValueError(
                f"conflicting RCV CLOCK OFFS APPL in {first.name} ({flag}) and "
                f"{source.name} ({value}). Split the series at the change."
            )
        if clock in source.attrs:
            combined.attrs[clock] = int(value)

    # Check only the days that actually supplied epochs. A wholly
    # overlapped input cannot change the retained Doppler convention.
    drift = "receiver_clock_drift"
    if drift in combined.coords:
        states = {drift in source.part.coords for source in sources}
        if flag and len(states) > 1:
            raise ValueError(
                "conflicting receiver clock drift corrections. "
                "Split corrected observations or supply consistent Doppler drift metadata."
            )
        if True not in states:
            del combined.coords[drift]

    for label, key in _APPLIED_FIELDS.items():
        combined.attrs.pop(key, None)
        if not any(key in source.attrs for source in sources):
            continue
        per_file = [applied_corrections(s.attrs.get(key, ""), label) for s in sources]
        if all(rows == per_file[0] for rows in per_file):
            # Identical input headers can be preserved in full.
            if per_file[0]:
                combined.attrs[key] = "\n".join(per_file[0])
            continue
        # An absent correction is meaningful only where the constellation
        # was observed. Unrelated constellations can carry separate records.
        # For external archives without labels, check every candidate.
        possible = {row[0] for rows in per_file for row in rows}
        seen: dict[str, tuple[frozenset[str], str]] = {}
        records: dict[str, None] = {}
        for source, parsed in zip(sources, per_file):
            svs = source.satellites
            systems = possible if svs is None else {sv[:1] for sv in svs}
            for system in sorted(systems):
                current = frozenset(row for row in parsed if row[0] == system)
                prior, origin = seen.setdefault(system, (current, source.name))
                if prior != current:
                    raise ValueError(
                        f"conflicting {label} for {system} in {origin} and {source.name}. "
                        "Split the series at the change."
                    )
            for row in parsed:
                if row[0] in systems:
                    records[row] = None
        if records:
            combined.attrs[key] = "\n".join(records)


def _merge_glonass_channels(combined: xr.Dataset, sources: list[_ObservationSource]) -> None:
    """Preserve only unambiguous FDMA assignments over the selected observations."""
    if not sources:
        return
    key = "glonass_slot_freq"
    combined.attrs.pop(key, None)
    raw = [s.attrs.get(key) for s in sources]
    if not all(text is None or isinstance(text, str) for text in raw):
        raise ValueError("glonass_slot_freq must contain a RINEX slot table string")
    if all(text == raw[0] for text in raw):
        if raw[0] is not None:
            combined.attrs[key] = raw[0]
        return
    parsed = {text: _parse_slot_freq(text) for text in set(raw) if text is not None}
    tables = [parsed.get(text, {}) for text in raw]
    merged: dict[str, int] = {}
    for sv in sorted({sv for table in parsed.values() for sv in table}):
        active = [
            (source.name, table.get(sv))
            for source, table in zip(sources, tables)
            if source.satellites is None or sv in source.satellites
        ]
        if not active:
            # Keep common assignments for unobserved satellites. A change
            # on an unused PRN must not reject a valid selection.
            channels = {table.get(sv) for table in tables}
            if len(channels) == 1 and None not in channels:
                merged[sv] = tables[0][sv]
            continue
        known = {channel: name for name, channel in active if channel is not None}
        if len(known) > 1:
            (a, first), (b, second) = list(known.items())[:2]
            raise ValueError(
                f"conflicting GLONASS SLOT / FRQ # for {sv} in {first} ({a}) "
                f"and {second} ({b}). Split the series at the change."
            )
        # A table from a single day cannot fill an unknown channel on
        # another day. Leave that slot for independent NAV resolution.
        if all(channel is not None for _, channel in active):
            merged[sv] = next(iter(known))
    combined.attrs[key] = _format_slot_freq(merged)


def _merge_glonass_biases(combined: xr.Dataset, sources: list[_ObservationSource]) -> None:
    """Avoid carrying a correction over a receiver change or an undocumented day."""
    if not sources:
        return
    inputs = [
        _code_phase_biases(source.part)
        for source in sources
        if source.satellites is None or any(sv.startswith("R") for sv in source.satellites)
    ]
    keep = str(combined.attrs.get("version", "3")).startswith("3")
    variables = combined.variables
    for code in _BIAS_CODES:
        found = {terms[code] for terms in inputs if code in terms}
        if len(found) > 1 and keep:
            log.warning(
                "%s varies or is incomplete for %s. Leaving bias unknown.", _BIAS_LABEL, code
            )
        value = found.pop() if keep and len(found) == 1 else None
        for name in (code, "L" + code[1:]):
            if name not in variables:
                continue
            attrs = variables[name].attrs
            if value is not None and "R" in attrs.get("systems", "R"):
                attrs[_BIAS_ATTR] = value
            else:
                attrs.pop(_BIAS_ATTR, None)


def _combine_products(
    parts: list[xr.Dataset], *, dim: str, strict: bool, source_svs: list[np.ndarray] | None = None
) -> xr.Dataset:
    """Join eager or deferred products with identical metadata and duplicate rules."""
    if not parts:
        raise ValueError("no parseable files to concatenate")

    metadata = ["rinextype", "time_system"]
    if strict and dim == "time":
        metadata.extend(("marker_name", "marker_number"))
    for attr in metadata:
        labels = {str(p.attrs[attr]).strip() for p in parts if p.attrs.get(attr)}
        if len(labels) > 1:
            raise ValueError(f"conflicting {attr} values: {sorted(labels)}")

    # Optional coordinates must exist on each segment before xarray can join
    # them. Absent clock offsets are unknown. An omitted flag means normal.
    aligned = parts
    if dim == "time":
        if len(parts) > 1:
            parts = _align_obs_versions(parts)
        # Preserve the source declarations until after duplicate removal.
        # Do not attach synthesized coordinates to caller-owned datasets.
        aligned = parts.copy()
        for name, fill in (
            ("time_residual_ps", 0),
            ("epoch_flag", 0),
            ("receiver_clock_reset", False),
            ("receiver_clock_offset", np.nan),
            ("receiver_clock_drift", np.nan),
        ):
            template = next((p[name] for p in parts if name in p.coords), None)
            if template is not None:
                for i, part in enumerate(aligned):
                    if name not in part.coords:
                        dtype = template.dtype
                        if np.isnan(fill) and dtype.kind not in "fc":
                            dtype = np.dtype(float)
                        values = np.full(part.sizes["time"], fill, dtype=dtype)
                        aligned[i] = part.assign_coords({name: ("time", values, template.attrs)})

    combined = xr.concat(
        aligned,
        dim=dim,
        join="outer",
        combine_attrs="drop_conflicts",
        coords="minimal",
        data_vars="all",
        compat="equals",
    )
    obs = dim == "time" and len(parts) > 1 and combined.attrs.get("rinextype") == "obs"
    retained = None
    if dim in combined.coords:
        values = combined[dim].values
        if not np.all(values[1:] > values[:-1]):
            if dim == "time" and "time_residual_ps" in combined.coords:
                # lexsort is stable, preserving the first input at exact ties.
                ps = combined.time_residual_ps.values
                idx = np.lexsort((ps, values))
                distinct = (values[idx[1:]] != values[idx[:-1]]) | (ps[idx[1:]] != ps[idx[:-1]])
                idx = idx[np.r_[True, distinct]]
            else:
                _, idx = np.unique(values, return_index=True)
            combined = combined.isel({dim: idx})
            if obs and idx.size < values.size:
                retained = np.zeros(values.size, dtype=bool)
                retained[idx] = True
    if dim == "time" and "receiver_clock_offset" in combined.coords:
        combined.attrs["time_offset"] = combined.receiver_clock_offset.values.tolist()
    if obs:
        _merge_signals(combined, parts)
        sources = _observation_sources(parts, source_svs, retained)
        _merge_signal_units(combined, sources)
        _merge_corrections(combined, sources)
        _merge_glonass_channels(combined, sources)
        _merge_glonass_biases(combined, sources)
        if sources and any("phase_shifts" in part.attrs for part in parts):
            combined.attrs.pop("phase_shifts", None)
            if float(combined.attrs.get("version", 3)) < 4:
                shifts = _joined_shifts([(s.part, s.satellites) for s in sources])
                if shifts:
                    combined.attrs["phase_shifts"] = shifts
    return combined


def diff_datasets(
    a: xr.Dataset,
    b: xr.Dataset,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Compare xarray coordinates, dimensions and measurements in storage order.

    Parameters
    ----------
    a, b:
        Datasets to compare. Attributes and encodings are ignored.
    rtol, atol:
        Non-negative relative and absolute tolerances for floating-point
        data. Both default to zero because a relative tolerance of 1e-6
        permits a 20 m error on a typical GPS pseudorange. Coordinates
        are always compared exactly. Corresponding NaN and NaT values
        match.

    Returns
    -------
    dict
        ``equal`` and a list of ``differences`` with variable name, reason
        and, when shapes agree, mismatch count and first divergent cell.
    """
    if not np.isfinite([rtol, atol]).all() or min(rtol, atol) < 0:
        raise ValueError("comparison tolerances must be finite and non-negative")
    differences: list[dict[str, Any]] = []
    for group, left, right in (
        ("coords", set(a.coords), set(b.coords)),
        ("data_vars", set(a.data_vars), set(b.data_vars)),
    ):
        if left != right:
            differences.append(
                {
                    "var": None,
                    "reason": f"different {group}",
                    "only_in_a": sorted(left - right, key=str),
                    "only_in_b": sorted(right - left, key=str),
                }
            )
        for v in sorted(left & right, key=str):
            avar, bvar = a[v], b[v]
            if avar.dims != bvar.dims:
                differences.append({"var": v, "reason": "dims", "a": avar.dims, "b": bvar.dims})
                continue
            if avar.shape != bvar.shape:
                differences.append({"var": v, "reason": "shape", "a": avar.shape, "b": bvar.shape})
                continue
            av, bv = avar.values, bvar.values
            if av.dtype.kind in "fc" and bv.dtype.kind in "fc":
                if group == "data_vars" and (rtol or atol):
                    close = np.isclose(av, bv, rtol=rtol, atol=atol, equal_nan=True)
                else:
                    close = (av == bv) | (np.isnan(av) & np.isnan(bv))
            elif av.dtype.kind in "mM" and av.dtype.kind == bv.dtype.kind:
                close = (av == bv) | (np.isnat(av) & np.isnat(bv))
            else:
                close = av == bv
            if np.all(close):
                continue
            # Avoid materializing one multi-dimensional index per bad
            # sample, particularly when an entire daily array differs.
            different = np.logical_not(close)
            first = tuple(int(i) for i in np.unravel_index(np.argmax(different), av.shape))
            differences.append(
                {
                    "var": v,
                    "reason": "value",
                    "n_mismatch": int(np.count_nonzero(different)),
                    "first_at": first,
                    "a_value": av[first],
                    "b_value": bv[first],
                }
            )
    return {"equal": not differences, "differences": differences}


__all__ = ["concat_files", "diff_datasets", "validate_file"]
