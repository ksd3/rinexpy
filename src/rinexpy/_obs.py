"""Batched projection of fixed-width RINEX observations into dense arrays."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import xarray as xr

from . import _jit, _native
from ._obs_decimal import numbers as _numbers
from .glonass import _BIAS_ATTR, _format_slot_freq

# RINEX 2 and 3/4 share exactly the same on-disk cell layout. An OBS2
# continuation line starts a fresh group of five cells.
_CELL = np.dtype([("value", "S14"), ("lli", "u1"), ("ssi", "u1")])
_INDICATOR = np.full(256, np.nan)
_INDICATOR[ord("0") : ord("9") + 1] = np.arange(10)
_BATCH_BYTES = 1 << 20
_GROUP_MIN_BYTES = 4 << 20
_GROUP_MAX_BYTES = 12 << 20
_GROUP_MAX_SIGNALS = 5
# Optional xarray shortcut. Never assume its private signature is stable.
_DIRECT_DATASET = getattr(xr.Dataset, "_construct_direct", None)

_STATION_FIELDS = {
    "MARKER NAME": "marker_name",
    "MARKER NUMBER": "marker_number",
    "MARKER TYPE": "marker_type",
    "OBSERVER / AGENCY": "observer_agency",
    "REC # / TYPE / VERS": "receiver",
    "ANT # / TYPE": "antenna",
    "ANTENNA: DELTA H/E/N": "antenna_delta_hen",
}
_APPLIED_FIELDS = {
    "SYS / DCBS APPLIED": "dcbs_applied",
    "SYS / PCVS APPLIED": "pcvs_applied",
}
_SNR_CODE = re.compile(r"S[0-9][A-Z0-9]")


def signal_strength_unit(raw: object) -> str | None:
    """Preserve receiver-specific units and normalize the RINEX spelling DBHZ."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.isascii() or not raw.isprintable():
        raise ValueError("SIGNAL STRENGTH UNIT must be printable ASCII text")
    unit = raw.strip()
    if len(unit) > 20:
        raise ValueError("SIGNAL STRENGTH UNIT exceeds 20 characters")
    if unit.upper().replace("-", "").replace(" ", "") == "DBHZ":
        return "dB-Hz"
    return unit or None


def applied_corrections(value: object, label: str) -> list[str]:
    """Validate one or more A1,1X,A17,1X,A40 correction records.

    RINEX 4.02 Table A2 permits blank program and source fields when
    no corrections were applied. Preserve internal spaces in each source.
    """
    if not isinstance(value, str):
        raise ValueError(f"{label} must contain text records")
    records = []
    for line in value.split("\n"):
        if not line.strip():
            continue
        if (
            len(line) > 60
            or not line.isprintable()
            or not "A" <= line[0] <= "Z"
            or (len(line) > 1 and line[1] != " ")
        ):
            raise ValueError(f"invalid {label} record")
        if line[1:].strip():
            records.append(line.rstrip())
    return records


def storage_factors(raw: object, code: str) -> dict[str, int]:
    """Validate the per-signal storage divisors retained on a data variable."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid scale_factors for {code}")
    factors = {}
    for item in raw.split():
        match = re.fullmatch(r"([A-Z*])=([0-9]{1,6})", item)
        if not match:
            raise ValueError(f"invalid scale_factors for {code}")
        system, factor = match[1], int(match[2])
        valid = factor > 0 if system == "*" else factor in (1, 10, 100, 1000)
        if not valid or system in factors:
            raise ValueError(f"invalid scale_factors for {code} in system {system}")
        factors[system] = factor
    return factors


def bds302_renames(codes: Collection[str]) -> dict[str, str]:
    """Map 3.02 BeiDou B1 names to their modern band, without changing other systems.

    RINEX 3.02 Table 7 used 1I/Q/X for 1561.098 MHz. Since 3.03
    these are 2I/Q/X and modern 1X denotes B1C at 1575.42 MHz.
    Some 3.02 files already used 2I/Q/X (RINEX 4.02 Appendix A,
    phase alignment table, note 4).
    """
    renames = {}
    for name in codes:
        if re.fullmatch(r"[CLDS]1[IQX](?:lli|ssi)?", name):
            target = name[0] + "2" + name[2:]
            if target in codes:
                raise ValueError(
                    f"RINEX 3.02 BeiDou B1 has both {name} and {target}. "
                    "Select a single alias before converting."
                )
            renames[name] = target
    return renames


def attach_station_attrs(data: xr.Dataset, header: Mapping[Hashable, Any]) -> None:
    """Keep station metadata and the storage precision of selected signals."""
    for label, key in _STATION_FIELDS.items():
        value = header.get(label, "")[:60].rstrip()
        if value:
            data.attrs[key] = value
    for key in (*_APPLIED_FIELDS.values(), "phase_shifts"):
        if key in header:
            data.attrs[key] = header[key]
    if "glonass_channels" in header:
        data.attrs["glonass_slot_freq"] = _format_slot_freq(header["glonass_channels"])
    if _BIAS_ATTR in header:
        variables = data.variables
        for code, metres in header[_BIAS_ATTR].items():
            for name in (code, "L" + code[1:]):
                if name in variables and "R" in variables[name].attrs.get("systems", ""):
                    variables[name].attrs[_BIAS_ATTR] = metres
    if "SIGNAL STRENGTH UNIT" in header:
        unit = signal_strength_unit(header["SIGNAL STRENGTH UNIT"][:20])
        if unit:
            for name, variable in data.variables.items():
                if _SNR_CODE.fullmatch(str(name)):
                    variable.attrs["units"] = unit
    if scales := header.get("scale_factors"):
        # Avoid the singular CF attribute scale_factor, which would cause
        # NetCDF readers to rescale already normalized observations.
        for name, var in data.variables.items():
            declared = var.attrs.get("systems", "*")
            factors = [f"{s}={scales[s][name]}" for s in declared if name in scales.get(s, {})]
            if factors:
                var.attrs["scale_factors"] = " ".join(factors)


def receiver_offset(field: str) -> float | None:
    """Read the optional offset in seconds. Missing or damaged fields stay unknown."""
    if field.strip():
        try:
            offset = float(field)
            if math.isfinite(offset):
                return offset
        except ValueError:
            pass
    return None


def attach_epoch_coords(
    data: xr.Dataset | xr.DataArray,
    offsets: Sequence[float | None] | np.ndarray,
    flags: Sequence[int] | np.ndarray,
) -> None:
    """Keep optional receiver metadata aligned through slicing and reordering."""
    clocks = np.asarray(offsets, dtype=np.float64)
    if np.isfinite(clocks).any():
        data.coords["receiver_clock_offset"] = ("time", clocks, {"units": "s"})
        # Preserve the original API on bulk reads. Only the coordinate
        # tracks later changes to the time axis.
        if isinstance(data, xr.Dataset):
            data.attrs["time_offset"] = clocks.tolist()
    epoch_flags = np.asarray(flags, dtype=np.int8)
    if epoch_flags.any():
        data.coords["epoch_flag"] = ("time", epoch_flags)


class ObservationRows:
    """Collect only selected observations from a single signal layout.

    Raw text is decoded in batches of about one MiB. Until the final
    satellite list is known we retain *observed* rows only, including their
    epoch and local satellite indices, with no per-system dense arrays.
    """

    def __init__(
        self,
        names: list[str],
        indices: Sequence[int] | np.ndarray,
        indicators: dict[str, int],
        *,
        use_native: bool,
        use_jit: bool,
        numeric: bool = False,
        optional: set[str] | None = None,
        scales: Mapping[str, int] | None = None,
    ) -> None:
        self.names = [*names, *indicators]
        self.satellites: dict[str, int] = {}
        self._fields = len(names)
        self._indicators = list(indicators.values())
        self._use_native = use_native
        self._use_jit = use_jit
        self._numeric = numeric
        self._scales = scales
        # Keep complete (value, LLI, SSI) triples when requested so
        # dropping empty flags needs only one copy.
        self._triples = bool(names) and len(indicators) == 2 * len(names)
        if self._triples:
            self.names[::3] = names
            for label, column in indicators.items():
                self.names[column] = label
        self._required = (
            np.array([name not in optional for name in self.names]) if optional else None
        )

        # Decode a contiguous prefix/suffix selection without ever packing
        # the rest of the line. For a sparse mask gather only chosen cells.
        first = int(indices[0]) if len(indices) else 0
        span = int(indices[-1]) + 1 - first if len(indices) else 0
        # Compact RINEX can arrive as binary float64 rows in native byte
        # order. The same prefix/suffix selection works in either layout.
        size = (24 if indicators else 8) if numeric else _CELL.itemsize
        self._start = first * size
        self._width = span * size
        self._select = None if span == len(indices) else np.asarray(indices, dtype=np.intp) - first
        self._stop = self._start + self._width
        # Limit row overhead as well as total text for narrow selections.
        self._batch_size = min(8192, max(1, _BATCH_BYTES // max(self._width, 1)))
        self._times: list[int] = []
        self._svs: list[int] = []
        self._lines: list[str | bytes] = []
        self._batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]] = []

    def append(self, epoch: int, sv: str, raw: str | bytes) -> None:
        """Record a row, retaining its SV even if no signal matched."""
        index = self.satellites.setdefault(sv, len(self.satellites))
        if not self._fields:
            return
        self._times.append(epoch)
        self._svs.append(index)
        self._lines.append(raw[self._start : self._stop])
        if len(self._lines) >= self._batch_size:
            self._flush()

    def append_packed(
        self, labels: list[str], positions: bytes | np.ndarray, cells: bytes | np.ndarray
    ) -> None:
        """Accept one OBS3 block with its own satellite numbering."""
        if not labels:
            return
        local = np.asarray([self.satellites.setdefault(sv, len(self.satellites)) for sv in labels])
        if not self._fields:
            return
        pairs = np.frombuffer(positions, dtype=np.int64).reshape(-1, 2)
        if self._use_native or self._use_jit:
            values = self._decode_packed(np.frombuffer(cells, dtype=np.uint8), len(pairs))
        else:
            values = self._decode_numpy(np.frombuffer(cells, dtype=_CELL).reshape(len(pairs), -1))
        self._retain(pairs[:, 0], local[pairs[:, 1]], values)

    def _decode_packed(self, packed: np.ndarray, n: int) -> np.ndarray:
        """Decode selected fixed-width fields with either optional backend."""
        backend = _native if self._use_native else _jit
        if not self._indicators:
            return backend.decode_obs_values(packed, n, self._fields)
        decoded = backend.decode_obs_batch(packed, n, self._fields)
        if self._triples:
            return decoded
        # The optional kernels produce triples. Keep only the requested
        # outputs so missing indicators don't triple the working set.
        selected = [*range(0, self._fields * 3, 3), *self._indicators]
        return decoded[:, selected]

    def _decode_numeric(self, n: int, width: int) -> np.ndarray:
        """Select signal and indicator columns from native float64 rows."""
        rows = cast(list[bytes], self._lines)
        packed = b"".join(rows)
        if len(packed) < n * width:
            # Match text padding when a receiver declares fewer fields
            # in the signal count than it lists in the header.
            missing = np.float64(np.nan).tobytes()
            packed = b"".join(row + missing * ((width - len(row)) // 8) for row in rows)
        values = np.frombuffer(packed, dtype=np.float64).reshape(n, -1)
        if self._triples:
            if self._select is None:
                return values
            return values.reshape(n, -1, 3).take(self._select, axis=1).reshape(n, -1)
        if not self._indicators:
            return values if self._select is None else values.take(self._select, axis=1)
        selected = np.array([*range(0, self._fields * 3, 3), *self._indicators])
        if self._select is not None:
            selected = self._select[selected // 3] * 3 + selected % 3
        return values[:, selected]

    def _decode(self) -> np.ndarray:
        n = len(self._lines)
        width = self._width
        if self._numeric:
            return self._decode_numeric(n, width)

        text = "".join(row.ljust(width) for row in cast(list[str], self._lines))
        # Receivers often omit trailing blanks. In particular, a line may
        # end at a completely missing observation or between LLI and SSI.
        flat = text.replace("\n", " ").replace("\r", " ").encode("ascii", errors="replace")
        cells = np.frombuffer(flat, dtype=_CELL).reshape(n, -1)
        if self._select is not None:
            cells = cells.take(self._select, axis=1)

        if self._use_native or self._use_jit:
            return self._decode_packed(cells.view(np.uint8).reshape(-1), n)
        return self._decode_numpy(cells)

    def _decode_numpy(self, cells: np.ndarray) -> np.ndarray:
        values = _numbers(cells)
        if not self._indicators:
            return values
        out = np.empty((len(cells), len(self.names)))
        if self._triples:
            out[:, ::3] = values
            out[:, 1::3] = _INDICATOR[cells["lli"]]
            out[:, 2::3] = _INDICATOR[cells["ssi"]]
            return out
        out[:, : self._fields] = values
        for j, col in enumerate(self._indicators, start=self._fields):
            field, indicator = divmod(col, 3)
            key = "lli" if indicator == 1 else "ssi"
            out[:, j] = _INDICATOR[cells[key][:, field]]
        return out

    def _retain(self, times: np.ndarray, satellites: np.ndarray, values: np.ndarray) -> None:
        names = self.names
        if self._required is not None:
            # An optional indicator can first appear hours into a
            # station-day. Retain it only in batches where it occurs.
            keep = self._required | np.isfinite(values).any(axis=0)
            if not keep.all():
                names = [name for name, seen in zip(names, keep) if seen]
                values = values[:, keep]
        self._batches.append((times, satellites, values, names))

    def _flush(self) -> None:
        if self._lines:
            self._retain(np.asarray(self._times), np.asarray(self._svs), self._decode())
            self._times.clear()
            self._svs.clear()
            self._lines.clear()

    def empty_indicators(self, optional: set[str]) -> set[str]:
        """Find entirely absent flags before allocating time-by-SV outputs."""
        self._flush()
        return optional.difference(name for _, _, _, names in self._batches for name in names)

    def write(self, indices: dict[str, int], variables: dict[str, np.ndarray]) -> None:
        """Project batches directly into the final time-by-SV arrays."""
        self._flush()
        to_global = np.asarray([indices[sv] for sv in self.satellites])
        for times, svs, values, names in self._batches:
            positions = times * len(indices) + to_global[svs]
            for name, column in zip(names, values.T):
                # Apply scaling to measurements only, after column selection
                # and before mixing systems that can have different factors.
                # Numeric CRINEX columns may be backed by immutable bytes.
                if self._scales and name in self._scales:
                    column = column / self._scales[name]
                variables[name].ravel()[positions] = column
        self._batches.clear()


def _signal_arrays(names: Sequence[str], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Initialize independent, writable time-by-satellite slices in bounded groups.

    Several medium-sized arrays together can use large pages on systems
    where NumPy requests them. Cap both the bytes and signal count because
    keeping any view alive retains its whole allocation.
    """
    keys = list(dict.fromkeys(names))
    size = math.prod(shape) * np.dtype(np.float64).itemsize
    count = min(_GROUP_MAX_SIGNALS, _GROUP_MAX_BYTES // max(size, 1))
    if count < 2 or size * min(count, len(keys)) < _GROUP_MIN_BYTES:
        return {name: np.full(shape, np.nan) for name in keys}
    arrays: dict[str, np.ndarray] = {}
    for start in range(0, len(keys), count):
        batch = keys[start : start + count]
        if len(batch) == 1 or size * len(batch) < _GROUP_MIN_BYTES:
            arrays.update((name, np.full(shape, np.nan)) for name in batch)
        else:
            block = np.full((len(batch), *shape), np.nan)
            arrays.update(zip(batch, block, strict=True))
    return arrays


def assemble_observations(
    groups: Sequence[ObservationRows],
    times: list[int],
    names: Sequence[str],
    *,
    systems: dict[str, str] | None = None,
) -> xr.Dataset:
    """Allocate each output variable once, even across shared signal codes."""
    svs = sorted({sv for group in groups for sv in group.satellites})
    coords = {"sv": svs, "time": np.asarray(times, dtype=np.int64).view("datetime64[ns]")}
    if not svs or not times:
        return xr.Dataset(coords=coords)
    indices = {sv: j for j, sv in enumerate(svs)}
    variables = _signal_arrays(names, (len(times), len(svs)))
    for group in groups:
        group.write(indices, variables)
    # Every field was allocated against exactly the same two axes. Avoid
    # xarray's general merge and alignment for each tiny streaming block.
    # Let xarray create the coordinate indexes and calculate dimensions.
    data_vars: dict[Hashable, xr.Variable] = {}
    for name, array in variables.items():
        attrs = {"systems": systems[name]} if systems is not None else None
        data_vars[name] = xr.Variable(("time", "sv"), array, attrs)
    if _DIRECT_DATASET is not None and not data_vars.keys() & coords.keys():
        axis = xr.Coordinates(coords)
        try:
            return _DIRECT_DATASET(
                variables={**data_vars, **axis.variables},
                coord_names=set(coords),
                indexes=dict(axis.xindexes),
            )
        except TypeError:
            # Unknown xarray calling convention. Keep the public path.
            pass
    return xr.Dataset(data_vars, coords=coords)
