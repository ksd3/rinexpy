"""Fixed-width broadcast ephemeris parsing shared by the NAV readers."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import xarray as xr

from ._common import _TIME_SYSTEMS
from ._time import datetime_to_ns, parse_nav2_epoch, parse_nav3_epoch

log = logging.getLogger(__name__)

# Duplicate suffixes are generated only on dense axes and start at one.
NAV_LABEL = re.compile(r"([A-Z][0-9]{2})(?:_([1-9][0-9]*))?")

# Keep the model inputs shared with propagation. A missing coefficient
# and an actual zero transmit very different information.
CLOCK_FIELDS = ("SVclockBias", "SVclockDrift", "SVclockDriftRate")
KEPLERIAN_FIELDS = (
    "sqrtA",
    "Eccentricity",
    "DeltaN",
    "M0",
    "omega",
    "Cuc",
    "Cus",
    "Cic",
    "Cis",
    "Crc",
    "Crs",
    "Io",
    "IDOT",
    "Omega0",
    "OmegaDot",
)

# RINEX reports these GLONASS and SBAS components in km, km/s and km/s².
KM_FIELDS = frozenset({"X", "Y", "Z", "dX", "dY", "dZ", "dX2", "dY2", "dZ2"})


def utc_week_seconds(times: np.ndarray) -> np.ndarray:
    """UTC seconds since Sunday midnight, on the NAV epoch's civil time scale."""
    elapsed = times - np.datetime64("1980-01-06")
    return (elapsed % np.timedelta64(7, "D")) / np.timedelta64(1, "s")


def glonass_frame_offset(tow: np.ndarray, frames: np.ndarray, *, version: float) -> np.ndarray:
    """Seconds from Toc to the nearest occurrence of GLONASS frame time.

    RINEX 2.11 uses seconds of the UTC day. RINEX 3.05 Table A10 and
    RINEX 4.02 Table A15 use seconds of the UTC week. A frame on the
    other side of midnight can belong to the adjacent day or week.
    """
    period = 86400 if version < 3 else 604800
    valid = (frames >= 0) & (frames < period)
    if version >= 3:
        # RINEX 4.02 §6.11 also permits signed adjustments by ±604800
        # to express a transmission relative to the clock epoch's week.
        valid |= np.abs(frames - tow) <= period / 2
    elapsed = np.where(valid, frames, np.nan) - tow
    return (elapsed + period / 2) % period - period / 2


def nav_blocks(stream: Iterable[str]) -> Iterator[tuple[str, list[str]]]:
    """Split NAV 2/3 records at each new PRN, including after a short record."""
    head = ""
    body: list[str] = []
    for line in stream:
        # A one-digit RINEX 2 PRN has one leading space. Continuation
        # lines always begin with at least three spaces in both versions.
        if line.startswith("  "):
            # Even corrupt input cannot grow a single block without bound.
            if len(body) < 7:
                body.append(line)
        elif line.strip():
            if head:
                yield head, body
            head = line
            body = []
    if head:
        yield head, body


def nav_times(headers: Iterable[str], *, version: int) -> np.ndarray:
    """Parse each distinct clock field once, even across many satellites."""
    parser = parse_nav2_epoch if version == 2 else parse_nav3_epoch
    # Version 2 uses a two-character PRN and versions 3/4 use three.
    start = 2 if version == 2 else 3
    stamps = {line[start : start + 20] for line in headers}
    prefix = " " * start
    times: set[int] = set()
    for stamp in stamps:
        try:
            epoch = parser(prefix + stamp)
        except ValueError:
            continue
        # Distinct padding choices can represent the same epoch.
        times.add(datetime_to_ns(epoch) // 1_000_000)
    return np.asarray(sorted(times), dtype="datetime64[ms]")


def pack_nav(head: str, body: list[str], start: int) -> str:
    """Keep each field in place even when a receiver trims trailing blanks."""
    # The clock polynomial has three columns. Continuations have four.
    # NUL pads an omitted field in the fixed-width NumPy byte array.
    end = start + 76
    rows = [head[start + 19 : end].rstrip().ljust(57, "\0")]
    for line in body:
        rows.append(line[start:end].rstrip().ljust(76, "\0"))
    return "".join(rows).replace("D", "E").replace("d", "e")


@dataclass
class NavBatch:
    """One message layout's records, in the order they appeared in the file."""

    fields: list[str]
    zero_missing: bool = False
    nullable: frozenset[str] = frozenset()
    times: list[datetime] = field(default_factory=list)
    svs: list[str] = field(default_factory=list)
    raw: bytearray = field(default_factory=bytearray)
    positions: list[int] = field(default_factory=list)
    # Shared across layouts in NAV 4, where the same PRN can transmit
    # distinct message types for the same clock epoch.
    counts: dict[tuple[str, datetime], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._width = len(self.fields) * 19
        self._labels: dict[str, str] = {}

    def add(self, sv: str, epoch: datetime, raw: str, *, record: int | None) -> None:
        sv = self._labels.setdefault(sv, sv)
        if record is None:
            # Dense grids need distinct satellite labels for simultaneous
            # broadcasts. A record axis can keep the physical PRN unaltered.
            key = (sv, epoch)
            count = self.counts.get(key, 0)
            self.counts[key] = count + 1
            if count:
                sv = f"{sv}_{count}"
        else:
            self.positions.append(record)
        self.svs.append(sv)
        self.times.append(epoch)
        # NAV 2 omits spare columns, and GLONASS 3.05 records may lack
        # the extension. Keep one fixed-width row in both cases.
        if len(raw) != self._width:
            raw = raw[: self._width].ljust(self._width, "\0")
        # Keep damaged non-ASCII cells at their original width. Numeric
        # conversion applies the same fallback as for corrupt ASCII.
        self.raw += raw.encode("ascii", "replace")

    def decode(self) -> np.ndarray:
        """Consume the fixed-width bytes once, without copying the text."""
        raw = np.frombuffer(self.raw, dtype="S19").reshape(-1, len(self.fields))
        self.raw = bytearray()
        if not self.zero_missing:
            raw[(raw == b"") | (raw == b" " * 19)] = b"nan"
        else:
            # Preserve unknown orbit, clock and health parameters as NaN,
            # distinct from measured zeroes. Retain legacy auxiliary defaults.
            blanks = np.array([b"nan" if f in self.nullable else b"0" for f in self.fields])
            np.copyto(raw, blanks, where=raw == b" " * 19)
            defaults = np.array(
                [
                    b"nan" if f in self.nullable or f.startswith("spare") else b"0"
                    for f in self.fields
                ]
            )
            np.copyto(raw, defaults, where=raw == b"")
        # Failure in one D19.12 cell must not send a full day of valid
        # records through a Python scalar loop. Convert blocks directly
        # into the result, retrying just the affected rows.
        values = np.empty(raw.shape)
        warned = False
        block_size = 64
        for start in range(0, len(raw), block_size):
            block = raw[start : start + block_size]
            target = values[start : start + block_size]
            try:
                target[:] = block
            except ValueError:
                if not warned:
                    log.warning("invalid NAV numeric field, using the missing-value default")
                    warned = True
                for idx, cell in np.ndenumerate(block):
                    try:
                        target[idx] = float(cell)
                    except ValueError:
                        use_zero = self.zero_missing and self.fields[idx[1]] not in self.nullable
                        target[idx] = 0.0 if use_zero else np.nan
        return values


def _datetime64(times: list[datetime], *, repeated: bool = False) -> np.ndarray:
    convert: Callable[[datetime], int] = datetime_to_ns
    if repeated and len(times) >= 32:
        # A GPS file may have hundreds of messages but only a few dozen
        # clock epochs. A sparse SBAS stream can have one epoch per record.
        unique = set(times)
        if len(unique) * 3 < len(times) * 2:
            convert = {epoch: datetime_to_ns(epoch) for epoch in unique}.__getitem__
    ns = np.fromiter(map(convert, times), np.int64, count=len(times))
    return ns.view("datetime64[ns]")


def _columns(system: str, batch: NavBatch) -> dict[str, np.ndarray]:
    """Expose named fields as views, scaling GLONASS/SBAS motion once."""
    columns = dict(zip(batch.fields, batch.decode().T, strict=True))
    columns.pop("", None)
    if system[0] in {"R", "S"}:
        for name in KM_FIELDS:
            columns[name] *= 1000.0
    return columns


def nav_dataset(
    batches: dict[str, NavBatch],
    *,
    records: bool,
    message_types: bool = False,
) -> xr.Dataset:
    """Scatter batches by system (plus message type for NAV 4)."""
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    coords: dict[str, Any]
    indices: dict[str, tuple[np.ndarray, ...]] = {}
    decoded: dict[str, dict[str, np.ndarray]] = {}
    for system, batch in batches.items():
        # Release the input as each layout is decoded, before allocating
        # the output grid. Duplicate counters are no longer needed.
        batch.counts.clear()
        decoded[system] = _columns(system, batch)
    # RINEX 4.02 §4.1.7. The same calendar label may denote different
    # instants in a mixed NAV file. Preserve the original labels and carry
    # the time system along the satellite axis, even after slicing.
    scales = {_TIME_SYSTEMS[key[0]] for key in batches}
    attrs = {"time_system": next(iter(scales))} if len(scales) == 1 else {}
    if records and len(batches) == 1:
        # With a single layout, file order is already the result order.
        # Every column can share the one decoded allocation.
        system, batch = next(iter(batches.items()))
        coords = {
            "time": ("record", _datetime64(batch.times, repeated=True)),
            "sv": ("record", np.asarray(batch.svs, dtype="U3")),
            "time_system": ("record", np.full(len(batch.times), attrs["time_system"], dtype="U3")),
        }
        if message_types:
            coords["message_type"] = ("record", np.full(len(batch.times), system[1:], dtype=object))
        return xr.Dataset(
            {name: ("record", v) for name, v in decoded[system].items()}, coords=coords, attrs=attrs
        )

    if records:
        n = sum(len(batch.times) for batch in batches.values())
        dims = ("record",)
        shape = (n,)
        epoch_coord = np.empty(n, dtype="datetime64[ns]")
        sv_coord = np.empty(n, dtype="U3")
        scale_coord = np.empty(n, dtype="U3")
        for system, batch in batches.items():
            idx = np.asarray(batch.positions, dtype=np.intp)
            indices[system] = (idx,)
            epoch_coord[idx] = _datetime64(batch.times, repeated=True)
            sv_coord[idx] = batch.svs
            scale_coord[idx] = _TIME_SYSTEMS[system[0]]
        coords = {
            "time": ("record", epoch_coord),
            "sv": ("record", sv_coord),
            "time_system": ("record", scale_coord),
        }
    else:
        epochs = sorted({t for batch in batches.values() for t in batch.times})
        labels = sorted({sv for batch in batches.values() for sv in batch.svs})
        dims = ("time", "sv")
        shape = (len(epochs), len(labels))
        time_index = {t: i for i, t in enumerate(epochs)}
        sv_index = {sv: i for i, sv in enumerate(labels)}
        for system, batch in batches.items():
            it = np.fromiter(map(time_index.__getitem__, batch.times), np.intp)
            js = np.fromiter(map(sv_index.__getitem__, batch.svs), np.intp)
            indices[system] = it, js
        coords = {
            "time": _datetime64(epochs),
            "sv": labels,
            "time_system": ("sv", np.asarray([_TIME_SYSTEMS[sv[0]] for sv in labels], dtype="U3")),
        }

    # Unnamed padding slots preserve the physical layout without
    # allocating entire grid variables for reserved columns.
    fields = list(dict.fromkeys(name for key in sorted(decoded) for name in decoded[key]))
    buffer = np.full((len(fields), *shape), np.nan)
    data = dict(zip(fields, buffer, strict=True))
    if message_types:
        # A dense grid can be mostly empty. Each object is a reference to
        # one of a small number of shared strings, including the empty one.
        messages = np.full(shape, "", dtype=object)
        coords["message_type"] = (dims, messages)
    for key in batches:
        if message_types:
            messages[indices[key]] = key[1:]
        for name, values in decoded.pop(key).items():
            data[name][indices[key]] = values

    return xr.Dataset(
        {name: (dims, values) for name, values in data.items()}, coords=coords, attrs=attrs
    )
