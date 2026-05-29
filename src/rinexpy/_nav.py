"""Fixed-width broadcast ephemeris parsing shared by the NAV readers."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import xarray as xr

log = logging.getLogger(__name__)

# RINEX reports these GLONASS and SBAS components in km, km/s and km/s².
KM_FIELDS = frozenset({"X", "Y", "Z", "dX", "dY", "dZ", "dX2", "dY2", "dZ2"})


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


def pack_nav(head: str, body: list[str], start: int) -> str:
    """Keep each field in place even when a receiver trims trailing blanks."""
    # The clock polynomial has three columns. Continuations have four.
    # NUL pads an omitted field in the fixed-width NumPy byte array.
    raw = head[start + 19 : start + 76].rstrip().ljust(57, "\0")
    for line in body:
        raw += line[start : start + 76].rstrip().ljust(76, "\0")
    return raw.replace("D", "E").replace("d", "e")


@dataclass
class NavBatch:
    """One constellation's records, in the order they appeared in the file."""

    fields: list[str]
    zero_missing: bool = False
    nullable: frozenset[str] = frozenset()
    times: list[datetime] = field(default_factory=list)
    svs: list[str] = field(default_factory=list)
    raws: list[str] = field(default_factory=list)
    _counts: dict[tuple[str, datetime], int] = field(default_factory=dict)

    def add(self, sv: str, epoch: datetime, raw: str) -> None:
        key = (sv, epoch)
        count = self._counts.get(key, 0)
        self._counts[key] = count + 1
        self.svs.append(f"{sv}_{count}" if count else sv)
        self.times.append(epoch)
        self.raws.append(raw)

    def decode(self) -> np.ndarray:
        """Cast all D19.12 cells in a single pass, including adjacent signs."""
        width = len(self.fields)
        raw = np.asarray(self.raws, dtype=f"S{width * 19}").view("S19").reshape(-1, width)
        if not self.zero_missing:
            raw[(raw == b"") | (raw == b" " * 19)] = b"nan"
            return raw.astype(float)

        # NAV 3 fills required cells with zero. Preserve an unknown
        # GLONASS status or health flag as NaN, distinct from a zero bitmask.
        blanks = np.array([b"nan" if f in self.nullable else b"0" for f in self.fields])
        np.copyto(raw, blanks, where=raw == b" " * 19)
        defaults = np.array(
            [b"nan" if f in self.nullable or f.startswith("spare") else b"0" for f in self.fields]
        )
        np.copyto(raw, defaults, where=raw == b"")
        try:
            return raw.astype(float)
        except ValueError:
            # Preserve NAV 3's tolerance for malformed numeric fields. Keep
            # the scalar fallback off the common path for valid products.
            log.warning("invalid NAV numeric field, substituting zero")
            values = np.zeros(raw.shape)
            for idx, cell in np.ndenumerate(raw):
                try:
                    values[idx] = float(cell)
                except ValueError:
                    pass
            return values


def nav_dataset(batches: dict[str, NavBatch]) -> xr.Dataset:
    """Scatter each batch onto a common time and satellite grid."""
    epochs = sorted({t for batch in batches.values() for t in batch.times})
    labels = sorted({sv for batch in batches.values() for sv in batch.svs})
    time_index = {t: i for i, t in enumerate(epochs)}
    sv_index = {sv: i for i, sv in enumerate(labels)}

    fields = list(dict.fromkeys(f for system in sorted(batches) for f in batches[system].fields))
    buffer = np.full((len(fields), len(epochs), len(labels)), np.nan)
    data = dict(zip(fields, buffer, strict=True))
    for system in sorted(batches):
        batch = batches[system]
        it = np.fromiter(map(time_index.__getitem__, batch.times), np.intp)
        js = np.fromiter(map(sv_index.__getitem__, batch.svs), np.intp)
        for name, values in zip(batch.fields, batch.decode().T, strict=True):
            if system in {"R", "S"} and name in KM_FIELDS:
                values *= 1000.0
            data[name][it, js] = values

    return xr.Dataset(
        {name: (("time", "sv"), values) for name, values in data.items()},
        coords={"time": np.asarray(epochs, dtype="datetime64[ns]"), "sv": labels},
    )
