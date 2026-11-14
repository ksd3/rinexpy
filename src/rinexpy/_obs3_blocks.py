"""Read plain OBS3/4 text in blocks while retaining Python epoch semantics."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import IO, NamedTuple

import numpy as np

from . import _native, _obs3_numpy
from ._obs import ObservationRows

log = logging.getLogger(__name__)
_BLOCK_CHARS = 1 << 19
_MARKER_CHARS = 1 << 18
_BATCH_CELLS = 1 << 17


def _blocks(stream: IO[str]) -> Iterator[str]:
    """Finish the current line and the last epoch, even in a truncated file."""
    pending = ""
    while text := stream.read(_BLOCK_CHARS):
        pieces = [pending, text]
        pending = ""
        if not text.endswith("\n"):
            pieces.append(stream.readline())
        # Three count columns allow at most 999 records. Bound read-ahead
        # even if a marker is missing. Reuse the first marker we encounter.
        for _ in range(999):
            line = stream.readline()
            if not line or line.startswith(">"):
                pending = line
                break
            pieces.append(line)
        # Drop the original read before packing the joined rows.
        text = "".join(pieces)
        del pieces
        yield text
    if pending:
        yield pending


def _marker_blocks(stream: IO[str]) -> Iterator[str]:
    """Time-only scans need complete lines but can split an epoch anywhere."""
    while text := stream.read(_MARKER_CHARS):
        if not text.endswith("\n"):
            text += stream.readline()
        yield text


class BlockRows(NamedTuple):
    """Reference to the records after an already selected epoch marker."""

    block: bytes
    start: int
    n_records: int


class Obs3Blocks:
    """Scan for markers without materializing individual observation lines."""

    def __init__(self, stream: IO[str], *, markers_only: bool = False) -> None:
        self._blocks = _marker_blocks(stream) if markers_only else _blocks(stream)
        self.block = ""
        self._encoded: bytes | None = None
        self.position = 0

    def next_header(self) -> str:
        while True:
            # A single-byte find uses memchr even on long records. A '>'
            # inside a comment or malformed field is never an epoch.
            marker = self.block.find(">", self.position)
            while marker >= 0:
                if marker == 0 or self.block[marker - 1] == "\n":
                    self.position = marker
                    return self.readline()
                marker = self.block.find(">", marker + 1)
            self.block = next(self._blocks, "")
            self._encoded = None
            self.position = 0
            if not self.block:
                return ""

    def readline(self) -> str:
        """Read one marker or special event record within its block."""
        start = self.position
        end = self.block.find("\n", start)
        self.position = end + 1 if end >= 0 else len(self.block)
        return self.block[start : self.position]

    def rows(self, count: int) -> BlockRows:
        """Encode a selected block just once, even across many small chunks."""
        if self._encoded is None:
            self._encoded = self.block.encode("ascii")
        return BlockRows(self._encoded, self.position, count)


class PackedEpochs:
    """Group selected epochs from one block and pack just the requested fields."""

    def __init__(
        self,
        groups: list[ObservationRows],
        layouts: list[tuple[str, list[int]]],
        *,
        native: bool,
    ) -> None:
        self._groups = groups
        self._layouts = layouts
        self._pack = _native.pack_obs3_rows if native else _obs3_numpy.pack_obs3_rows
        self._satellite_index: set[str] | None = None
        self._width = max(1, max((len(fields) for _, fields in layouts), default=0))
        self._block = b""
        self._epochs: list[tuple[int, int, int]] = []
        self._cells = 0

    @classmethod
    def for_index(
        cls, systems: Iterable[str], satellites: set[str], *, native: bool
    ) -> PackedEpochs:
        """Request distinct labels only, without positions or measurement buffers."""
        index = cls([], [(system, []) for system in systems], native=native)
        index._satellite_index = satellites
        return index

    def append(self, i: int, rows: BlockRows) -> None:
        # Even a short text file can declare hundreds of missing fields.
        # Bound padded output separately from input, allowing one full
        # epoch (at most 999 x 999 cells) to exceed the target batch size.
        cells = rows.n_records * self._width
        if self._block is not rows.block or self._cells + cells > _BATCH_CELLS:
            self.flush()
            self._block = rows.block
        self._epochs.append((i, rows.start, rows.n_records))
        self._cells += cells

    def flush(self) -> None:
        if not self._epochs:
            return
        assert self._pack is not None
        packed, truncated = self._pack(
            self._block, np.asarray(self._epochs, dtype=np.int64), self._layouts
        )
        for index in truncated:
            log.warning("truncated OBS3 epoch at index %d", self._epochs[index][0])
        if self._satellite_index is not None:
            for labels, _, _ in packed:
                self._satellite_index.update(labels)
        else:
            for group, (labels, positions, cells) in zip(self._groups, packed, strict=True):
                group.append_packed(labels, positions, cells)
        self._epochs.clear()
        self._cells = 0
