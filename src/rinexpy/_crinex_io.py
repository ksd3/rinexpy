"""Adapt an incremental Compact RINEX decoder to the readers' text interface."""

from __future__ import annotations

import io
from collections.abc import Callable, Container, Iterator
from functools import partial
from typing import IO

from . import _native
from ._types import FileLike
from .crinex import _LINE_LIMIT, _CompactRows, _has_native_decoder, _iter_crinex

_PROBE_LIMIT = 1024  # first_nonblank_line reads up to ten 86-character header records


def numeric_rows(
    stream: IO[str], source: FileLike, systems: Container[str], indicators: bool
) -> _CompactRows | None:
    """Allow private readers to consume numeric blocks after the text header.

    An explicitly supplied, already opened text stream must remain readable
    and seekable in character offsets, even after a partial observation read.
    """
    if stream is source or not isinstance(stream, RecordStream):
        return None
    compact = stream._compact
    if compact is not None:
        compact.systems = systems
        compact.indicators = indicators
    return compact


def borrowed_records(source: IO[str]) -> Iterator[str]:
    """Read caller-owned, one-way text streams without closing them."""
    while line := source.readline(_LINE_LIMIT + 1):
        if len(line) > _LINE_LIMIT:
            raise ValueError("overlong RINEX record")
        yield line


class RecordStream(io.TextIOBase):
    """Read complete records lazily, retaining only a partially consumed line.

    Header inspection calls ``seek(0)`` several times. When the input is
    seekable a backward seek can restart the decoder and replay records.
    For a one-way stream keep a small initial prefix for header probes.
    The caller retains ownership of the source throughout.
    """

    def __init__(self, source: IO[str], decode: Callable[[IO[str]], Iterator[str]]) -> None:
        super().__init__()
        self._source = source
        self._compact = None
        if (
            decode is _iter_crinex
            and _has_native_decoder()
            and hasattr(_native.CrinexSVDecoder, "decode_values")
        ):
            self._compact = _CompactRows(source)
            decode = partial(_iter_crinex, compact=self._compact)
        self._decode = decode
        self._lines = decode(source)
        self._tail = ""
        self._position = 0
        self._seekable = getattr(source, "seekable", lambda: False)()
        self._prefix: list[str] | None = None if self._seekable else []
        self._cursor = 0

    def _check_open(self) -> None:
        if self.closed:
            raise ValueError("I/O operation on closed file")

    def readable(self) -> bool:
        self._check_open()
        return True

    def seekable(self) -> bool:
        self._check_open()
        return self._seekable

    def tell(self) -> int:
        self._check_open()
        return self._position

    def readline(self, size: int | None = -1, /) -> str:  # type: ignore[override]
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size == 0:
            return ""
        if self._tail:
            line = self._tail
            self._tail = ""
        elif self._prefix is not None and self._cursor < len(self._prefix):
            line = self._prefix[self._cursor]
            self._cursor += 1
        else:
            line = next(self._lines, "")
            if self._prefix is not None and line:
                self._prefix.append(line)
                self._cursor += 1
        if size is not None and 0 <= size < len(line):
            self._tail = line[size:]
            line = line[:size]
        self._position += len(line)
        if self._prefix is not None and self._position > _PROBE_LIMIT:
            self._prefix = None
        return line

    def read(self, size: int | None = -1, /) -> str:
        self._check_open()
        if size is None or size < 0:
            return "".join(self)
        parts = []
        while size and (line := self.readline(size)):
            parts.append(line)
            size -= len(line)
        return "".join(parts)

    def _finish(self) -> None:
        close = getattr(self._lines, "close", None)
        if close is not None:
            close()
        self._tail = ""
        self._prefix = None

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._finish()
        finally:
            del self._source, self._decode, self._compact
            super().close()

    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        self._check_open()
        if whence == io.SEEK_CUR and offset == 0:
            return self._position
        if not self._seekable:
            if whence != io.SEEK_SET or offset or self._prefix is None:
                raise io.UnsupportedOperation("cannot seek outside the header probe")
            self._position = self._cursor = 0
            self._tail = ""
            return 0
        if whence == io.SEEK_END and offset == 0:
            while self.readline():
                pass
            return self._position
        if whence != io.SEEK_SET:
            raise io.UnsupportedOperation("only absolute seeks are supported")
        if offset < 0:
            raise ValueError("negative seek position")
        if offset < self._position:
            self._finish()
            self._source.seek(0)
            self._lines = self._decode(self._source)
            self._position = 0
        while self._position < offset:
            if not self.readline(offset - self._position):
                self._position = offset
        return self._position
