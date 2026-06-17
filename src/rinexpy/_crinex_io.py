"""Adapt an incremental Compact RINEX decoder to the readers' text interface."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator
from typing import IO


class RecordStream(io.TextIOBase):
    """Read complete records lazily, retaining only a partially consumed line.

    Header inspection calls ``seek(0)`` several times. When the input is
    seekable a backward seek can restart the decoder and replay records.
    The caller retains ownership of the encoded source throughout.
    """

    def __init__(self, source: IO[str], decode: Callable[[IO[str]], Iterator[str]]) -> None:
        super().__init__()
        self._source = source
        self._decode = decode
        self._lines = decode(source)
        self._tail = ""
        self._position = 0

    def _check_open(self) -> None:
        if self.closed:
            raise ValueError("I/O operation on closed file")

    def readable(self) -> bool:
        self._check_open()
        return True

    def seekable(self) -> bool:
        self._check_open()
        return self._source.seekable()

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
        else:
            line = next(self._lines, "")
        if size is not None and 0 <= size < len(line):
            self._tail = line[size:]
            line = line[:size]
        self._position += len(line)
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

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._finish()
        finally:
            del self._source
            super().close()

    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        self._check_open()
        if whence == io.SEEK_CUR and offset == 0:
            return self._position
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
