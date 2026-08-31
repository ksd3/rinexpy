"""Incremental NTRIP response framing shared by blocking and asyncio clients."""

from __future__ import annotations

_MAX_HEADER = 65536


class CasterResponse:
    """Split the v1 status line or v2 HTTP headers from the binary payload."""

    def __init__(self) -> None:
        self._header = bytearray()
        self._offset = 0
        self._reading_body = False
        self._remaining: int | None = None

    @property
    def done(self) -> bool:
        return self._remaining == 0

    def feed(self, data: bytes) -> bytes:
        """Consume one socket read and return any payload immediately."""
        if not self._reading_body:
            self._header.extend(data)
            while not self._reading_body:
                end = self._header.find(b"\n", self._offset)
                if end >= _MAX_HEADER or (end < 0 and len(self._header) >= _MAX_HEADER):
                    raise ConnectionError("NTRIP response header exceeds 64 KiB")
                if end < 0:
                    return b""
                line = bytes(self._header[self._offset : end]).removesuffix(b"\r")
                if self._offset == 0:
                    status = line.split(maxsplit=2)
                    if (
                        len(status) < 2
                        or status[0] not in (b"ICY", b"HTTP/1.0", b"HTTP/1.1")
                        or status[1] != b"200"
                    ):
                        raise ConnectionError(f"NTRIP caster rejected request: {line[:80]!r}")
                    # An ICY response ends with its first CRLF. Searching
                    # for a blank line here would consume binary data.
                    self._reading_body = status[0] == b"ICY"
                elif not line:
                    self._reading_body = True
                else:
                    self._field(line)
                self._offset = end + 1
            data = bytes(self._header[self._offset :])
            self._header.clear()

        if self._remaining is None:
            return data
        result = data[: self._remaining]
        self._remaining -= len(result)
        return result

    def _field(self, line: bytes) -> None:
        """Validate the fields that affect stream framing and content type."""
        key, sep, value = line.partition(b":")
        if not sep or not key:
            raise ConnectionError("malformed NTRIP response header")
        key, value = key.lower(), value.strip().lower()
        if key == b"content-length":
            if not value.isdigit() or len(value) > 20:
                raise ConnectionError("invalid NTRIP response length")
            size = int(value)
            if self._remaining is not None and size != self._remaining:
                raise ConnectionError("conflicting NTRIP response lengths")
            self._remaining = size
        if key == b"content-type" and value.split(b";")[0].strip() in (
            b"gnss/sourcetable",
            b"text/html",
        ):
            raise ConnectionError("NTRIP caster returned a catalogue or web page")

    def finish(self) -> None:
        """Validate the message when the peer closes the connection."""
        if not self._reading_body or self._remaining:
            raise ConnectionError("incomplete NTRIP response")
