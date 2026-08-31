"""Incremental NTRIP response framing shared by blocking and asyncio clients."""

from __future__ import annotations

_MAX_HEADER = 65536


class CasterResponse:
    """Split the v1 status line or v2 HTTP headers from the binary payload."""

    def __init__(self, *, catalogue: bool = False) -> None:
        self._catalogue = catalogue
        self._legacy_table = False
        self._chunks: _ChunkDecoder | None = None
        self._header = bytearray()
        self._offset = 0
        self._reading_body = False
        self._remaining: int | None = None

    @property
    def done(self) -> bool:
        if not self._reading_body:
            return False
        return self._chunks.done if self._chunks is not None else self._remaining == 0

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
                    legacy = b"SOURCETABLE" if self._catalogue else b"ICY"
                    if (
                        len(status) < 2
                        or status[0] not in (legacy, b"HTTP/1.0", b"HTTP/1.1")
                        or status[1] != b"200"
                    ):
                        raise ConnectionError(f"NTRIP caster rejected request: {line[:80]!r}")
                    # An ICY response ends with its first CRLF. Searching
                    # for a blank line here would consume binary data.
                    self._reading_body = status[0] == b"ICY"
                    self._legacy_table = status[0] == b"SOURCETABLE"
                elif self._legacy_table and line.startswith(
                    (b"CAS;", b"NET;", b"STR;", b"ENDSOURCETABLE")
                ):
                    # Old casters can start the table immediately after
                    # the success line, without HTTP headers.
                    self._reading_body = True
                    break
                elif not line:
                    self._reading_body = True
                else:
                    self._field(line)
                self._offset = end + 1
            data = bytes(self._header[self._offset :])
            self._header.clear()

        if self._chunks is not None:
            return self._chunks.feed(data)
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
        if key == b"content-type":
            mime = value.split(b";")[0].strip()
            if mime == b"text/html" or (mime == b"gnss/sourcetable" and not self._catalogue):
                raise ConnectionError("NTRIP caster returned a catalogue or web page")
        if key == b"transfer-encoding":
            if value != b"chunked" or self._chunks is not None:
                raise ConnectionError("unsupported NTRIP transfer encoding")
            self._chunks = _ChunkDecoder()
        if key == b"content-encoding" and value != b"identity":
            raise ConnectionError("unsupported NTRIP content encoding")

    def finish(self) -> None:
        """Validate the message when the peer closes the connection."""
        if (
            not self._reading_body
            or self._remaining
            or (self._chunks is not None and not self.done)
        ):
            raise ConnectionError("incomplete NTRIP response")


class _ChunkDecoder:
    """Incremental HTTP chunked transfer coding (RFC 9112 section 7.1).

    Emit partial payloads on receipt. A chunk size is a byte counter,
    never a requested allocation. Only an unfinished control line is kept.
    """

    def __init__(self) -> None:
        self.done = False
        self._line = bytearray()
        self._state = "size"
        self._left = 0
        self._trailers = 0

    def feed(self, data: bytes) -> bytes:
        result = bytearray()
        i = 0
        while i < len(data) and not self.done:
            if self._state == "data":
                n = min(self._left, len(data) - i)
                result.extend(data[i : i + n])
                i += n
                self._left -= n
                if self._left == 0:
                    self._state = "end"
                continue

            newline = data.find(b"\n", i)
            end = newline + 1 if newline >= 0 else len(data)
            if len(self._line) + end - i > 8192:
                raise ConnectionError("oversized NTRIP chunk control line")
            self._line.extend(data[i:end])
            i = end
            if newline < 0:
                break
            if not self._line.endswith(b"\r\n"):
                raise ConnectionError("invalid NTRIP chunk delimiter")
            line = self._line[:-2]
            self._line.clear()

            if self._state == "end":
                if line:
                    raise ConnectionError("missing CRLF after NTRIP chunk")
                self._state = "size"
            elif self._state == "trailers":
                self._trailers += len(line) + 2
                if self._trailers > _MAX_HEADER or (line and b":" not in line):
                    raise ConnectionError("invalid NTRIP trailer section")
                self.done = not line
            else:
                size = line.partition(b";")[0].rstrip(b" \t")
                if not 0 < len(size) <= 16 or size.strip(b"0123456789abcdefABCDEF"):
                    raise ConnectionError("invalid NTRIP chunk size")
                self._left = int(size, 16)
                self._state = "data" if self._left else "trailers"
        return bytes(result)
