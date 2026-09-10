"""Replay fragmented NTRIP responses over local in-memory sockets."""

from __future__ import annotations

import asyncio

import pytest

from rinexpy import ntrip


class _Socket:
    def __init__(self, response):
        self.response = response
        self.closed = False

    def sendall(self, request):
        self.request = request

    def recv(self, size):
        n = min(self.fragment, size)
        fragment, self.response = self.response[:n], self.response[n:]
        return fragment

    def close(self):
        self.closed = True


class _AsyncSocket(_Socket):
    def write(self, request):
        self.sendall(request)

    async def drain(self):
        pass

    async def read(self, size=-1):
        return self.recv(size) if size > 0 else self.response

    async def wait_closed(self):
        pass


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def caster(monkeypatch, request):
    def send(response, *, stream=False, fragment=3, **kwargs):
        sock = _AsyncSocket(response)
        sock.fragment = fragment

        async def connect(*args, **opts):
            return sock, sock

        monkeypatch.setattr(ntrip, "_open_connection", lambda *args, **opts: sock)
        monkeypatch.setattr(ntrip, "_aopen_connection", connect)

        async def collect():
            return b"".join([part async for part in ntrip.astream("example.org", "G", **kwargs)])

        try:
            if stream:
                if request.param:
                    return asyncio.run(collect())
                return b"".join(ntrip.stream("example.org", "G", **kwargs))
            if request.param:
                return asyncio.run(ntrip.afetch_sourcetable("example.org", **kwargs))
            return ntrip.fetch_sourcetable("example.org", **kwargs)
        finally:
            assert sock.closed

    return send


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"HTTP/1.1 503 Service Unavailable\r\n\r\nENDSOURCETABLE\r\n",
        b"SOURCETABLE 200 OK\r\n\r\nSTR;G;One station;RTCM 3.3\r\n",
        b"SOURCETABLE 200 OK\r\n\r\nNET;XY;ENDSOURCETABLE\r\n",
        b"HTTP/1.1 200 OK\r\n\r\n<html>temporarily unavailable</html>",
    ],
)
def test_dropped_or_rejected_catalogue(caster, bad):
    with pytest.raises(ConnectionError):
        caster(bad)


@pytest.mark.parametrize("protocol", [b"SOURCETABLE", b"HTTP/1.0", b"HTTP/1.1"])
def test_empty_catalogue_can_be_complete(caster, protocol):
    assert caster(protocol + b" 200 OK\r\n\r\nENDSOURCETABLE\r\n") == []


def test_complete_utf8_catalogue(caster):
    result = caster("SOURCETABLE 200 OK\r\n\r\nSTR;A;Zürich\r\nENDSOURCETABLE\r\n".encode())
    assert result[0]["identifier"] == "Zürich"


@pytest.mark.parametrize("fragment", [1, 3, 14, 4096])
@pytest.mark.parametrize(
    "head", [b"ICY 200 OK\r\n", b"HTTP/1.1 200 OK\r\nContent-Type: gnss/data\r\n\r\n"]
)
def test_binary_payload_is_preserved_after_status(caster, fragment, head):
    binary = b"\xd3\x00\x04\r\n\r\n\x89\x01\x00\nHTTP/1.1 401\n"
    assert caster(head + binary, stream=True, fragment=fragment) == binary


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"HTTP/1.1 200 OK\r\n",
        b"HTTP/1.1 403 Forbidden\r\n\r\n200 OK",
        b"ICY 2000 OK\r\n",
        b"SOURCETABLE 200 OK\r\n\r\nENDSOURCETABLE\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Type: gnss/sourcetable\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n\r\n",
        b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\na",
        b"HTTP/1.0 200 OK\r\nContent-Length: -1\r\n\r\na",
        b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 0\r\n\r\na",
        b"HTTP/1.0 200 OK\r\nHeader: " + b"x" * 65536 + b"\r\n\r\n",
    ],
)
def test_reject_malformed_or_non_data_responses(caster, bad):
    with pytest.raises(ConnectionError):
        caster(bad, stream=True, fragment=4096)


def test_stream_stops_after_explicit_response_length(caster):
    head = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n"
    assert caster(head + b"abmore", stream=True, fragment=100) == b"ab"


_CHUNKED = b"HTTP/1.1 200 OK\r\ntRaNsFeR-EnCoDiNg: Chunked\r\n\r\n"


@pytest.mark.parametrize("fragment", [1, 4, 17, 8192])
def test_chunked_stream_with_embedded_delimiters_and_trailers(caster, fragment):
    binary = b"\xd3a\r\n\r\nb\r\n0\r\n"
    chunks = b"2;note=one\r\n" + binary[:2] + b"\r\nA\r\n" + binary[2:]
    chunks += b"\r\n0\r\nX-Count: two\r\n\r\n"
    assert caster(_CHUNKED + chunks, stream=True, fragment=fragment) == binary


def test_chunked_table_and_unframed_legacy_table(caster):
    row = b"STR;A;Zurich\r\nENDSOURCETABLE\r\n"
    body = b"".join(b"1\r\n" + bytes([c]) + b"\r\n" for c in row)
    expected = caster(b"SOURCETABLE 200 OK\r\n" + row)
    assert expected[0]["identifier"] == "Zurich"
    assert caster(_CHUNKED + body + b"0\r\n\r\n") == expected
    with pytest.raises(ConnectionError):
        caster(_CHUNKED + body)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"0\r\n",
        b"-1\r\n",
        b"1_1\r\n",
        b"3\r\na",
        b"1\r\nab\r\n",
        b"1\nX\r\n0\r\n\r\n",
        b"0\r\nInvalid\r\n\r\n",
        b"FFFFFFFFFFFFFFFFF\r\n",
        b"1;" + b"x" * 8300,
    ],
)
def test_chunked_eof_and_malformed_framing(caster, body):
    with pytest.raises(ConnectionError):
        caster(_CHUNKED + body, stream=True, fragment=4096)


@pytest.mark.parametrize(
    "headers",
    [
        b"Content-Length: 0\r\nTransfer-Encoding: chunked",
        b"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked",
        b"Transfer-Encoding: gzip, chunked",
        b"Content-Encoding: deflate",
    ],
)
def test_ambiguous_or_unsupported_coding(caster, headers):
    with pytest.raises(ConnectionError):
        caster(b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n\r\n", stream=True)


def test_huge_chunk_does_not_delay_or_preallocate_payload():
    from rinexpy._ntrip_response import CasterResponse

    wire = CasterResponse()
    assert wire.feed(_CHUNKED + b"FFFFFFFFFF\r\n\xd3") == b"\xd3"
    assert wire.feed(b"\x00\x01") == b"\x00\x01"
    assert not wire.done


@pytest.mark.parametrize("chunked", [False, True])
def test_live_message_loop_decodes_once_and_checks_crc(monkeypatch, chunked):
    from rinexpy.realtime import ntrip_message_loop

    from .test_rtcm3 import _build_frame

    station = _build_frame(1005, [(45, 12), (0, 128)])
    damaged = bytearray(station)
    damaged[-1] ^= 1
    payload = bytes(damaged) + station + _build_frame(3017, [(0xD3, 8)])
    if chunked:
        body = b"".join(b"1\r\n" + bytes([c]) + b"\r\n" for c in payload)
        wire = _CHUNKED + body + b"0\r\n\r\n"
    else:
        wire = b"ICY 200 OK\r\n" + payload

    sock = _Socket(wire)
    sock.fragment = 5

    def connect(host, port, timeout):
        assert (host, port, timeout) == ("example.org", 443, 12)
        return sock

    monkeypatch.setattr(ntrip, "_open_connection", connect)
    messages = ntrip_message_loop("example.org", 443, "G", timeout=12)
    assert next(messages) == {"msg_id": 1005, "station_id": 45, "position": (0, 0, 0)}
    unknown = next(messages)
    assert unknown["msg_id"] == 3017 and unknown["payload_bytes"] == payload[-6:-3]
    assert not sock.closed
    messages.close()
    assert sock.closed
