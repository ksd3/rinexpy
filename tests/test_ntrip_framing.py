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
        n = min(3, size)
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
    def send(response, *, stream=False, **kwargs):
        sock = _AsyncSocket(response)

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
