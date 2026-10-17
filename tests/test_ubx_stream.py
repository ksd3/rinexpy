"""Framing on incomplete serial reads, mixed protocols and damaged headers."""

from __future__ import annotations

import io

import pytest

from rinexpy import UBXDecoder
from rinexpy.ubx import iter_messages

from .test_ubx import _build_frame


class _Trickle:
    def __init__(self, data):
        self.stream = io.BytesIO(data)

    def read(self, count):
        assert count > 0
        return self.stream.read(min(count, 2))


def test_short_reads_and_every_split_including_overlap():
    a = _build_frame(10, 4, b"hello")
    b = _build_frame(11, 7, b"")
    log = b"$GPGGA,1,2,3*77\r\n\xb5" + a + b + b"\xb5"
    expected = list(iter_messages(io.BytesIO(a + b)))
    assert len(expected) == 2
    for split in range(len(log) + 1):
        chunks = [log[:split], b"", log[split:]]
        assert list(iter_messages(chunks)) == expected
        decoder = UBXDecoder()
        got = decoder.feed(bytearray(chunks[0])) + decoder.feed(memoryview(chunks[2]))
        assert got + decoder.finish() == expected
        assert decoder.finish() == []
    assert list(iter_messages(_Trickle(log))) == expected
    assert list(iter_messages(log)) == expected


def test_do_not_split_valid_payload_or_lose_frame_behind_invalid_length():
    inner = _build_frame(0x0A, 0x04, b"inner")
    outer = _build_frame(10, 7, b"prefix" + inner + b"tail")
    decoder = UBXDecoder()
    assert not decoder.feed(outer[:-3])
    assert decoder.feed(outer[-3:])[0]["msg_id"] == 7
    damaged = outer[:-1] + bytes([outer[-1] ^ 0x80])
    assert decoder.feed(damaged)[0]["msg_id"] == 4
    assert decoder.checksum_errors == 1
    assert not decoder.feed(b"\xb5\x62\x01\x02\xff\xff" + inner)
    assert decoder.finish()[0]["payload_bytes"] == b"inner"
    assert decoder.truncated_frames == 1
    assert next(iter_messages(damaged, check_crc=False))["msg_id"] == 7


def test_maximum_frame_and_noise_bound():
    decoder = UBXDecoder()
    frame = _build_frame(0xAA, 0xBB, b"\xb5" * 65535)
    assert not decoder.feed(b"x" * 400000 + frame[:-1])
    assert len(decoder._pending) == 65542
    assert decoder.feed(frame[-1:])[0]["length"] == 65535
    with pytest.raises(TypeError, match="bytes"):
        decoder.feed("not binary")


@pytest.mark.parametrize("size", [0, 1, 7, 63, 64, 128, 255, 256, 319, 320, 1352, 65539, 65540])
def test_fletcher_matches_modular_prefix_sum(size):
    import random

    from rinexpy.ubx import fletcher_checksum

    raw = random.Random(size).randbytes(size)
    a = b = 0
    for value in raw:
        a = (a + value) % 256
        b = (a + b) % 256
    assert fletcher_checksum(raw) == (a, b)


def test_optional_ubx_checksum_matches_portable_at_rollover(monkeypatch):
    import random

    from rinexpy import _native
    from rinexpy.ubx import fletcher_checksum

    kernel = _native.ubx_checksum
    if kernel is None:
        pytest.skip("requires updated native wheel")
    rng = random.Random(1137)
    for n in [0, 2, 64, 65535, 65539, *[rng.randint(1, 4096) for _ in range(300)]]:
        data = rng.randbytes(n)
        assert kernel(data) == fletcher_checksum(data)
    assert kernel(b"\xff" * 65539) == fletcher_checksum(b"\xff" * 65539)
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "1")
    assert UBXDecoder()._checksum is kernel
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "0")
    assert UBXDecoder()._checksum is fletcher_checksum
