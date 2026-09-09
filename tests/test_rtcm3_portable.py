"""Portable RTCM decoding against short independent oracles."""

import random

from rinexpy import _native, rtcm3


def _reference_crc(data):
    crc = 0
    for octet in data:
        for shift in range(7, -1, -1):
            bit = ((octet >> shift) ^ (crc >> 23)) & 1
            crc = (crc << 1) & 0xFFFFFF
            if bit:
                crc ^= 0x864CFB
    return crc


def test_portable_crc_all_leading_octets_and_partial_frames(monkeypatch):
    monkeypatch.setattr(_native, "have_crc24q", lambda: False)
    rng = random.Random(466)
    for byte in range(256):
        data = bytes([byte]) + rng.randbytes(byte)
        assert rtcm3.crc24q(data) == _reference_crc(data)
        encoded = data + rtcm3.crc24q(data).to_bytes(3, "big")
        assert rtcm3.crc24q(encoded) == 0
    assert rtcm3.crc24q(b"") == 0
    assert rtcm3.crc24q(b"123456789") == 0xCDE703
