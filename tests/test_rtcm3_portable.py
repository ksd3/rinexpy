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


def test_unaligned_fields_and_sign_extension(monkeypatch):
    import pytest

    data = bytes.fromhex("d352f1730103d8125f")
    bitstring = "".join(f"{byte:08b}" for byte in data)
    for native in [True, False]:
        if not native:
            monkeypatch.setattr(_native, "have_read_bits", lambda: False)
        for offset in range(8):
            for width in range(1, 66):
                raw = int(bitstring[offset : offset + width], 2)
                assert rtcm3._bits(data, offset, width) == raw
                sign = int(bitstring[offset])
                assert rtcm3._bits(data, offset, width, signed=True) == raw - (sign << width)
        for bad in ((-1, 1), (0, 0), (0, 73), (71, 2), (72, 1)):
            with pytest.raises(IndexError, match="outside payload"):
                rtcm3._bits(data, *bad)
