"""Cross-byte and malformed fields in binary navigation products."""

import pytest

from rinexpy import _native
from rinexpy._bits import TruncatedField, read_bits
from rinexpy.gps_cnav import decode_cnav_mt10
from rinexpy.sbas import decode_sbas_mt25


@pytest.mark.parametrize("portable", [False, True])
def test_shared_bit_reader_matches_full_binary_string(portable, monkeypatch):
    if portable:
        monkeypatch.setattr(_native, "have_read_bits", lambda: False)
    payload = bytes.fromhex("b901a337ff0382017e3f6617df2b4b8ee11c8afc2eef663bc340fe3323")
    text = "".join(f"{b:08b}" for b in payload)
    for start in range(16):
        for width in (1, 3, 8, 9, 33, 63, 64, 65, 106, 201, 210):
            pattern = text[start : start + width]
            unsigned = int(pattern, 2)
            signed = unsigned - (int(pattern[0]) << width)
            assert read_bits(payload, start, width) == unsigned
            assert read_bits(payload, start, width, signed=True) == signed


@pytest.mark.parametrize("portable", [False, True])
def test_decoder_never_zero_pads_a_short_message(portable, monkeypatch):
    if portable:
        monkeypatch.setattr(_native, "have_read_bits", lambda: False)
    for start, width in [(0, 9), (5, 8), (8, 1), (0, 0), (-1, 1), (7, 106)]:
        with pytest.raises(TruncatedField):
            read_bits(b"\xff", start, width)
    with pytest.raises(TruncatedField):
        decode_cnav_mt10(b"\x8b" + bytes(12))
    with pytest.raises(TruncatedField):
        decode_sbas_mt25(bytes(28))
