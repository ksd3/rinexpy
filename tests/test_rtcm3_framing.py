"""Incremental RTCM3 decoding in the presence of fragmentation and noise."""

import io
import random

import pytest

from rinexpy import RTCM3Decoder
from rinexpy.rtcm3 import crc24q, iter_messages


def _frame(n: int, data=b""):
    body = (n << 4).to_bytes(2, "big") + data
    message = b"\xd3" + len(body).to_bytes(2, "big") + body
    return message + crc24q(message).to_bytes(3, "big")


def _ids(stream):
    return [m["msg_id"] for m in iter_messages(stream, check_crc=True)]


def test_frames_split_at_every_byte_boundary():
    a, b = _frame(3020), _frame(3050, b"\x00\xd3\x10\x02\r\n")
    wire = b"noise" + a + b"more" + b
    for i in range(len(wire) + 1):
        pieces = [wire[:i], b"", memoryview(wire)[i:]]
        assert _ids(pieces) == [3020, 3050]
        decoder = RTCM3Decoder()
        output = [msg for part in pieces for msg in decoder.feed(part)]
        assert [m["msg_id"] for m in output] == [3020, 3050]
        assert decoder.finish() == []
    assert _ids(wire) == [3020, 3050]
    assert _ids(bytearray(wire)) == [3020, 3050]
    assert _ids(io.BytesIO(wire)) == [3020, 3050]
    assert _ids(bytes([v]) for v in wire) == [3020, 3050]


def test_short_reads_from_a_binary_socket_adapter():
    class Socket:
        def __init__(self, wire):
            self.source = io.BytesIO(wire)

        def read(self, n):
            assert n > 0
            return self.source.read(min(2, n))

    assert _ids(Socket(_frame(3001, b"x" * 1021) + _frame(3002))) == [3001, 3002]


def test_bad_length_or_crc_cannot_swallow_next_frame():
    good = _frame(3000, b"x")
    wrong = bytearray(_frame(3001, b"bad"))
    wrong[-1] ^= 255
    for prefix in [wrong, b"\xd3\x00\x0cabc", b"\xd3\x03\xff", b"\xd3\xfa\x22"]:
        assert _ids([prefix, good, _frame(3002)]) == [3000, 3002]
    # At end-of-stream the oversized prefix is known to be truncated.
    decoder = RTCM3Decoder()
    assert decoder.feed(b"\xd3\x03\xff" + good) == []
    assert decoder.finish()[0]["msg_id"] == 3000
    assert decoder.finish() == []
    assert decoder.feed(good)[0]["msg_id"] == 3000


def test_crc_valid_payload_can_itself_contain_a_valid_frame():
    wire = _frame(3055, _frame(3030, b"inside") + b"outer")
    assert _ids([wire[:-4], wire[-4:]]) == [3055]
    assert _ids(_frame(3055) + wire[:5]) == [3055]
    assert _ids(b"\xd3\x00") == []


def test_only_unfinished_tail_retained_on_noisy_input():
    rng = random.Random(991)
    decoder = RTCM3Decoder()
    for _ in range(40):
        decoder.feed(rng.randbytes(16384))
        assert len(decoder._pending) <= 1028
    with pytest.raises(TypeError, match="bytes"):
        decoder.feed(1000)


def test_message_selection_checks_crc_before_skipping_unrelated_payloads():
    corrupt = bytearray(_frame(3020))
    corrupt[-1] ^= 0xFF
    # A two-byte 1005 would be marked as a truncated station record.
    # The CRC is valid, so the whole frame should be skipped without dispatch.
    data = _frame(1005) + _frame(3050, _frame(3000)) + corrupt + _frame(3000) + b"\xd3"
    decoder = RTCM3Decoder(message_types=(i for i in [3000]))
    assert decoder.feed(data) == [{"msg_id": 3000, "payload_bytes": (3000 << 4).to_bytes(2, "big")}]
    assert decoder.checksum_errors == 1 and decoder.truncated_frames == 0
    assert decoder.finish() == []
    assert decoder.checksum_errors == decoder.truncated_frames == 1
    assert not decoder.finish() and decoder.truncated_frames == 1
    assert len(list(iter_messages(data, message_types={3000}, check_crc=True))) == 1
    assert list(iter_messages([data], message_types=())) == []


@pytest.mark.parametrize(
    "msg_id",
    [1004, 1005, 1006, 1019, 1020, 1029, 1033, 1042, 1045, 1046, 1057, 1068, 1230, 1242, 4076],
)
def test_short_but_crc_valid_payload_does_not_discard_following_frames(msg_id):
    data = _frame(msg_id) + _frame(3000, b"complete")
    first, second = iter_messages(data)
    assert first["msg_id"] == msg_id and first["payload_truncated"]
    assert second["msg_id"] == 3000
