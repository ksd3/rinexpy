"""MSM 1 / 2 / 3 / 5 / 6 decoder tests.

The bundled RTKLIB capture exercises MSM7; tests here build small
synthetic single-SV / single-signal MSM bodies for each of the
remaining MSM kinds and check the layout / scale conventions.
"""

from __future__ import annotations

import pytest

from rinexpy.rtcm3 import decode_message


def pack_bits(*fields: tuple[int, int]) -> bytes:
    s = ""
    for v, n in fields:
        if v < 0:
            v = (1 << n) + v
        s += f"{v & ((1 << n) - 1):0{n}b}"
    if len(s) % 8:
        s += "0" * (8 - len(s) % 8)
    return bytes(int(s[i : i + 8], 2) for i in range(0, len(s), 8))


def _msm_header_fields(msg_id: int, sv_idx: int, sig_idx: int) -> list[tuple[int, int]]:
    """Return the (value, n_bits) tuples for the MSM header + masks
    with a single SV at slot `sv_idx` and a single signal at slot
    `sig_idx`, both relative to 0-based mask positions. Returns
    everything up to and including the cell-mask bit."""
    sv_mask = 1 << (63 - sv_idx)
    sig_mask = 1 << (31 - sig_idx)
    return [
        (msg_id, 12),  # MSG ID
        (1, 12),  # station_id
        (0, 30),  # tow_ms
        (0, 1),  # sync
        (0, 3),  # iod
        (0, 7),
        (0, 2),
        (0, 2),  # session/clock-steering/external clock
        (0, 1),
        (0, 3),  # smoothing indicator + interval
        (sv_mask >> 32, 32),  # sv_mask hi
        (sv_mask & 0xFFFFFFFF, 32),  # sv_mask lo
        (sig_mask, 32),  # sig_mask
        (1, 1),  # cell_mask: the only cell is present
    ]


def test_msm1_gps_code_only():
    """1071 (GPS MSM1): code pseudoranges, no phase / Doppler."""
    body = pack_bits(
        *_msm_header_fields(1071, sv_idx=0, sig_idx=0),
        (512, 10),  # DF398, half a millisecond
        (1000, 15),  # DF400
    )
    out = decode_message(1071, body)
    obs = out["observations"][0]
    assert out["range_modulo_ms"] == 1
    # Code present.
    assert obs["pseudorange_m"] == pytest.approx((512 / 1024.0 + 1000 * 2**-24) * 299_792.458)
    # Phase NaN (MSM1 doesn't transmit phase).
    import math

    assert math.isnan(obs["cnr_dbhz"])
    assert math.isnan(obs["phase_m"])
    assert math.isnan(obs["doppler_mps"])


def test_msm2_gps_phase_only():
    """1072 (GPS MSM2): phase only, no code."""
    body = pack_bits(
        *_msm_header_fields(1072, 0, 0),
        (512, 10),
        # Cell (27 bits): DF401, DF402, DF420
        (12345, 22),
        (3, 4),
        (1, 1),
    )
    out = decode_message(1072, body)
    obs = out["observations"][0]
    import math

    assert math.isnan(obs["pseudorange_m"])
    assert obs["phase_m"] == pytest.approx((512 / 1024.0 + 12345 * 2**-29) * 299_792.458)


def test_msm3_gps_code_phase_no_doppler():
    """1073 (GPS MSM3): code + phase, no Doppler."""
    body = pack_bits(
        *_msm_header_fields(1073, 0, 0),
        (512, 10),
        # Cell (42 bits): DF400, DF401, DF402, DF420
        (1000, 15),
        (12345, 22),
        (5, 4),
        (0, 1),
    )
    out = decode_message(1073, body)
    obs = out["observations"][0]
    import math

    assert out["range_modulo_ms"] == 1
    assert math.isnan(obs["cnr_dbhz"])
    assert obs["lock_time"] == 5
    assert obs["pseudorange_m"] == pytest.approx((0.5 + 1000 * 2**-24) * 299792.458)
    assert obs["phase_m"] == pytest.approx((0.5 + 12345 * 2**-29) * 299792.458)
    assert math.isnan(obs["doppler_mps"])


def test_msm5_galileo_with_doppler_low_precision():
    """1095 (Galileo MSM5): MSM3 plus fine Doppler."""
    body = pack_bits(
        *_msm_header_fields(1095, 0, 0),
        # Sat block (36 bits): includes ext_info(4) and rough_doppler(14s)
        (75, 8),
        (3, 4),
        (512, 10),
        (-100, 14),
        # Cell block (63 bits): 15+22+4+1+6+15
        (1000, 15),
        (12345, 22),
        (5, 4),
        (0, 1),
        (45, 6),
        (2000, 15),
    )
    out = decode_message(1095, body)
    sat = out["satellites"][0]
    obs = out["observations"][0]
    assert sat["sv"].startswith("E")
    assert sat["rough_doppler_mps"] == -100
    assert obs["doppler_mps"] == pytest.approx(2000 * 1e-4)


def test_msm6_qzss_high_precision_no_doppler():
    """1116 (QZSS MSM6): high precision (20+24 fine, 10+10 lock+cnr), no
    Doppler."""
    body = pack_bits(
        *_msm_header_fields(1116, 0, 0),
        # Sat block (18 bits): DF397, DF398
        (75, 8),
        (512, 10),
        # Cell block (65 bits): 20+24+10+1+10
        (5000, 20),
        (250000, 24),
        (123, 10),
        (1, 1),
        (320, 10),
    )
    out = decode_message(1116, body)
    obs = out["observations"][0]
    sat = out["satellites"][0]
    assert sat["sv"].startswith("J")
    # MSM6 uses the high-precision scale factors (2^-29, 2^-31).
    assert obs["pseudorange_m"] == pytest.approx((75 + 512 / 1024.0 + 5000 * 2**-29) * 299_792.458)
    # cnr is high-precision: cnr_raw / 16.
    assert obs["cnr_dbhz"] == pytest.approx(320 / 16.0)
    import math

    assert math.isnan(obs["doppler_mps"])


@pytest.mark.parametrize("kind", range(1, 8))
def test_sparse_two_satellite_two_signal_column_layouts(kind, monkeypatch):
    """Two satellites, one shared signal and a second signal on G01."""
    from rinexpy import _native

    msg = 1070 + kind
    fields = _msm_header_fields(msg, 0, 1)[:-4]
    fields.extend([(0b11 << 62, 64), ((1 << 30) | (1 << 16), 32), (0b1110, 4)])
    if kind >= 4:
        fields.extend([(70, 8), (81, 8)])
    if kind in (5, 7):
        fields.extend([(1, 4), (2, 4)])
    fields.extend([(512, 10), (128, 10)])
    if kind in (5, 7):
        fields.extend([(-40, 14), (30, 14)])
    if kind != 2:
        fields.extend((v, 20 if kind >= 6 else 15) for v in [5, 45, -23])
    if kind != 1:
        fields.extend((v, 24 if kind >= 6 else 22) for v in [-22, 57, 85])
        fields.extend((v, 10 if kind >= 6 else 4) for v in [1, 2, 7])
        fields.append((0b101, 3))
    if kind >= 4:
        fields.extend((v, 10 if kind >= 6 else 6) for v in [8, 35, 41])
    if kind in (5, 7):
        fields.extend((v, 15) for v in [-7700, 800, 351])
    wire = pack_bits(*fields)
    for portable in [False, True]:
        if portable:
            monkeypatch.setattr(_native, "have_decode_msm", lambda: False)
        decoded = decode_message(msg, wire)
        assert decoded["cell_mask"] == [1, 1, 1, 0]
        cells = decoded["observations"]
        assert [(x["sv"], x["signal_index"]) for x in cells] == [
            ("G01", 1),
            ("G01", 15),
            ("G02", 1),
        ]
        assert decoded["satellites"][1]["rough_range_ms"] == 0.125 + (81 if kind >= 4 else 0)
        if kind != 1:
            assert [x["half_cycle_ambiguity"] for x in cells] == [1, 0, 1]
            assert [x["lock_time"] for x in cells] == [1, 2, 7]
        if kind >= 4:
            assert cells[1]["cnr_dbhz"] == 35 / (16 if kind >= 6 else 1)
        assert decode_message(msg, wire[:-1])["payload_truncated"]
        assert decode_message(msg, wire[:15])["payload_truncated"]


@pytest.mark.parametrize("kind", [5, 7])
@pytest.mark.parametrize("invalid", ["rough", "code", "phase", "rough_rate", "fine_rate", None])
def test_reserved_values_and_complete_phase_rates(kind, invalid, monkeypatch):
    import math

    from rinexpy import _native

    code, phase, lock, cnr = (20, 24, 10, 10) if kind == 7 else (15, 22, 4, 6)
    wire = pack_bits(
        *_msm_header_fields(1070 + kind, 0, 1),
        (255 if invalid == "rough" else 76, 8),
        (2, 4),
        (60, 10),
        (-8192 if invalid == "rough_rate" else -218, 14),
        (-(1 << (code - 1)) if invalid == "code" else 9, code),
        (-(1 << (phase - 1)) if invalid == "phase" else 3, phase),
        (4, lock),
        (0, 1),
        (40, cnr),
        (-16384 if invalid == "fine_rate" else -2097, 15),
    )
    for portable in [False, True]:
        if portable:
            monkeypatch.setattr(_native, "have_decode_msm", lambda: False)
        decoded = decode_message(1070 + kind, wire)
        obs = decoded["observations"][0]
        assert math.isnan(decoded["satellites"][0]["rough_range_ms"]) == (invalid == "rough")
        assert math.isnan(obs["pseudorange_m"]) == (invalid in ("code", "rough"))
        assert math.isnan(obs["phase_m"]) == (invalid in ("phase", "rough"))
        assert math.isnan(obs["doppler_mps"]) == (invalid == "fine_rate")
        if invalid in ("rough_rate", "fine_rate"):
            assert math.isnan(obs["phase_range_rate_mps"])
        else:
            assert obs["phase_range_rate_mps"] == pytest.approx(-218.2097)
            assert obs["doppler_mps"] == pytest.approx(-0.2097)


def test_portable_header_bits_and_cached_mask_ownership(monkeypatch):
    from rinexpy import _native

    monkeypatch.setattr(_native, "have_decode_msm", lambda: False)
    wire = pack_bits(
        (1074, 12),
        (3972, 12),
        (567891234, 30),
        (1, 1),
        (5, 3),
        (102, 7),
        (2, 2),
        (1, 2),
        (1, 1),
        (3, 3),
        ((1 << 63) | (1 << 32) | 1, 64),
        (1, 32),
        (0, 3),
        (2, 8),
        (1, 8),
        (3, 8),
        (10, 10),
        (512, 10),
        (0, 10),
    )
    a = decode_message(1074, wire)
    assert (a["station_id"], a["tow_ms"], a["sync"], a["iod"]) == (3972, 567891234, 1, 5)
    assert (a["smoothing_indicator"], a["smoothing_interval"]) == (1, 3)
    assert a["sv_indices"] == [0, 31, 63]
    assert a["signal_indices"] == [31]
    assert a["observations"] == []
    a["sv_indices"].clear()
    a["signal_indices"].clear()
    b = decode_message(1074, wire)
    assert b["sv_indices"] == [0, 31, 63]
    assert b["signal_indices"] == [31]
