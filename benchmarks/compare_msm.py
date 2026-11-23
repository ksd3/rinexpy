"""Check RTCM observation cells against pyrtcm and time the complete recordings.

    uv run --extra native --with pyrtcm==1.2.4 python benchmarks/compare_msm.py *.rtcm3

Use the GMSD7, F9P and three pyrtcm files listed in IMPROVEMENTS.md.
Checks on MSM frames precede timing. The benchmark reads bytes from RAM
with CRC checking enabled for both libraries. Results include the cost
of decoding all message types, including those outside the parity checks.
pyrtcm produces message objects with scaled fields. rinexpy returns dicts
with combined ranges in metres. The scope of non-MSM decoders differs.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from rinexpy import _native, rtcm3
from rinexpy.rtcm_obs import _MSM_SIGNALS


def _equal(value: float, reference: float, field: str) -> None:
    if math.isnan(value) and math.isnan(reference):
        return
    if not math.isclose(value, reference, abs_tol=1e-9, rel_tol=0.0):
        raise AssertionError(f"{field} differs, got {value!r}, expected {reference!r}")


def compare_message(actual: dict, expected: Any) -> Counter[str]:
    """Reconstruct physical observables from pyrtcm's individual RTCM fields."""
    message = int(expected.identity)
    kind = message % 10
    high = kind >= 6
    assert actual["msg_id"] == message and not actual.get("payload_truncated")
    assert (actual["n_sv"], actual["n_sig"]) == (expected.NSat, expected.NSig)
    assert len(actual["observations"]) == expected.NCell
    assert actual["station_id"] == expected.DF003
    counts = Counter(msm=1, cells=expected.NCell)
    ranges = {}
    for i, satellite in enumerate(actual["satellites"], 1):
        prn = getattr(expected, f"PRN_{i:02d}")
        sv = satellite["sv"]
        shift = {"J": 192, "S": 119}.get(sv[0], 0)
        assert int(prn) == int(sv[1:]) + shift, (prn, sv)
        coarse = getattr(expected, f"DF397_{i:02d}", 0)
        coarse += getattr(expected, f"DF398_{i:02d}")
        rate = getattr(expected, f"DF399_{i:02d}", 0)
        ranges[prn] = sv, coarse, rate
        _equal(satellite["rough_range_ms"], coarse, "DF397+398")
        _equal(satellite["rough_doppler_mps"], rate, "DF399")
    for i, cell in enumerate(actual["observations"], 1):
        sv, coarse, rate = ranges[getattr(expected, f"CELLPRN_{i:02d}")]
        assert cell["sv"] == sv
        signal = _MSM_SIGNALS[sv[0]].get(cell["signal_index"] + 1)
        if signal:
            reference = getattr(expected, f"CELLSIG_{i:02d}")
            assert signal == reference, (sv, signal, reference)
            counts["signal_ids"] += 1
        else:
            assert getattr(expected, f"CELLSIG_{i:02d}") == "/", "recognized by pyrtcm only"
            counts["unknown_signal"] += 1
        fine = getattr(expected, f"DF{405 if high else 400}_{i:02d}", math.nan)
        phase = getattr(expected, f"DF{406 if high else 401}_{i:02d}", math.nan)
        doppler = getattr(expected, f"DF404_{i:02d}", math.nan)
        lock = getattr(expected, f"DF{407 if high else 402}_{i:02d}", 0)
        half = getattr(expected, f"DF420_{i:02d}", 0)
        cnr = getattr(expected, f"DF{408 if high else 403}_{i:02d}", math.nan)
        # pyrtcm exposes the scaled reserved bit patterns as numbers.
        if fine == -(2**-10) or coarse >= 255:
            fine = math.nan
            counts["invalid_code"] += 1
        if phase == -(2**-8) or coarse >= 255:
            phase = math.nan
            counts["invalid_phase"] += 1
        if doppler == -1.6384 or rate == -8192:
            doppler = math.nan
            counts["invalid_rate"] += 1
        _equal(cell["pseudorange_m"], (coarse + fine) * 299792.458, "code")
        _equal(cell["phase_m"], (coarse + phase) * 299792.458, "phase")
        _equal(cell["phase_range_rate_mps"], rate + doppler, "range rate")
        _equal(cell["cnr_dbhz"], cnr, "signal strength")
        _equal(cell["lock_time"], lock, "lock")
        _equal(cell["half_cycle_ambiguity"], half, "half cycle")
    return counts


def _reader(raw: bytes) -> Any:
    from pyrtcm import RTCMReader

    return RTCMReader(BytesIO(raw), quitonerror=0)


def compare(raw: bytes, repeats: int) -> Counter[str]:
    """Check all observations and report warmed alternating median decode times."""
    counts: Counter[str] = Counter()
    for frame, msg in _reader(raw):
        if msg is None:
            continue
        counts["frames"] += 1
        if msg.ismsm:
            actual = rtcm3.decode_message(int(msg.identity), frame[3:-3])
            counts.update(compare_message(actual, msg))
    assert counts["msm"] > 0, "no MSM messages found"
    actual_counts = Counter(
        message["msg_id"] for message in rtcm3.iter_messages(raw, check_crc=True)
    )
    msm = sum(
        n for key, n in actual_counts.items() if 107 <= key // 10 <= 113 and 1 <= key % 10 <= 7
    )
    assert msm == counts["msm"], "different number of MSM frames"
    assert sum(actual_counts.values()) == counts["frames"], "different number of RTCM frames"
    times: tuple[list[float], list[float]] = ([], [])
    for i in range(repeats + 1):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            start = perf_counter()
            if j == 0:
                n = sum(1 for _ in rtcm3.iter_messages(raw, check_crc=True))
            else:
                n = sum(1 for _, msg in _reader(raw) if msg is not None)
            times[j].append(1000 * (perf_counter() - start))
            assert n == counts["frames"]
    left, right = (median(samples[1:]) for samples in times)
    print(
        f"rinexpy {left:.3f} ms, pyrtcm {right:.3f} ms, {right / left:.2f}x",
        dict(counts),
        flush=True,
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1:
        parser.error("enable Python assertions and use positive --repeat")
    print("Native MSM decoding", _native.have_decode_msm())
    totals: Counter[str] = Counter()
    for path in args.files:
        print(path.name, flush=True)
        totals.update(compare(path.read_bytes(), args.repeat))
    print("Total", dict(totals))


if __name__ == "__main__":
    main()
