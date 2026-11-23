"""Offline checks for the pyrtcm range and Doppler comparison."""

from types import SimpleNamespace

import pytest
from benchmarks.compare_msm import compare_message

from rinexpy.rtcm3 import iter_messages

from .test_rtcm_obs import _frame


def _reference():
    return SimpleNamespace(
        identity="1077",
        NSat=1,
        NSig=1,
        NCell=1,
        DF003=22,
        PRN_01="001",
        CELLPRN_01="001",
        CELLSIG_01="1C",
        DF397_01=70,
        DF398_01=0.5,
        DF399_01=-218,
        DF405_01=0,
        DF406_01=0,
        DF404_01=-0.2097,
        DF407_01=64,
        DF420_01=0,
        DF408_01=32.5,
    )


def test_compare_msm_detects_a_one_digit_or_signal_error():
    message = next(iter_messages(_frame(1077, 1000)))
    expected = _reference()
    assert compare_message(message, expected) == {"msm": 1, "cells": 1, "signal_ids": 1}
    expected.DF404_01 += 0.0001
    with pytest.raises(AssertionError, match="range rate"):
        compare_message(message, expected)
    expected = _reference()
    expected.CELLSIG_01 = "1X"
    with pytest.raises(AssertionError):
        compare_message(message, expected)


def test_compare_msm_checks_reserved_values_and_unknown_labels():
    message = next(iter_messages(_frame(1077, 1000, signal=1)))
    expected = _reference()
    expected.CELLSIG_01 = "/"
    expected.DF404_01 = -1.6384
    with pytest.raises(AssertionError, match="range rate"):
        compare_message(message, expected)
    message["observations"][0]["phase_range_rate_mps"] = float("nan")
    totals = compare_message(message, expected)
    assert totals["invalid_rate"] == 1 and totals["unknown_signal"] == 1


def test_comparison_enforces_crc_during_parity_and_timing(monkeypatch):
    from benchmarks import compare_msm

    wire = _frame(1077, 1000)
    broken = wire[:-1] + bytes([wire[-1] ^ 1])
    msg = _reference()
    msg.ismsm = True
    # The reference reader drops the bad frame. Every timed run must
    # use the same policy or the total frame counts diverge.
    monkeypatch.setattr(compare_msm, "_reader", lambda data: [(wire, msg)])
    assert compare_msm.compare(broken + wire, 1)["frames"] == 1
