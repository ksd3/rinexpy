"""Invalid QC inputs must not broadcast, truncate, or create false events."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy import qc


@pytest.mark.parametrize(
    "call",
    [
        qc.detect_slips_geometry_free,
        lambda a, b: qc.detect_slips_mw(a, a, b, a),
        qc.hatch_filter,
        lambda a, b: qc.repair_slips_dual(a, a, a, b, np.zeros(len(a))),
    ],
)
def test_series_must_share_epoch_axis(call):
    series = np.ones(5)
    with pytest.raises(ValueError, match="match shape"):
        call(series, np.ones(1))
    with pytest.raises(ValueError, match="one-dimensional"):
        call(series, np.ones((5, 1)))


@pytest.mark.parametrize(
    "mask", [np.zeros(0), np.zeros(2), np.zeros((3, 1)), [0, 1, np.nan], [0, 1, 2], ["", "0", "1"]]
)
def test_reject_malformed_slip_masks(mask):
    series = np.arange(3.0)
    with pytest.raises(ValueError, match="slips"):
        qc.hatch_filter(series, series, slips=mask)
    with pytest.raises(ValueError, match="slips"):
        qc.repair_slips(series, mask)
    with pytest.raises(ValueError, match="slips"):
        qc.repair_slips_dual(series, series, series, series, mask)
    with pytest.raises(ValueError, match="slips"):
        qc.multipath_rms(series, mask)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, np.nan, np.inf])
def test_smoothing_and_fit_windows_are_positive_integers(value):
    series = np.arange(4.0)
    with pytest.raises(ValueError, match="window"):
        qc.hatch_filter(series, series, window=value)
    with pytest.raises(ValueError, match="fit_window"):
        qc.repair_slips(series, np.zeros(4), fit_window=value)


@pytest.mark.parametrize("value", [0, -1, True, np.nan, np.inf])
def test_finite_positive_carriers(value):
    series = np.arange(4.0)
    with pytest.raises(ValueError, match="frequencies"):
        qc.detect_slips_mw(series, series, series, series, f2=value)
    with pytest.raises(ValueError, match="wavelengths"):
        qc.detect_slips_geometry_free(series, series, lambda1=value)


def test_repair_requires_distinct_frequencies():
    series = np.arange(4.0)
    with pytest.raises(ValueError, match="distinct"):
        qc.repair_slips_dual(series, series, series, series, np.zeros(4), f1=1e9, f2=1e9)


@pytest.mark.parametrize("threshold", [-1, np.nan, np.inf, True])
def test_invalid_threshold_does_not_mark_every_epoch_or_hide_all_slips(threshold):
    series = np.arange(8.0)
    with pytest.raises(ValueError, match="threshold"):
        qc.detect_slips_phase_only(series, threshold_cycles=threshold)
    with pytest.raises(ValueError, match="threshold"):
        qc.detect_slips_geometry_free(series, series, threshold_m=threshold)
    with pytest.raises(ValueError, match="threshold"):
        qc.detect_slips_mw(series, series, series, series, threshold_cycles=threshold)


@pytest.mark.parametrize("native", [True, False])
def test_hatch_filter_accepts_strided_input_and_binary_numeric_mask(monkeypatch, native):
    if native and not qc._native.have_hatch_filter():
        pytest.skip("native extension unavailable")
    monkeypatch.setattr(qc._native, "have_hatch_filter", lambda: native)
    code = np.array([10, 20, 12, 21, 16, 22, 16, 23])[::2]
    phase = np.ones(8)[1::2]
    slip = np.array([0, 1, 0, 0])[::-1]
    actual = qc.hatch_filter(code, phase, window=2**50, slips=slip)
    np.testing.assert_equal(actual, [10, 11, 16, 16])
    with pytest.raises(ValueError, match="window"):
        qc.hatch_filter(code, phase, window=2.5)
    with pytest.raises(ValueError, match="slips"):
        qc.hatch_filter(code, phase, slips=[])
