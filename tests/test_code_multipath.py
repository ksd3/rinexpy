"""Station-level multipath residuals on individual tracking arcs."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import qc
from rinexpy._signals import select_signals

from .conftest import fixture

F1, F2 = 1575.42e6, 1227.60e6
L1, L2 = 299_792_458 / F1, 299_792_458 / F2


def _interrupted():
    t = np.arange(26)
    rho = 22e6 + 40 * t
    delay1 = 4 + 0.05 * t
    delay2 = delay1 * (F1 / F2) ** 2
    noise1, noise2 = np.sin(t), np.cos(0.25 * t)
    noise1[[2, 11, 14, 22, 25]] = np.nan
    noise2[[1, 6, 15, 16, 18]] = np.nan
    jumps = 100 * np.cumsum(np.isin(t, [5, 9, 10, 14, 18, 20, 24]))
    phase1 = (rho - delay1) / L1 + 250 + jumps
    phase2 = (rho - delay2) / L2 - 100 - jumps
    phase2[8] = np.nan
    obs = xr.Dataset(
        {
            "L1C": ("time", phase1),
            "L2W": ("time", phase2),
            "C1C": ("time", rho + delay1 + noise1),
            "C2W": ("time", rho + delay2 + noise2),
            "L1Clli": ("time", 2 * (t == 17) + (t == 24)),
            "L2Wlli": ("time", t == 5),
        },
        coords={
            "time": 30 * t + 120 * (t >= 20),
            "sv": "G08",
            "time_residual_ps": ("time", t),
            "receiver_clock_offset": ("time", t / 1000),
            "epoch_flag": ("time", t == 10),
        },
        attrs={"marker_name": "TEST"},
    )
    return obs, noise1, noise2


@pytest.mark.parametrize("minimum", [2, 3, 5])
def test_center_each_channel_with_independent_code_coverage(minimum):
    obs, noise1, noise2 = _interrupted()
    original = obs.copy(deep=True)
    # k=14 slips while C1 is absent. The phase arc still restarts there.
    extra = np.arange(26) == 14
    actual = qc.code_multipath(obs, slip_masks={"<single>": extra}, min_arc_samples=minimum)
    assert actual.sv.item() == "G08"
    assert actual.attrs["marker_name"] == "TEST"
    for coord in ("time_residual_ps", "epoch_flag", "receiver_clock_offset"):
        np.testing.assert_equal(actual[coord].values, obs[coord].values)
    # Known valid phase intervals after interruptions. Missing codes
    # inside an interval do not split it into two.
    intervals = [(0, 5), (5, 8), (9, 10), (10, 14), (14, 17), (18, 20), (20, 24), (24, 26)]
    np.testing.assert_equal(np.flatnonzero(actual.arc_start), [a for a, _ in intervals])
    for name, values in (("mp1", noise1), ("mp2", noise2)):
        residuals = np.full(len(values), np.nan)
        scatter = []
        for start, end in intervals:
            segment = values[start:end]
            if np.isfinite(segment).sum() >= minimum:
                residuals[start:end] = segment - np.nanmean(segment)
                scatter.append(np.nanstd(segment))
        assert actual[name].attrs["units"] == "m"
        np.testing.assert_allclose(actual[name].values[:, 0], residuals, atol=6e-8, rtol=0)
        expected = np.mean(scatter) if scatter else np.nan
        np.testing.assert_allclose(actual[name + "_rms"].item(), expected, atol=6e-8, rtol=0)
        assert actual[name + "_samples"].item() == np.isfinite(residuals).sum()
        assert actual[name + "_arcs"].item() == len(scatter)
    xr.testing.assert_identical(obs, original)
    np.testing.assert_equal(np.flatnonzero(extra), [14])


def test_use_one_available_code_or_two_nonoverlapping_codes_and_reverse_band_order():
    t = np.arange(12)
    rho = 21e6 + 25 * t
    obs = xr.Dataset(
        {
            "L1": ("time", rho / L1),
            "L2": ("time", rho / L2),
            "P1": ("time", np.where(t % 2 == 0, rho + t, np.nan)),
            "P2": ("time", np.where(t % 2 == 1, rho - t, np.nan)),
        },
        coords={"time": t, "sv": "G02"},
        attrs={"version": 2.11},
    )
    normal = qc.code_multipath(obs)
    reverse = qc.code_multipath(obs, bands=(2, 1))
    one = qc.code_multipath(obs.drop_vars("P2"))
    assert normal.mp1_samples.item() == normal.mp2_samples.item() == 6
    assert reverse.p1.item() == "P2" and reverse.p2.item() == "P1"
    np.testing.assert_allclose(normal.mp1.values, reverse.mp2.values)
    np.testing.assert_allclose(normal.mp2.values, reverse.mp1.values)
    np.testing.assert_allclose(one.mp1.values, normal.mp1.values)
    assert one.p2.item() == ""
    assert one.mp2_samples.item() == 0 and np.isnan(one.mp2_rms.item())


def test_prefer_frequency_pair_and_tracking_codes_with_more_usable_code_samples():
    t = np.arange(12)
    obs = xr.Dataset(
        {
            "L1C": ("time", t + 200),
            "L2W": ("time", t + 320),
            "L5Q": ("time", np.where(t < 10, t + 240, np.nan)),
            "C1C": ("time", np.where(t < 3, t + 300, np.nan)),
            "C1W": ("time", t + 400),
            "C5Q": ("time", t + 500),
        },
        coords={"time": t, "sv": "G01"},
    )
    assert select_signals(obs)[0].l2 == "L2W"
    result = qc.code_multipath(obs)
    assert result.l2.item() == "L5Q"
    assert result.p1.item() == "C1W"
    assert result.mp1_samples.item() == result.mp2_samples.item() == 10
    fixed = qc.code_multipath(obs, bands=(1, 2))
    assert fixed.p1.item() == "C1W" and fixed.mp1_samples.item() == 12
    with pytest.raises(ValueError, match="prefer_multipath"):
        select_signals(obs, prefer_multipath=True, prefer_tec=True)


def test_mixed_satellites_transposed_and_unknown_glonass_channel():
    t = np.arange(8)
    sv = ["R08", "G22", "S20"]
    rho = 23e6 + 100 * t
    f1 = np.array([1605.375e6, F1, F1])
    f2 = np.array([1248.625e6, F2, np.nan])
    obs = xr.Dataset(
        {
            "L1C": (("sv", "time"), f1[:, None] * rho / 299_792_458),
            "L2P": (("sv", "time"), f2[:, None] * rho / 299_792_458),
            "C1C": (("sv", "time"), np.tile(rho + t, (3, 1))),
        },
        coords={"time": t, "sv": sv},
    )
    unknown = qc.code_multipath(obs)
    assert unknown.mp1_samples.values.tolist() == [0, 8, 0]
    nav = xr.Dataset(
        {"FreqNum": (("time", "sv"), np.full((2, 1), 6))},
        coords={"time": [0, 60], "sv": ["R08"]},
    )
    actual = qc.code_multipath(obs, nav=nav)
    assert actual.sv.values.tolist() == sv
    assert actual.mp1_samples.values.tolist() == [8, 8, 0]
    np.testing.assert_equal(actual.f1_hz.values[:2], f1[:2])
    np.testing.assert_equal(actual.f2_hz.values, f2)
    for label in ["R08", "G22"]:
        np.testing.assert_allclose(actual.mp1.sel(sv=label), t - t.mean(), atol=6e-8, rtol=0)
    assert np.isnan(actual.mp1.sel(sv="S20")).all()


def test_real_cebr_g04_literal_linear_combinations_and_receiver_boundaries():
    obs = rp.load(
        fixture("CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"),
        use="G",
        meas=["C1C", "C2W", "L1C", "L2W"],
        useindicators=True,
    ).sel(sv="G04")
    result = qc.code_multipath(obs)
    assert result.p1.item() == "C1C" and result.p2.item() == "C2W"
    assert result.mp1_samples.item() == 818
    assert result.mp1_arcs.item() == 3
    alpha = (F1 / F2) ** 2
    a, b = 2 / (alpha - 1), 2 * alpha / (alpha - 1)
    first, second = obs.L1C.values * L1, obs.L2W.values * L2
    raw1 = obs.C1C.values - (1 + a) * first + a * second
    raw2 = obs.C2W.values - b * first + (b - 1) * second
    for key, raw in [("mp1", raw1), ("mp2", raw2)]:
        expected = qc.multipath_rms(raw, slips=result.arc_start.values[:, 0])
        assert result[key + "_rms"].item() == pytest.approx(expected, rel=0, abs=5e-8)


def test_validate_arc_length_and_slip_masks():
    obs, _, _ = _interrupted()
    with pytest.raises(ValueError, match="min_arc_samples"):
        qc.code_multipath(obs, min_arc_samples=1)
    with pytest.raises(ValueError, match="slip_masks"):
        qc.code_multipath(obs, slip_masks={"G08": np.zeros(26)})
    with pytest.raises(ValueError, match="slip_masks"):
        qc.code_multipath(obs, slip_masks={"G08": (obs.L1C != 0)[::-1]})
