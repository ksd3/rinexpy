"""Per-satellite signal selection and alignment for QC and positioning."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy._signals import (
    SignalPair,
    epoch_steps,
    phase_arcs,
    select_signals,
    signal_values,
    validated_slip_masks,
)

from .conftest import fixture


def _single(sv="G01", *, version=3.05, **variables):
    return xr.Dataset(
        {k: (("time", "sv"), np.asarray(v, dtype=float)[:, None]) for k, v in variables.items()},
        coords={"sv": [sv]},
        attrs={"version": version},
    )


def test_slip_mask_selection_and_squeezed_satellite_labels():
    obs = xr.Dataset(coords={"sv": ["G01", "R08"], "time": np.arange(3)})
    mask = np.array([True, False, True])
    assert validated_slip_masks(obs, None) == {}
    selected = validated_slip_masks(obs, {"G01": mask, "R08": np.ones(2)}, satellites=["G01"])
    assert list(selected) == ["G01"]
    np.testing.assert_equal(selected["G01"], mask)
    single = obs.sel(sv="G01")
    checked = validated_slip_masks(single, {"<single>": mask})
    np.testing.assert_equal(checked["G01"], mask)
    with pytest.raises(ValueError, match="twice"):
        validated_slip_masks(single, {"<single>": mask, "G01": mask})
    with pytest.raises(ValueError, match="unknown"):
        validated_slip_masks(obs, {"E02": mask}, satellites=["G01"])
    with pytest.raises(ValueError, match="unique"):
        validated_slip_masks(obs.sel(sv=["G01", "G01"]), {"G01": mask})


def test_labelled_slip_masks_check_satellite_and_precise_epoch_identity():
    t = np.array(["2024-01-01"] * 3, dtype="datetime64[ns]")
    obs = _single(L1=[20, 21, 22]).assign_coords(time=t, time_residual_ps=("time", [51, 52, 53]))
    flagged = obs.sel(sv="G01").L1 == 22
    result = validated_slip_masks(obs, {"G01": flagged})
    np.testing.assert_equal(result["G01"], [False, False, True])
    for mask in (
        flagged[::-1],
        flagged.drop_vars("time_residual_ps"),
        flagged.assign_coords(time=t + np.timedelta64(1, "ns")),
        flagged.assign_coords(sv="G02"),
        flagged.rename(time="epoch"),
        flagged.astype(float),
        np.ones((3, 1), dtype=bool),
        np.array([0, 1]),
    ):
        with pytest.raises(ValueError, match="slip_masks"):
            validated_slip_masks(obs, {"G01": mask})


def test_each_satellite_uses_its_own_nonempty_signals():
    obs = rp.load(fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip"))
    pairs = select_signals(obs)
    assert [p.sv for p in pairs] == obs.sv.values.tolist()
    by_sv = {p.sv: p for p in pairs}
    assert by_sv["E04"] == SignalPair("E04", "L1C", "L5Q", "C1C", "C5Q", 1575.42e6, 1176.45e6)
    assert by_sv["R01"] == SignalPair("R01", "L1C", "L2P", "C1C", "C2P", 1602.5625e6, 1246.4375e6)
    assert by_sv["S20"].l1 == "L1C"
    assert by_sv["S20"].l2 is None
    assert sum(p.l2 == "L2W" for p in pairs) == 10
    assert sum(p.l2 is not None for p in pairs) == 20


def test_positioning_selects_joint_coverage_and_supports_tracking_code_fallback():
    obs = _single(
        L1C=[2, 3, 4, 5, 6, 7],
        L2W=[2, 3, 4, 5, 0, 0],
        L2L=[0, 0, 4, 5, 6, 7],
        L5Q=[2, 3, 4, 5, 6, 7],
        C1C=[0, 0, 0, 0, 0, 1],
        C1W=[0, 0, 4, 5, 6, 7],
        C2W=[0, 0, 4, 5, 6, 7],
        C2L=[2, 3, 4, 0, 0, 0],
    )
    assert select_signals(obs)[0].l2 == "L5Q"
    (pair,) = select_signals(obs, bands=(1, 2), require_code=True)
    assert pair == SignalPair("G01", "L1C", "L2L", "C1W", "C2W", 1575.42e6, 1227.60e6)
    missing = obs.drop_vars(["C1C", "C1W"])
    assert select_signals(missing, bands=(1, 2), require_code=True) == [SignalPair("G01")]


def test_positioning_keeps_code_only_and_phase_only_updates_per_satellite():
    obs = xr.Dataset(
        {
            "L1C": (("time", "sv"), np.ones((4, 5))),
            "C1C": (("time", "sv"), np.full((4, 5), 22e6)),
            "L2W": (("time", "sv"), [[1, 0, 0, 0, 0]] * 4),
            "C2W": (("time", "sv"), [[2, 0, 0, 0, 0]] * 4),
            "L2L": (("time", "sv"), [[0, 0, 3, 4, 0]] * 2 + [[0, 0, 3, 0, 0]] * 2),
            "C2L": (("time", "sv"), [[0, 5, 0, 0, 0]] * 2 + [[0, 5, 0, 6, 0]] * 2),
        },
        coords={"sv": ["G01", "G02", "G03", "G04", "G05"]},
    )
    strict = select_signals(obs, bands=(1, 2), require_code=True)
    assert [p.l2 for p in strict] == ["L2W", None, None, None, None]
    pairs = select_signals(obs, bands=(1, 2), require_code=True, allow_partial=True)
    assert [p.l2 for p in pairs] == ["L2W", "L2L", "L2L", "L2L", None]
    assert [p.p2 for p in pairs] == ["C2W", "C2L", "C2L", "C2L", None]
    second = signal_values(obs, pairs, "l2")
    code = signal_values(obs, pairs, "p2")
    assert np.isfinite(second).sum(axis=0).tolist() == [4, 0, 4, 2, 0]
    assert np.isfinite(code).sum(axis=0).tolist() == [4, 4, 0, 2, 0]


def test_partial_selection_keeps_complete_samples_first_and_respects_declarations():
    obs = _single(
        L1C=[1, 2, 3, 4],
        C1C=[1, 2, 3, 4],
        L2W=[2, 0, 0, 0],
        C2W=[3, 0, 0, 0],
        C2L=[0, 2, 3, 4],
        L2L=[0, 0, 0, 0],
        L2P=[0, 0, 0, 0],
        C2P=[0, 2, 3, 4],
    )
    obs["L2P"].attrs["systems"] = "R"
    obs["C2P"].attrs["systems"] = "R"
    assert select_signals(obs, allow_partial=True)[0].p2 == "C2W"
    obs["C2W"].values[:] = 0
    assert select_signals(obs, allow_partial=True)[0].p2 == "C2L"
    missing = obs.drop_vars(["C2W", "C2L"])
    assert select_signals(missing, allow_partial=True) == [SignalPair("G01")]


def test_negative_pseudoranges_are_missing_and_signed_phases_remain_valid():
    obs = _single(
        L1C=[-1, -2, -3],
        L2W=[-3, -4, -5],
        L2L=[-6, -7, -8],
        C1C=[22e6] * 3,
        C2W=[-1] * 3,
        C2L=[-2, 23e6, 24e6],
    )
    pairs = select_signals(obs, bands=(1, 2), require_code=True)
    assert (pairs[0].l2, pairs[0].p2) == ("L2L", "C2L")
    np.testing.assert_equal(signal_values(obs, pairs, "l2")[:, 0], [-6, -7, -8])
    np.testing.assert_equal(signal_values(obs, pairs, "p2")[:, 0], [np.nan, 23e6, 24e6])


@pytest.mark.parametrize("flag", [2, 3, 6, 7])
def test_select_clean_phase_in_preference_to_a_full_but_ambiguous_track(flag):
    obs = _single(
        L1C=[1, 2, 3, 4],
        L2W=[2, 3, 4, 5],
        L2Wlli=[flag] * 4,
        L2L=[0, 5, 6, 7],
        C1C=[22e6] * 4,
        C2W=[23e6] * 4,
        C2L=[24e6] * 4,
    )
    for require_code in (False, True):
        pairs = select_signals(obs, require_code=require_code)
        assert (pairs[0].l2, pairs[0].p2) == ("L2L", "C2L")
        assert (
            select_signals(obs, reject_half_cycle=False, require_code=require_code)[0].l2 == "L2W"
        )
    ambiguous = _single(L1C=[1, 2], L1Clli=[flag, flag])
    arcs = phase_arcs(ambiguous, select_signals(ambiguous))
    assert arcs.half_cycle.all()
    assert not arcs.valid.any()


def test_rinex2_opposite_wavelength_factor_does_not_disqualify_a_frequency():
    obs = _single(
        version=2.11,
        L1=[1, 2],
        L2=[2, 3],
        L2lli=[2, 2],
        C1=[22e6, 22e6],
        P2=[23e6, 23e6],
    )
    assert select_signals(obs, require_code=True)[0].l2 == "L2"


def test_signal_choice_stays_fixed_instead_of_switching_between_biases():
    obs = _single(
        L1C=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        L2W=[1, 0, 3, 0, 5, 0, 7, 0, 9, 0],
        L2L=[0, 0, 0, 0, 0, 0, 7, 8, 9, 10],
        C1C=np.ones(10),
        C2L=np.ones(10),
        C2W=np.ones(10),
    )
    # Consecutive phase transitions, including across a bit-packing byte.
    pairs = select_signals(obs)
    assert pairs[0].l2 == "L2L"
    assert pairs[0].p2 == "C2L"
    np.testing.assert_equal(signal_values(obs, pairs, "l2")[:, 0], [np.nan] * 6 + [7, 8, 9, 10])
    assert select_signals(obs, require_code=True)[0].l2 == "L2W"


def test_signal_values_align_transposed_observations_and_reject_stale_order():
    obs = xr.Dataset(
        {
            "L1C": (("time", "sv"), [[0, 3], [np.inf, 7]]),
            "L1Clli": (("time", "sv"), [[1, 0], [0, 3]]),
            "L1W": (("sv", "time"), [[2, 4], [np.nan, np.nan]]),
            "L2W": (("time", "sv"), [[0, 0], [0, 0]]),
        },
        coords={"sv": ["G02", "G01"]},
    )
    pairs = select_signals(obs)
    assert [p.l1 for p in pairs] == ["L1W", "L1C"]
    np.testing.assert_equal(signal_values(obs, pairs, "l1"), [[2, 3], [4, 7]])
    np.testing.assert_equal(signal_values(obs, pairs, "l1lli"), [[np.nan, 0], [np.nan, 3]])
    assert np.isnan(signal_values(obs, pairs, "l2")).all()
    with pytest.raises(ValueError, match="satellite order"):
        signal_values(obs.sel(sv=["G01", "G02"]), pairs, "l1")
    with pytest.raises(ValueError, match="role"):
        signal_values(obs, pairs, "unknown")


@pytest.mark.parametrize(
    ("sv", "phase1", "phase2", "frequency1", "frequency2"),
    [
        ("G09", "L1C", "L5I", 1575.42e6, 1176.45e6),
        ("E21", "L1X", "L7Q", 1575.42e6, 1207.14e6),
        ("R26", "L4A", "L6X", 1600.995e6, 1248.06e6),
        ("C30", "L2I", "L7I", 1561.098e6, 1207.14e6),
        ("C32", "L1X", "L6I", 1575.42e6, 1268.52e6),
        ("J01", "L1X", "L6L", 1575.42e6, 1278.75e6),
        ("S20", "L1C", "L5Q", 1575.42e6, 1176.45e6),
        ("I03", "L5A", "L9A", 1176.45e6, 2492.028e6),
    ],
)
def test_rinex_carrier_frequencies(sv, phase1, phase2, frequency1, frequency2):
    obs = _single(sv, **{phase1: [2, 4], phase2: [6, 8]})
    (pair,) = select_signals(obs)
    assert (pair.l1, pair.l2) == (phase1, phase2)
    assert (pair.f1_hz, pair.f2_hz) == (frequency1, frequency2)


def test_bei_dou_version_302_b1_aliases_are_the_same_frequency():
    obs = _single("C09", version=3.02, L1I=[1, 2], L2I=[3, 4])
    (pair,) = select_signals(obs)
    assert pair.l2 is None
    assert pair.f1_hz == 1561.098e6
    obs["L7I"] = (("time", "sv"), [[5], [6]])
    (pair,) = select_signals(obs)
    assert pair.l2 == "L7I"
    assert (pair.f1_hz, pair.f2_hz) == (1561.098e6, 1207.14e6)


def test_no_glonass_frequency_is_guessed_when_some_assignments_are_missing():
    obs = xr.Dataset(
        {
            "L1": (("time", "sv"), [[1, 2], [3, 4]]),
            "L2": (("time", "sv"), [[5, 6], [7, 8]]),
            "P1": (("time", "sv"), [[9, 10], [11, 12]]),
            "P2": (("time", "sv"), [[13, 14], [15, 16]]),
        },
        coords={"sv": ["R01", "R02"]},
        attrs={"glonass_slot_freq": "  1 R02 -7"},
    )
    first, second = select_signals(obs)
    assert first == SignalPair("R01", l1="L1", p1="P1")
    assert second == SignalPair("R02", "L1", "L2", "P1", "P2", 1598.0625e6, 1242.9375e6)
    nav = xr.Dataset({"FreqNum": ("sv", [0])}, coords={"sv": ["R01"]})
    pair = select_signals(obs, nav=nav)[0]
    assert pair == SignalPair("R01", "L1", "L2", "P1", "P2", 1602e6, 1246e6)


def test_single_satellite_squeezed_or_anonymous():
    obs = _single(L1=[3, 4], L2=[2, 3])
    for drop, label in [(False, "G01"), (True, "<single>")]:
        single = obs.isel(sv=0, drop=drop)
        pairs = select_signals(single)
        assert pairs[0].sv == label
        np.testing.assert_equal(signal_values(single, pairs, "l1"), [[3], [4]])


def test_tec_preference_avoids_nearby_carriers_with_similar_coverage():
    # Ten E5a/E5 AltBOC transitions vs eight E1/E5a transitions.
    obs = _single("E11", L1C=[0, 0] + [1] * 9, L5Q=[2] * 11, L8Q=[3] * 11)
    (coverage,) = select_signals(obs)
    assert (coverage.l1, coverage.l2) == ("L5Q", "L8Q")
    (sensitive,) = select_signals(obs, prefer_tec=True)
    assert (sensitive.l1, sensitive.l2) == ("L1C", "L5Q")
    # Below the relative coverage floor the complete signal pair wins.
    obs["L1C"][2, 0] = 0
    assert select_signals(obs, prefer_tec=True) == [coverage]
    (restricted,) = select_signals(obs, bands=(1, 8), prefer_tec=True)
    assert (restricted.l1, restricted.l2) == ("L1C", "L8Q")
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_signals(obs, prefer_tec=True, require_code=True)


@pytest.mark.parametrize("bands", [(1, 1), (1,), (1, 2, 5), (0, 1), (False, 2), (1, 10)])
def test_invalid_band_restrictions(bands):
    with pytest.raises(ValueError, match="bands"):
        select_signals(_single(L1=[1]), bands=bands)


def test_phase_arcs_reset_on_gaps_power_loss_and_both_phase_flags():
    obs = _single(
        L1C=[1, 2, 3, 0, 5, 6, 7, 8, 9, 10, 11, 12],
        L2W=[1, 2, 3, 4, 5, 6, 7, 8, np.nan, 10, 11, 12],
        L1Clli=[0, np.nan, 1, 0, 0, 2, 2, 0, 0, 0, 0, 0],
        L2Wlli=[0, 4, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        C1C=[1] + [0] * 11,
    ).assign_coords(
        epoch_flag=("time", [0] * 10 + [1, 0]),
        time=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20],
    )
    pairs = select_signals(obs)
    arcs = phase_arcs(obs, pairs)
    assert np.flatnonzero(arcs.loss_of_lock).tolist() == [2, 7]
    assert np.flatnonzero(arcs.half_cycle).tolist() == [5, 6]
    assert np.flatnonzero(arcs.power_failure).tolist() == [10]
    assert np.flatnonzero(~arcs.valid).tolist() == [3, 5, 6, 8]
    assert np.flatnonzero(arcs.start).tolist() == [0, 2, 4, 7, 9, 10, 11]
    phases = signal_values(obs, pairs, "l1"), signal_values(obs, pairs, "l2")
    cached = phase_arcs(obs, pairs, phases=phases)
    np.testing.assert_equal(cached.valid, arcs.valid)
    np.testing.assert_equal(cached.start, arcs.start)


def test_lli_bit_one_depends_on_rinex_generation():
    obs = _single(version=2.11, L1=[1, 2, 3, 4, 5], L1lli=[0, 2, 2, 0, 4])
    pairs = select_signals(obs)
    v2 = phase_arcs(obs, pairs)
    assert not v2.half_cycle.any()
    assert v2.valid.all()
    assert np.flatnonzero(v2.start).tolist() == [0, 1, 3]
    obs.attrs["version"] = 3.05
    modern = phase_arcs(obs, pairs)
    assert np.flatnonzero(modern.half_cycle).tolist() == [1, 2]
    assert np.flatnonzero(modern.start).tolist() == [0, 3]
    keep = phase_arcs(obs, pairs, reject_half_cycle=False)
    assert keep.valid.all()
    assert np.flatnonzero(keep.start).tolist() == [0, 1, 3]


def test_gap_limit_includes_exact_boundary_and_uses_observed_cadence():
    obs = _single(L1C=np.arange(1, 6)).assign_coords(
        time=np.datetime64("2020-01-01", "ns") + np.array([0, 30, 60, 120, 180], "timedelta64[s]")
    )
    obs.attrs["interval"] = 1
    pairs = select_signals(obs)
    assert np.flatnonzero(phase_arcs(obs, pairs, max_gap_s=30).start).tolist() == [0, 3, 4]
    assert np.flatnonzero(phase_arcs(obs, pairs).start).tolist() == [0]


def test_epoch_steps_retain_one_picosecond_across_nanosecond_boundaries():
    obs = _single(L1=[1, 2, 3, 4]).assign_coords(
        time=np.datetime64("2026-05-10", "ns") + np.array([0, 0, 1, 1], dtype="timedelta64[ns]"),
        time_residual_ps=("time", np.array([998, 999, 0, 1], dtype=np.uint16)),
    )
    np.testing.assert_equal(epoch_steps(obs), np.full(3, 1e-12))
    assert np.flatnonzero(phase_arcs(obs, select_signals(obs)).start).tolist() == [0]
    for residuals in ([998, 998, 0, 1], [999, 998, 0, 1]):
        bad = obs.assign_coords(time_residual_ps=("time", residuals))
        with pytest.raises(ValueError, match="strictly increasing"):
            phase_arcs(bad, select_signals(bad))
    for value in (-1, 0.5, 1000, np.nan):
        bad = obs.assign_coords(time_residual_ps=("time", [0, value, 0, 1]))
        with pytest.raises(ValueError, match="picoseconds"):
            epoch_steps(bad)


@pytest.mark.parametrize("max_gap_s", [0, -0.1, np.nan, np.inf, True])
def test_phase_arcs_reject_invalid_gap(max_gap_s):
    obs = _single(L1=[1, 2])
    with pytest.raises(ValueError, match="max_gap_s"):
        phase_arcs(obs, select_signals(obs), max_gap_s=max_gap_s)


def test_phase_arcs_invalid_flags_and_times():
    obs = _single(L1=[1, 2], L1lli=[0, 8])
    with pytest.raises(ValueError, match="LLI"):
        phase_arcs(obs, select_signals(obs))
    with pytest.raises(ValueError, match="NaT"):
        epoch_steps(obs.assign_coords(time=np.array(["2020-01-01", "NaT"], dtype="datetime64[ns]")))


def test_phase_arcs_empty_selection_and_single_epoch():
    obs = _single(L1=[3.0])
    single = phase_arcs(obs, select_signals(obs))
    assert single.start.shape == (1, 1) and single.start.all()
    for dim in ("sv", "time"):
        empty = obs.isel({dim: slice(0)})
        arcs = phase_arcs(empty, select_signals(empty))
        assert arcs.valid.shape == empty.L1.shape
        assert not arcs.start.any()
