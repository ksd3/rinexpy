"""Per-satellite signal selection and alignment for QC and positioning."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy._signals import SignalPair, select_signals, signal_values

from .conftest import fixture


def _single(sv="G01", *, version=3.05, **variables):
    return xr.Dataset(
        {k: (("time", "sv"), np.asarray(v, dtype=float)[:, None]) for k, v in variables.items()},
        coords={"sv": [sv]},
        attrs={"version": version},
    )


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
