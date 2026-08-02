"""Signal emission and position estimates using matched OBS/NAV data."""

from __future__ import annotations

import numpy as np
import pytest

import rinexpy as rp

from .conftest import fixture


@pytest.fixture
def pair():
    return rp.load(fixture("14601736.18o")), rp.load(fixture("14601736.18n"))


@pytest.mark.parametrize("records", [True, False])
def test_transmission_matches_rtklib_legacy_gps(pair, records):
    # Independent RTKLIB 71db0ffa eph2pos, evaluating at t_rx - C1/c
    # and again with the satellite clock correction including TGD.
    obs, _ = pair
    nav = rp.load(fixture("14601736.18n"), records=records)
    ds = rp.gps_transmit_states(obs, nav)
    assert ds.sizes == {"time": 3, "sv": 6, "ECEF": 3}
    np.testing.assert_array_equal(ds.valid.sum("sv"), [5, 6, 6])
    first = ds.sel(sv="G03").isel(time=0)
    assert first.code_l1.item() == "C1"
    assert first.transmit_time.values == np.datetime64("2018-06-22T06:17:29.924122460")
    np.testing.assert_allclose(
        first.position,
        [-22563045.08081881, 12258157.73688153, 6639295.273183015],
        rtol=0,
        atol=3e-6,
    )
    assert first.clock_bias_s.item() == pytest.approx(9.335596943967145e-05, abs=1e-16)
    assert first.corrected_range_m.item() == pytest.approx(
        0.07587754011992955 * 299792458, abs=1e-6
    )
    assert np.isnat(ds.sel(sv="G16").transmit_time.values[0])


def test_missing_code_and_expired_or_unhealthy_broadcasts_are_not_zeros(pair):
    obs, nav = pair
    nav["health"].loc[{"sv": "G03"}] = 1
    obs["C1"].loc[{"sv": "G07"}] = 0
    snapshot = obs.copy(deep=True)
    ds = rp.gps_transmit_states(obs, nav, codes="C1")
    for sv in ("G03", "G07"):
        assert not ds.sel(sv=sv).valid.any()
        assert ds.sel(sv=sv).position.isnull().all()
        assert ds.sel(sv=sv).corrected_range_m.isnull().all()
    assert not rp.gps_transmit_states(obs, nav, max_age_s=1).valid.any()
    assert snapshot.identical(obs)


def test_dual_code_selection_per_satellite_removes_group_delay(pair):
    obs, nav = pair
    first = rp.gps_transmit_states(obs, nav, dual_frequency=True)
    assert first.code_l2.sel(sv="G23").item() == "P2"
    assert first.code_l2.sel(sv="G03").item() == "C2"
    p1, p2 = (obs[name].sel(sv="G23") for name in ("C1", "P2"))
    expected = (154**2 * p1 - 120**2 * p2) / (154**2 - 120**2)
    np.testing.assert_allclose(first.range_m.sel(sv="G23"), expected, atol=1e-7, rtol=0)
    changed = nav.copy(deep=True)
    changed["TGD"] += 1e-7
    other = rp.gps_transmit_states(obs, changed, dual_frequency=True)
    assert first.corrected_range_m.equals(other.corrected_range_m)
    forced = rp.gps_transmit_states(obs, nav, dual_frequency=True, codes=("C1", "P2"))
    assert forced.valid.sel(sv="G23").all()
    assert not forced.valid.sel(sv="G03").any()


def test_empty_ranges_and_invalid_inputs(pair):
    obs, nav = pair
    assert not rp.gps_transmit_states(obs * np.nan, nav).valid.any()
    for kwargs in [{"codes": "L1"}, {"codes": "C1", "dual_frequency": True}, {"codes": "C1C"}]:
        with pytest.raises(ValueError, match="code"):
            rp.gps_transmit_states(obs, nav, **kwargs)
    with pytest.raises(ValueError, match="GPS time"):
        rp.gps_transmit_states(obs.assign_attrs(time_system="UTC"), nav)
    with pytest.raises(ValueError, match="unique"):
        rp.gps_transmit_states(obs.isel(sv=[1, 1]), nav)
    with pytest.raises(ValueError, match="no GPS"):
        rp.gps_transmit_states(obs.sel(sv=["E07", "E19"]), nav)
