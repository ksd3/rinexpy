"""Identify mutually inconsistent GPS LNAV copies without guessing which to trust."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.broadcast import BroadcastEphemeris, broadcast_state
from rinexpy.nav_writer import write_nav3

from .conftest import fixture


def _copies(n=2):
    nav = rp.rinexnav(fixture("demo.10n"), records=True).isel(record=[1] * n)
    nav.TransTime.values[:] = 410400 + np.arange(n) * 10
    return nav


@pytest.mark.parametrize("records", [False, True])
@pytest.mark.parametrize("selection", ["available", "nearest"])
def test_report_same_issue_with_different_orbits_and_exclude_all_copies(
    tmp_path, records, selection
):
    copies = _copies(3)
    # Two contradictory IDOT values from G16 BRD400DLR, 2024-04-09
    # 21:59:44 GPST, repeated here on controlled G13 records.
    copies.IDOT.values[:] = [4.628764235181e-10, 2.682254583813e-10, 4.628764235181e-10]
    nav = rp.rinexnav(write_nav3(copies, tmp_path / "copies.rnx"), records=records)
    original = nav.copy(deep=True)
    t = copies.time.values[0]
    plain = BroadcastEphemeris(nav)
    assert plain.lnav_conflicts is None and plain.lnav_unchecked_count is None
    assert plain.state("G13", t, selection=selection)["valid"]
    checked = BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    assert checked.lnav_unchecked_count == 0
    (issue,) = checked.lnav_conflicts
    assert issue.sv == "G13"
    assert issue.toc == issue.toe == t
    assert issue.iode == 133 and issue.iodc == 389
    assert issue.fields == ("IDOT",)
    np.testing.assert_array_equal(
        issue.transmission_times, t + np.array([-3600, -3590, -3580], dtype="timedelta64[s]")
    )
    result = checked.state("G13", t, selection=selection, healthy_only=False)
    assert not result["valid"] and np.isnan(result["clock_bias_s"])
    assert not broadcast_state(nav, "G13", t, selection=selection, exclude_lnav_conflicts=True)[
        "valid"
    ]
    xr.testing.assert_identical(nav, original)


@pytest.mark.parametrize(
    ("field", "step"),
    [
        ("SVclockBias", 2**-31),
        ("SVclockDrift", 2**-43),
        ("SVclockDriftRate", 2**-55),
        ("TGD", 2**-31),
        ("sqrtA", 2**-19),
        ("M0", np.pi * 2**-31),
        ("Cic", 2**-29),
        ("Crc", 2**-5),
        ("Eccentricity", 2**-33),
        ("IDOT", np.pi * 2**-43),
    ],
)
def test_encoded_resolution_tolerates_different_rinex_decimal_rounding(field, step):
    nav = _copies()
    nav[field].values[1] += step * 0.01
    assert BroadcastEphemeris(nav, exclude_lnav_conflicts=True).lnav_conflicts == ()
    nav[field].values[1] += step
    (issue,) = BroadcastEphemeris(nav, exclude_lnav_conflicts=True).lnav_conflicts
    assert issue.fields == (field,)


@pytest.mark.parametrize("change", ["sv", "time", "Toe", "IODE", "IODC"])
def test_each_issue_key_separates_other_uploads(change):
    nav = _copies()
    nav.Cus.values[1] += 1e-7
    if change == "sv":
        nav = nav.assign_coords(sv=("record", ["G13", "G14"]))
    elif change == "time":
        nav = nav.assign_coords(
            time=("record", nav.time.values + np.array([0, 16], dtype="timedelta64[s]"))
        )
    else:
        nav[change].values[1] += 1
    assert BroadcastEphemeris(nav, exclude_lnav_conflicts=True).lnav_conflicts == ()


def test_missing_issue_numbers_do_not_merge_and_missing_group_delay_is_not_zero():
    nav = _copies()
    nav.IODE.values[:] = 0
    nav.IODC.values[:] = 0
    nav.TGD.values[:] = [np.nan, 1e-9]
    checked = BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    assert checked.lnav_conflicts == () and checked.lnav_unchecked_count == 0
    nav.TGD.values[:] = [0, 1e-9]
    (issue,) = BroadcastEphemeris(nav, exclude_lnav_conflicts=True).lnav_conflicts
    assert issue.fields == ("TGD",)
    nav.IODE.values[:] = [np.nan, 2.5]
    for dataset in [nav, nav.drop_vars("IODC")]:
        checked = BroadcastEphemeris(dataset, exclude_lnav_conflicts=True)
        assert checked.lnav_conflicts == () and checked.lnav_unchecked_count == 2
        assert checked.state("G13", nav.time.values[0])["valid"]


def test_conflict_filter_keeps_older_issue_only_within_age_limit():
    nav = _copies(3)
    nav.Cus.values[1] += 1e-7
    nav.IODE.values[2] -= 1
    nav.IODC.values[2] -= 1
    nav.TransTime.values[2] -= 600
    nav.TGD.values[2] = 2e-9
    t = nav.time.values[0]
    # The audit can reject a conflicting copy even before its duplicate
    # arrived. The filtering is a full-archive operation.
    early = t - np.timedelta64(3600, "s")
    checked = BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    assert checked.state("G13", early, selection="available")["tgd_s"] == 2e-9
    assert not checked.state("G13", early, selection="available", max_age_s=3500)["valid"]
    assert BroadcastEphemeris(nav).state("G13", early, selection="available")["tgd_s"] == 0


def test_conflicts_do_not_leak_across_families_or_unusable_rows():
    nav = _copies(5).assign_coords(
        message_type=("record", ["LNAV", "CNAV", "LNAV", "LNAV", "LNAV"])
    )
    nav.Cus.values[1:3] += 1e-7
    nav.SVclockBias.values[2] = np.nan
    nav.health.values[-1] = 63
    assert BroadcastEphemeris(nav, exclude_lnav_conflicts=True).lnav_conflicts == ()
    nav.Omega0.values[-1] += 3e-9
    nav.TransTime.values[-1] = np.nan
    (issue,) = BroadcastEphemeris(nav, exclude_lnav_conflicts=True).lnav_conflicts
    assert issue.fields == ("Omega0",) and len(issue.transmission_times) == 3
    assert np.isnat(issue.transmission_times[-1])


def test_explicit_lnav_policy_validated_even_for_empty_inputs():
    assert BroadcastEphemeris(xr.Dataset(), exclude_lnav_conflicts=True).lnav_conflicts == ()
    with pytest.raises(ValueError, match="exclude_lnav_conflicts"):
        BroadcastEphemeris(xr.Dataset(), message_type="CNAV", exclude_lnav_conflicts=True)


def test_cross_satellite_orbit_collisions_with_other_clock_and_epoch():
    # BRD4 2024-04-02 had a G07 entry sharing the full G26 orbit model,
    # but using the G20 clock, a different epoch and a later transmission.
    nav = _copies(3).assign_coords(sv=("record", ["G07", "G26", "G07_1"]))
    toc = nav.time.values.copy()
    toc[1] += np.timedelta64(7184, "s")
    nav = nav.assign_coords(time=("record", toc))
    nav.Toe.values[1] += 7184
    nav.SVclockBias.values[1] -= 2e-4
    nav.TransTime.values[1] += 7184
    nav.Io.values[1] += 1e-13  # decimal rounding within one encoded word
    nav.IODE.values[2] += 1
    nav.IODC.values[2] += 1
    nav.Cus.values[2] += 2**-29
    plain = BroadcastEphemeris(nav)
    assert plain.lnav_orbit_collisions is None
    assert plain.state(["G07", "G26"], toc[:2])["valid"].all()
    checked = BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    assert checked.lnav_conflicts == ()
    (collision,) = checked.lnav_orbit_collisions
    assert collision.satellites == ("G07", "G26")
    np.testing.assert_array_equal(collision.toe, toc[:2])
    np.testing.assert_array_equal(collision.toc, toc[:2])
    assert len(collision.transmission_times) == 2
    state = checked.state(["G07", "G26"], toc[:2])
    np.testing.assert_array_equal(state["valid"], [True, False])
    # An eligible issue remains for G07, with a different orbit.
    assert not np.array_equal(state["position_m"][0], plain.state("G07", toc[0])["position_m"])


def test_one_orbit_word_difference_and_same_prn_repeats_are_ordinary():
    nav = _copies(3).assign_coords(sv=("record", ["G13", "G13_1", "G14"]))
    nav.Cic.values[2] += 2**-29
    checked = BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    assert checked.lnav_conflicts == checked.lnav_orbit_collisions == ()
    assert checked.state(["G13", "G14"], nav.time.values[0])["valid"].all()


@pytest.mark.parametrize("method", ["spp_from_rinex", "tdcp_from_rinex", "rtk_from_rinex"])
def test_prebuilt_navigation_snapshot(method):
    source = fixture("14601736.18o")
    args = (source, source) if method == "rtk_from_rinex" else (source,)
    solve = getattr(rp, method)
    with rp.rinexnav(fixture("14601736.18n"), records=True) as nav:
        expected = solve(*args, nav)
        index = rp.BroadcastEphemeris(nav)
        nav.attrs["ionospheric_corr_GPS"][0] = 1.0
        nav.attrs["time_system"] = "UTC"
    xr.testing.assert_identical(solve(*args, index), expected)


def test_incompatible_navigation_index():
    source = fixture("14601736.18o")
    nav = rp.rinexnav(fixture("14601736.18n"), records=True)
    with pytest.raises(ValueError, match="LNAV index"):
        rp.spp_from_rinex(source, rp.BroadcastEphemeris(nav, message_type="CNAV"))


@pytest.mark.parametrize("selection", ["available", "nearest"])
def test_screen_at_transmit_time_and_record_scope(selection):
    nav = _copies()
    nav.IDOT.values[1] += 1e-10
    obs = xr.Dataset(
        {"C1": (("time", "sv"), [[22e6]])},
        coords={"time": [nav.time.values[0]], "sv": ["G13"]},
    )
    raw = rp.gps_transmit_states(obs, nav, selection=selection)
    assert raw.valid.item() and "lnav_conflicts" not in raw.attrs
    with pytest.raises(ValueError, match="rebuild"):
        rp.gps_transmit_states(obs, BroadcastEphemeris(nav), exclude_lnav_conflicts=True)
    expected = rp.gps_transmit_states(obs, nav, selection=selection, exclude_lnav_conflicts=True)
    assert not expected.valid.item()
    assert expected.attrs["lnav_conflicts"] == 1
    assert expected.attrs["lnav_orbit_collisions"] == 0
    assert expected.attrs["lnav_unchecked_count"] == 0
    index = rp.BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    xr.testing.assert_identical(expected, rp.gps_transmit_states(obs, index, selection=selection))


@pytest.mark.parametrize("method", ["spp_from_rinex", "tdcp_from_rinex", "rtk_from_rinex"])
def test_offline_screen_propagates_to_positioning(method):
    source = fixture("14601736.18o")
    args = (source, source) if method == "rtk_from_rinex" else (source,)
    solve = getattr(rp, method)
    nav = rp.rinexnav(fixture("14601736.18n"), records=True)
    expected = solve(*args, nav, exclude_lnav_conflicts=True)
    assert expected.attrs["lnav_conflicts"] == 0
    screened = rp.BroadcastEphemeris(nav, exclude_lnav_conflicts=True)
    xr.testing.assert_identical(expected, solve(*args, screened))
    with pytest.raises(ValueError, match="rebuild"):
        solve(*args, rp.BroadcastEphemeris(nav), exclude_lnav_conflicts=True)


def test_health_update_retires_older_model_for_positioning():
    nav = _copies()
    nav.health.values[1] = 63
    obs = xr.Dataset(
        {"C1": (("time", "sv"), [[22e6]])},
        coords={"time": [nav.time.values[0]], "sv": ["G13"]},
    )
    assert rp.gps_transmit_states(obs, nav, selection="available").valid.item()
    checked = rp.gps_transmit_states(obs, nav, selection="available", respect_health_updates=True)
    assert not checked.valid.item()
    assert checked.attrs["respect_health_updates"] == 1
    strict = rp.BroadcastEphemeris(nav, respect_health_updates=True)
    xr.testing.assert_identical(checked, rp.gps_transmit_states(obs, strict, selection="available"))
    with pytest.raises(ValueError, match="rebuild"):
        rp.gps_transmit_states(
            obs, rp.BroadcastEphemeris(nav), selection="available", respect_health_updates=True
        )
    with pytest.raises(ValueError, match="available"):
        rp.gps_transmit_states(obs, strict)


@pytest.mark.parametrize("method", ["spp_from_rinex", "tdcp_from_rinex", "rtk_from_rinex"])
def test_health_update_policy_reaches_all_steps(method):
    source = fixture("14601736.18o")
    args = (source, source) if method == "rtk_from_rinex" else (source,)
    solve = getattr(rp, method)
    nav = rp.rinexnav(fixture("14601736.18n"), records=True)
    kwargs = {"exclude_lnav_conflicts": True, "respect_health_updates": True}
    expected = solve(*args, nav, selection="available", **kwargs)
    assert expected.attrs["respect_health_updates"] == 1
    assert expected.attrs["lnav_conflicts"] == 0
    index = rp.BroadcastEphemeris(nav, **kwargs)
    xr.testing.assert_identical(expected, solve(*args, index, selection="available"))
    with pytest.raises(ValueError, match="available"):
        solve(*args, nav, **kwargs)
