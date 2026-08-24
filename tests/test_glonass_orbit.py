"""UTC GLONASS FDMA selection, propagation, and independent numerical checks."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from rinexpy.broadcast import GlonassEphemeris, glonass_state
from rinexpy.nav2 import rinexnav2
from rinexpy.nav3 import rinexnav3
from rinexpy.nav_writer import write_nav3

from .conftest import fixture

_EPOCH = np.datetime64("2018-07-28T23:45:00", "ns")
_SUNDAY = np.datetime64("2018-07-29T00:00:00", "ns")


def _nav(records: bool = True) -> xr.Dataset:
    return rinexnav2(fixture("p1462100.18g"), records=records)


@pytest.mark.parametrize("records", [True, False])
def test_signed_integration_against_rtklib(records):
    """RTKLIB 71db0ffa geph2pos and glorbit on p1462100.18g rows 1, 2, 3, 1, 2."""
    offsets_ms = [-900000, -423125, 415875, 687375, 900000]
    query = _EPOCH + np.array(offsets_ms, dtype="timedelta64[ms]")
    result = glonass_state(_nav(records), ["R22", "R23", "R08", "R22", "R23"], query)
    position = [
        [1895589.967838094, -21441174.306823406, 13784897.172279373],
        [-8456443.552354274, -7236872.519641764, 22937514.195102092],
        [-9491057.868957985, -19274141.6101915, 13809747.389390793],
        [2383914.8850176493, -23878012.541324604, 8828847.15171419],
        [-7329069.657871768, -11146170.214974284, 21727931.657516573],
    ]
    velocity = [
        [528.0008975022402, -1820.0504136571162, -2891.2622278630283],
        [1038.5499568283378, -2972.2133338698377, -554.4090551320489],
        [1214.7895122438433, 1440.7137172469768, 2856.8211678162243],
        [108.0005481581738, -1222.1429057381108, -3321.6869449616465],
        [662.940337749329, -2908.714534899807, -1267.5374289818103],
    ]
    clocks = [
        -5.727540701628e-05,
        0.00016858258618410862,
        2.206861972809e-05,
        -5.727540701628e-05,
        0.0001685849929344632,
    ]
    assert result["valid"].all()
    np.testing.assert_allclose(result["position_m"], position, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["velocity_m_per_s"], velocity, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["clock_bias_s"], clocks, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(result["frequency_channel"], [-3, 3, 6, -3, 3])
    np.testing.assert_array_equal(result["age_s"], np.abs(offsets_ms) / 1000)


def test_velocity_and_clock_rate_are_derivatives_at_one_broadcast():
    model = GlonassEphemeris(_nav())
    epochs = _EPOCH + np.array([412750, 412875, 413000], dtype="timedelta64[ms]")
    result = model.state("R23", epochs)
    assert result["valid"].all()
    dt_s = (epochs[2] - epochs[0]) / np.timedelta64(1, "s")
    p = result["position_m"]
    velocity = result["velocity_m_per_s"][1]
    # Finite differences also differentiate the truncation error of the
    # fractional RK4 step. The comparison allows 0.005 mm/s for this.
    np.testing.assert_allclose(velocity, (p[2] - p[0]) / dt_s, rtol=0, atol=5e-6)

    site_m = [-1268265, -4725384, 4075610]
    ranges = np.linalg.norm(p - site_m, axis=-1)
    rate = (p[1] - site_m) @ velocity / ranges[1]
    np.testing.assert_allclose(rate, (ranges[2] - ranges[0]) / dt_s, rtol=0, atol=5e-6)
    clocks = result["clock_bias_s"]
    np.testing.assert_allclose(
        result["clock_drift_s_per_s"], (clocks[2] - clocks[0]) / dt_s, rtol=0, atol=1e-18
    )


def test_rinex_utc_clock_epoch_is_the_initial_state():
    nav = _nav()
    result = glonass_state(nav, nav.sv.values, nav.time.values)
    assert result["valid"].all()
    np.testing.assert_array_equal(result["age_s"], 0)
    for name, fields in [("position_m", ("X", "Y", "Z")), ("velocity_m_per_s", ("dX", "dY", "dZ"))]:
        expected = np.column_stack([nav[k].values for k in fields])
        np.testing.assert_array_equal(result[name], expected)
    np.testing.assert_array_equal(result["clock_bias_s"], nav.SVclockBias)
    np.testing.assert_array_equal(result["clock_drift_s_per_s"], nav.SVrelFreqBias)


def test_mixed_grid_matches_reordered_compact_and_transposed():
    path = fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz")
    dense = rinexnav3(path)
    records = rinexnav3(path, records=True).isel(record=slice(None, None, -1))
    labels = ["R01", "G01", "R06", "R99", "R01_1"]
    times = _EPOCH + np.array([0, -66, "NaT"], dtype="timedelta64[s]")[:, None]
    expected = glonass_state(dense, labels, times)
    assert expected["position_m"].shape == (3, 5, 3)
    assert expected["valid"].sum() == 4
    for nav in (records, dense.transpose(), dense.assign(dX=dense.dX.T)):
        actual = glonass_state(nav, labels, times)
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
            if name != "valid":
                assert np.isnan(actual[name][~actual["valid"]]).all()


def test_availability_uses_frame_time_and_survives_nav2_to_nav3(tmp_path):
    original = _nav().isel(record=[4, 0])
    path = write_nav3(original, tmp_path / "frames.rnx")
    times = _SUNDAY + np.array([-30001, -30000, -1, 0, 1], dtype="timedelta64[ms]")
    for nav in (original, rinexnav3(path)):
        model = GlonassEphemeris(nav)
        held = model.state("R22", times, selection="available")
        nearest = model.state("R22", times)
        np.testing.assert_array_equal(held["valid"], [False, True, True, True, True])
        # At midnight the new frame is available, while nearest still
        # prefers Saturday's ephemeris on the exact 900 s tie.
        assert held["clock_bias_s"][3] == original.SVclockBias.values[0]
        assert nearest["clock_bias_s"][3] == original.SVclockBias.values[1]
        np.testing.assert_array_equal(held["age_s"], [np.nan, 870, 899.999, 900, 899.999])


@pytest.mark.parametrize(("version", "frame"), [(2.11, 86370), (3.05, 604770), (4.02, -30)])
def test_frame_just_before_week_boundary(version, frame):
    nav = _nav().isel(record=[0]).assign_coords(time=("record", [_SUNDAY]))
    nav.attrs["version"] = version
    nav.MessageFrameTime.values[:] = frame
    times = _SUNDAY + np.array([-30000000001, -30000000000, 0], dtype="timedelta64[ns]")
    state = glonass_state(nav, "R22", times, selection="available")
    np.testing.assert_array_equal(state["valid"], [False, True, True])
    np.testing.assert_array_equal(state["age_s"], [np.nan, 30, 0])


def test_unknown_frame_and_frequency_do_not_invent_midnight_or_channel_zero():
    nav = _nav().isel(record=[0, 1])
    nav.MessageFrameTime.values[:] = [np.nan, 999999999.999]
    nav.FreqNum.values[:] = [np.nan, 0]
    eph = GlonassEphemeris(nav)
    nav.FreqNum.values[:] = 6  # An existing index is a snapshot.
    assert not eph.state(nav.sv, _SUNDAY, selection="available")["valid"].any()
    nearest = eph.state(nav.sv, _SUNDAY)
    assert nearest["valid"].all()
    np.testing.assert_array_equal(nearest["frequency_channel"], [np.nan, 0])


def test_glonass_m_health_checks_and_duplicate_suffixes():
    nav = _nav(False).sel(time=[_EPOCH], sv=["R22", "R22"]).assign_coords(sv=["R22", "R22_1"])
    nav["StatusFlags"] = (("time", "sv"), [[179, 179]])
    nav["HealthFlags"] = (("time", "sv"), [[7, 3]])
    nav.FreqNum.values[0] = [-3, 0]
    eph = GlonassEphemeris(nav)
    assert eph.state("R22", _EPOCH)["frequency_channel"] == 0
    assert eph.state("R22", _EPOCH, healthy_only=False)["frequency_channel"] == -3

    nav = nav.isel(sv=1, time=0)
    for primary, status, flags, usable in [
        (0, 179, 0, True),  # AC=0 means C is ignored.
        (0, 179, 1, True),
        (0, 179, 2, False),  # AC=1, C=0
        (0, 179, 3, True),
        (0, 179, 4, False),  # String 3 health
        (0, 0, 4, True),  # String 3 flag inapplicable
        (0, 179, np.nan, True),
        (1, 179, 3, False),
        (np.nan, 179, 3, False),
    ]:
        nav = nav.assign(health=float(primary), StatusFlags=float(status), HealthFlags=float(flags))
        assert glonass_state(nav, "R22", _EPOCH)["valid"].item() is usable


def test_cdma_incomplete_and_unphysical_states_are_excluded():
    nav = _nav().isel(record=[0]).assign_coords(message_type=("record", ["FDMA"]))
    assert glonass_state(nav, "R22", _EPOCH)["valid"].item()
    for incomplete in (
        nav.assign_coords(message_type=("record", ["L1OC"])),
        nav.assign_coords(message_type=("record", ["L3OC"])),
        nav.drop_vars("dX2"),
        nav.assign(X=0, Y=0, Z=0),
        nav.assign(dX=np.nan),
        nav.assign(X=1e99),
        nav.assign(SVclockBias=np.inf),
    ):
        assert not glonass_state(incomplete, "R22", _EPOCH, healthy_only=False)["valid"]


def test_age_cutoff_empty_inputs_and_scalar_shape():
    eph = GlonassEphemeris(_nav().isel(record=0))
    scalar = eph.state("R22", datetime(2018, 7, 28, 23, 45), max_age_s=0)
    assert scalar["position_m"].shape == (3,)
    assert scalar["valid"].shape == ()
    assert scalar["valid"].item()
    times = _SUNDAY + np.array([0, 1], dtype="timedelta64[ns]")
    np.testing.assert_array_equal(eph.state("R22", times)["valid"], [True, False])
    assert not eph.state("R22", times, max_age_s=899)["valid"].any()
    assert eph.state([], _EPOCH)["position_m"].shape == (0, 3)
    assert not glonass_state(rinexnav2(fixture("demo.10n")), "R22", _EPOCH)["valid"]
    for value in (-1, np.nan, np.inf, 900.001):
        with pytest.raises(ValueError, match="max_age_s"):
            eph.state("R22", _EPOCH, max_age_s=value)
    with pytest.raises(ValueError, match="selection"):
        eph.state("R22", _EPOCH, selection="future")


@pytest.mark.parametrize("small_blocks", [False, True])
def test_signed_minute_checkpoints_match_direct_steps_in_any_order(monkeypatch, small_blocks):
    from rinexpy import _glonass_orbit

    nav = _nav().isel(record=slice(0, 3))
    labels = nav.sv.values
    offsets = np.array(
        [-900000, -899999, -60000, -59999, -1, 0, 1000, 60001, 687375, 900000],
        dtype="timedelta64[ms]",
    )
    epochs = _EPOCH + offsets
    # Each fresh, one-epoch selection integrates its three broadcasts directly.
    direct = [glonass_state(nav, labels, epoch) for epoch in epochs]
    if small_blocks:
        # Exercise both the multi-day checkpoint path and partial RK4 blocks.
        monkeypatch.setattr(_glonass_orbit, "_TABLE_ROWS", 2)
        monkeypatch.setattr(_glonass_orbit, "_QUERY_ROWS", 7)

    model = GlonassEphemeris(nav)
    for order in (np.arange(epochs.size), np.random.default_rng(4).permutation(epochs.size)):
        actual = model.state(labels, epochs[order, None])
        for name in actual:
            expected = np.stack([direct[i][name] for i in order])
            np.testing.assert_array_equal(actual[name], expected)

    # Repeated solver updates may change the satellite subset or the times.
    for i in (9, 8, 0, 2, 7):
        actual = model.state(labels[:2], epochs[i])
        for name in actual:
            np.testing.assert_array_equal(actual[name], direct[i][name][:2])


def test_leap_second_changes_age_cutoff_and_nearest_upload():
    # 23:45 to 00:00 is 901 elapsed seconds on a positive leap day.
    midnight = np.datetime64("2017-01-01T00:00:00", "ns")
    labels = midnight + np.array([-900, 900], "timedelta64[s]")
    nav = _nav().isel(record=[0, 4]).assign_coords(time=("record", labels))
    nav.MessageFrameTime.values[:] = [84600, 0]
    nav.SVclockBias.values[:] = [1e-5, 2e-5]
    nav.SVrelFreqBias.values[:] = 0
    old = GlonassEphemeris(nav.isel(record=0))
    times = midnight + np.array([-1_000_000_000, -1, 0, 1], "timedelta64[ns]")
    for policy in ("nearest", "available"):
        assert not old.state("R22", midnight, selection=policy)["valid"]
        state = glonass_state(nav, "R22", times, selection=policy)
        np.testing.assert_array_equal(state["clock_bias_s"], [1e-5, 1e-5, 2e-5, 2e-5])
        np.testing.assert_allclose(
            state["age_s"], [899, 900 - 1e-9, 900, 900 - 1e-9], rtol=0, atol=1e-12
        )


def test_leap_between_frame_and_toc_preserves_utc_availability_and_elapsed_seconds():
    midnight = np.datetime64("2017-01-01T00:00:00", "ns")
    nav = _nav().isel(record=[0]).assign_coords(time=("record", [midnight]))
    nav.MessageFrameTime.values[:] = 86370
    times = midnight + np.array([-30_000_000_001, -30_000_000_000, -1], "timedelta64[ns]")
    result = glonass_state(nav, "R22", times, selection="available")
    np.testing.assert_array_equal(result["valid"], [False, True, True])
    np.testing.assert_allclose(result["age_s"], [np.nan, 31, 1 + 1e-9], rtol=0, atol=1e-12)

    # Compare identical physical integration spans on an ordinary day.
    ordinary = nav.assign_coords(time=("record", [_SUNDAY]))
    stamps = _SUNDAY - np.array([31_000_000_000, 1_000_000_001], "timedelta64[ns]")
    expected = glonass_state(ordinary, "R22", stamps)
    for field in ("position_m", "velocity_m_per_s", "clock_bias_s"):
        np.testing.assert_array_equal(result[field][1:], expected[field])


@pytest.mark.parametrize("offset_ns", [1, -1, 1_000_000_000, 2_000_000_000, 3_000_000_000])
def test_off_grid_fdma_duplicates_cannot_displace_real_ephemeris(offset_ns):
    # BKG BRDC00WRD_R_2016366 and 2017001 contain repeated GLONASS states
    # tagged 2 or 3 seconds after the true reference epoch.
    shifted = _EPOCH + np.timedelta64(offset_ns, "ns")
    nav = _nav().isel(record=[0, 0]).assign_coords(time=("record", [shifted, _EPOCH]))
    before = nav.copy(deep=True)
    model = GlonassEphemeris(nav)
    assert model.diagnostics["records"] == 2
    assert model.diagnostics["off_grid_epochs"] == 1
    assert model.diagnostics["usable"] == model.diagnostics["healthy"] == 1
    model.diagnostics["records"] = 0
    assert model.diagnostics["records"] == 2
    expected = glonass_state(nav.isel(record=1), "R22", shifted)
    actual = model.state("R22", shifted)
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
    assert not glonass_state(nav.isel(record=0), "R22", shifted, healthy_only=False)["valid"]
    xr.testing.assert_identical(nav, before)


def test_all_fdma_update_intervals_and_cdma_exclusion():
    # ICD 5.1 Table 4.3 permits unchanged tb and 30, 45 and 60 minute updates.
    times = _EPOCH + np.array([0, 0, 30, 75, 135, 135], "timedelta64[m]")
    nav = (
        _nav()
        .isel(record=[0] * len(times))
        .assign_coords(time=("record", times), message_type=("record", ["FDMA"] * 5 + ["L1OC"]))
    )
    index = GlonassEphemeris(nav)
    assert index.diagnostics["records"] == index.diagnostics["healthy"] == 5
    assert index.diagnostics["off_grid_epochs"] == 0
    assert index.state("R22", times, max_age_s=0)["valid"].all()
    assert not any(GlonassEphemeris(nav.isel(record=-1)).diagnostics.values())


@pytest.mark.parametrize("version", [3.03, 3.05, 4.02])
def test_day_frame_recovery_is_explicit_per_broadcast(version):
    # On Tuesday a zero week tag denotes Sunday, two days too early.
    midnight = np.datetime64("2018-07-31T00:00:00", "ns")
    epoch = midnight + np.timedelta64(900, "s")
    nav = _nav().isel(record=[0, 1, 2, 5]).assign_coords(time=("record", [epoch] * 4))
    nav.attrs["version"] = version
    nav.MessageFrameTime.values[:] = [0, 2 * 86400 + 30, 9000, np.nan]
    original = nav.copy(deep=True)
    strict = GlonassEphemeris(nav)
    recovered = GlonassEphemeris(nav, legacy_day_frames=True)
    assert strict.diagnostics["day_frame_candidates"] == 1
    assert strict.diagnostics["unavailable_frames"] == 3
    assert strict.diagnostics["recovered_day_frames"] == 0
    assert recovered.diagnostics["day_frame_candidates"] == 1
    assert recovered.diagnostics["unavailable_frames"] == 2
    assert recovered.diagnostics["recovered_day_frames"] == 1
    assert strict.state(nav.sv, epoch, healthy_only=False)["valid"].all()
    strict_state = strict.state(nav.sv, epoch, selection="available", healthy_only=False)
    np.testing.assert_array_equal(strict_state["valid"], [False, True, False, False])
    times = midnight + np.array([0, 30], "timedelta64[s]")[:, None]
    state = glonass_state(
        nav, nav.sv, times, selection="available", healthy_only=False, legacy_day_frames=True
    )
    np.testing.assert_array_equal(
        state["valid"], [[True, False, False, False], [True, True, False, False]]
    )
    xr.testing.assert_identical(nav, original)


def test_recovered_day_frame_respects_causal_cutoff_at_week_boundary():
    nav = _nav().isel(record=[0])
    nav.attrs["version"] = 3.03
    nav.MessageFrameTime.values[:] = 86370
    times = _SUNDAY + np.array([-30_000_000_001, -30_000_000_000, 0], "timedelta64[ns]")
    strict = GlonassEphemeris(nav)
    assert not strict.state("R22", times, selection="available")["valid"].any()
    model = GlonassEphemeris(nav, legacy_day_frames=True)
    np.testing.assert_array_equal(
        model.state("R22", times, selection="available")["valid"], [False, True, True]
    )
    for key, value in strict.state("R22", times).items():
        np.testing.assert_array_equal(model.state("R22", times)[key], value)


@pytest.mark.parametrize("version", [2.11, 3.05, 4.02])
def test_half_hour_frame_window_preserves_longest_update_interval(version):
    epoch = _SUNDAY + np.timedelta64(2, "h")
    nav = _nav().isel(record=[0, 1, 2, 5]).assign_coords(time=("record", [epoch] * 4))
    nav.attrs["version"] = version
    nav.MessageFrameTime.values[:] = [5400, 5399, 9000, 9001]
    for legacy in (False, True):
        model = GlonassEphemeris(nav, legacy_day_frames=legacy)
        assert model.diagnostics["unavailable_frames"] == 2
        assert model.diagnostics["day_frame_candidates"] == 0
        actual = model.state(nav.sv.values, epoch, selection="available", healthy_only=False)
        # The +1800 s frame is valid metadata but still in the future.
        np.testing.assert_array_equal(actual["valid"], [True, False, False, False])


def test_glonass_long_invalid_prn_cannot_alias_a_slot():
    nav = _nav().isel(record=[0]).assign_coords(sv=("record", ["R220"]))
    with pytest.raises(ValueError, match="satellite label"):
        GlonassEphemeris(nav)
