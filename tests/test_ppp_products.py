"""Integration checks for the orbit and clock inputs to the PPP filter."""

from itertools import pairwise

import numpy as np
import pytest

from rinexpy.ppp import ppp_solve

from .test_ppp_driver import _synth_session


def test_kilometres_and_metres_give_the_same_solution_with_an_array_prior():
    obs, sp3, clk, truth = _synth_session()
    obs.attrs["position"] = truth + [20, -10, 5]
    reference = ppp_solve(obs, sp3, clk, elevation_mask_deg=5)
    sp3["position"] = sp3.position / 1000
    sp3.position.attrs["units"] = "km"
    actual = ppp_solve(obs, sp3, clk, elevation_mask_deg=5)
    np.testing.assert_allclose(actual["position"], reference["position"], atol=1e-5, rtol=0)
    assert np.linalg.norm(actual["position"] - truth) < 0.1
    sp3.position.attrs["units"] = "feet"
    with pytest.raises(ValueError, match="units"):
        ppp_solve(obs, sp3, clk)


def test_no_orbit_or_clock_coverage_is_not_a_position_fix():
    obs, sp3, clk, _ = _synth_session(n_epochs=5)
    day = np.timedelta64(1, "D")
    with pytest.raises(ValueError, match="SP3"):
        ppp_solve(obs, sp3.assign_coords(time=sp3.time + day), clk)
    with pytest.raises(ValueError, match="CLK"):
        ppp_solve(obs, sp3, clk.assign_coords(time=clk.time + day))
    with pytest.raises(ValueError, match="CLK"):
        ppp_solve(obs, sp3)
    with pytest.raises(ValueError, match="SP3"):
        ppp_solve(obs, sp3.isel(time=[]), clk)


def test_missing_clocks_skip_measurements_and_empty_epochs():
    obs, sp3, clk, _ = _synth_session(n_epochs=10)
    clk.bias.loc[{"time": obs.time[1]}] = np.nan
    clk.bias.loc[{"sv": "G01"}] = np.nan
    actual = ppp_solve(obs, sp3, clk)
    assert actual["n_epochs"] == 9
    assert actual["trace"][1]["epoch"] == obs.time.values[2].astype("datetime64[us]").item()
    assert all(0 < row["n_used"] < obs.sizes["sv"] for row in actual["trace"])
    # Removing a satellite with an unavailable clock has no further effect.
    for field in obs.data_vars:
        obs[field].loc[{"sv": "G01"}] = np.nan
    np.testing.assert_allclose(ppp_solve(obs, sp3, clk)["position"], actual["position"], rtol=0)


def test_product_blocks_align_reordered_satellites_and_do_not_mutate(monkeypatch):
    from rinexpy import ppp

    obs, sp3, clk, _ = _synth_session(n_epochs=20)
    expected = ppp_solve(obs, sp3, clk)
    monkeypatch.setattr(ppp, "_PRODUCT_BLOCK", 3)
    clk = clk.isel(sv=slice(None, None, -1)).transpose("sv", "time")
    sp3 = sp3.isel(sv=[6, 2, 7, 5, 0, 4, 3, 1])
    saved = [ds.copy(deep=True) for ds in (obs, sp3, clk)]
    actual = ppp_solve(obs.transpose("sv", "time"), sp3, clk)
    for ds, untouched in zip((obs, sp3, clk), saved):
        assert ds.identical(untouched)
    assert actual["trace"] == expected["trace"]


@pytest.mark.parametrize("split", [3, 8])
def test_gps_subset_matches_mixed_session_through_missing_epochs(split):
    obs, sp3, clk, _ = _synth_session(n_epochs=20)
    for var in obs.data_vars:
        obs[var].values[6:8] = np.nan
    obs["L2W"].values[10, 2] = np.nan
    obs["C1C"].values[11, 2] = 0
    masks = {"G02": np.arange(20) == 15}
    options = {"max_epochs": 18, "slip_masks": masks}
    expected = ppp_solve(obs, sp3, clk, **options)
    labels = list(obs.sv.values)
    mixed = obs.reindex(sv=["C05", *labels[:split], "E01", *labels[split:]])
    for var in mixed.data_vars:
        mixed[var].values.flags.writeable = False
    original = mixed.copy(deep=True)
    actual = ppp_solve(mixed, sp3, clk, **options)
    assert actual["n_epochs"] == 16
    assert actual["trace"] == expected["trace"]
    np.testing.assert_array_equal(actual["filter"].P, expected["filter"].P)
    assert mixed.identical(original)


@pytest.mark.parametrize("relativity", [False, True])
def test_signal_blocks_match_epoch_updates_with_code_and_phase_outages(monkeypatch, relativity):
    from rinexpy import ppp
    from rinexpy.ssr import SSRCorrections

    obs, sp3, clk, _ = _synth_session(n_epochs=25)
    obs["C1C"].values[[7, 10], :] = np.nan  # phase-only updates
    obs["L2W"].values[5:12, 1] = np.nan  # loss across two block boundaries
    obs["L1C"].values[18, :] = 0
    original = obs.copy(deep=True)
    options = {"apply_light_time": True, "apply_relativity": relativity}
    # An empty corrections provider preserves the products, while still
    # requiring the per-epoch calculation of code bias and flight time.
    control = ppp_solve(obs, sp3, clk, ssr=SSRCorrections(), **options)
    monkeypatch.setattr(ppp, "_PRODUCT_BLOCK", 3)
    actual = ppp_solve(obs, sp3, clk, **options)
    assert actual["n_epochs"] == 25
    assert actual["trace"] == control["trace"]
    np.testing.assert_array_equal(actual["filter"].P, control["filter"].P)
    assert obs.identical(original)


def test_ppp_clock_gap_and_epoch_cap():
    obs, sp3, clk, _ = _synth_session(n_epochs=10)
    clk = clk.sel(time=[obs.time.values[0], obs.time.values[7]])
    result = ppp_solve(obs, sp3, clk, max_clock_gap=60)
    assert result["n_epochs"] == 2
    assert ppp_solve(obs, sp3, clk, max_epochs=4)["n_epochs"] == 4
    with pytest.raises(ValueError, match="chronological"):
        ppp_solve(obs.isel(time=[3, 1]), sp3, clk)


@pytest.mark.parametrize("extra", [True, False])
def test_precise_observation_labels_and_prediction_steps_through_gaps(monkeypatch, extra):
    from rinexpy.kalman import StaticPPPFilter

    obs, sp3, clk, _ = _synth_session(n_epochs=8)
    shift = np.timedelta64(123456789, "ns")
    obs, sp3, clk = (ds.assign_coords(time=ds.time + shift) for ds in (obs, sp3, clk))
    if extra:
        # Two distinct observation tags share one nanosecond label.
        obs = obs.isel(time=[0, 0, 1, 2, 3, 4, 5, 6, 7]).copy(deep=True)
        ps = np.array([100, 101, 200, 100, 123, 987, 300, 50, 700], dtype=np.uint16)
        obs = obs.assign_coords(time_residual_ps=("time", ps))
    else:
        ps = np.zeros(8, dtype=np.uint16)
    for var in obs.data_vars:
        obs[var].values[4] = np.nan
    steps = []
    predict = StaticPPPFilter.predict

    def record_step(self, dt):
        steps.append(dt)
        predict(self, dt)

    monkeypatch.setattr(StaticPPPFilter, "predict", record_step)
    trace = ppp_solve(obs, sp3, clk)["trace"]
    indices = [k for k in range(len(ps)) if k != 4]
    assert [row["observation_index"] for row in trace] == indices
    exact = []
    for k, row in zip(indices, trace, strict=True):
        label = np.datetime64(row["epoch"], "ns")
        observed = int(label.astype("i8")) * 1000 + row["epoch_residual_ps"]
        exact.append(int(obs.time.values[k].astype("i8")) * 1000 + int(ps[k]))
        assert observed == exact[-1]
    assert steps == [0.0, *((b - a) / 1e12 for a, b in pairwise(exact))]
    if extra:
        assert steps[1] == 1e-12


def test_ambiguities_reset_on_gaps_receiver_events_and_loss_of_lock():
    obs, sp3, clk, _ = _synth_session(n_epochs=12)
    for name in ("L1C", "L2W"):
        obs[name + "lli"] = (("time", "sv"), np.zeros_like(obs[name].values))
    obs["L2Wlli"].values[1, :] = 5  # loss of lock plus another flag
    obs["L1Clli"].values[2, :] = 4  # no loss of lock
    obs["L1C"].values[3, :] = np.nan
    obs.coords["epoch_flag"] = ("time", [0] * 6 + [1] + [0] * 5)
    trace = ppp_solve(obs, sp3, clk)["trace"]
    assert trace[1]["ambiguity_resets"]
    assert not trace[2]["ambiguity_resets"]
    assert trace[3]["ambiguity_resets"]
    assert trace[6]["ambiguity_resets"]
    short = obs.isel(time=[0, 7, 8, 9])
    assert ppp_solve(short, sp3, clk, max_phase_gap=60)["trace"][1]["ambiguity_resets"]
    with pytest.raises(ValueError, match="max_phase_gap"):
        ppp_solve(obs, sp3, clk, max_phase_gap=-1)


def test_reset_absorbs_persistent_integer_phase_jump():
    obs, sp3, clk, _ = _synth_session(n_epochs=16)
    flags = np.zeros_like(obs["L1C"].values)
    flags[8] = 1
    obs["L1Clli"] = (("time", "sv"), flags)
    clean = ppp_solve(obs, sp3, clk)["position"]
    obs["L1C"].values[8:] += np.arange(obs.sizes["sv"]) * 100
    shifted = ppp_solve(obs, sp3, clk)["position"]
    np.testing.assert_allclose(shifted, clean, rtol=0, atol=1e-5)


def test_batched_flight_time_agrees_with_per_satellite_interpolation():
    import rinexpy as rp
    from rinexpy.kalman import StaticPPPFilter
    from rinexpy.positioning import apply_light_time_and_earth_rotation
    from rinexpy.ppp import _aligned_products

    sp3 = rp.load_sp3("tests/data/igs19362.sp3c")
    rx = (2919786.448, -5383745.178, 1774604.734)
    svs = ["G01", "G03", "G07"]
    times = sp3.time.values[[0, 30, 56, -1]].astype("datetime64[ns]")
    times[2] += np.timedelta64(141, "s")
    receiver = StaticPPPFilter(len(svs), rx)
    for k, _, positions, _ in _aligned_products(
        sp3,
        None,
        times,
        svs,
        1000,
        None,
        None,
        None,
        receiver=receiver,
        light_time=True,
        relativity=False,
    ):
        expected = [apply_light_time_and_earth_rotation(sp3, times[k], rx, label) for label in svs]
        np.testing.assert_allclose(positions, expected, rtol=0, atol=0.001)


def test_flight_time_and_eccentricity_for_a_radial_orbit():
    from rinexpy.ppp import _transmit_positions

    # Closed-form flight time on the spin axis, zero acceleration.
    c = 299_792_458
    rx = np.array([0, 0, 6_350_000])
    r, speed = 26_000_000, 100.0
    xyz = np.array([[0.0, 0.0, r]])
    velocity = np.array([[0.0, 0.0, speed]])
    corrected, rel = _transmit_positions(rx, xyz, velocity, np.zeros_like(xyz))
    expected_z = r - speed * (r - rx[2]) / (c + speed)
    assert corrected[0, 2] == pytest.approx(expected_z, abs=1e-7)
    assert rel[0] == pytest.approx(-2 * expected_z * speed / c**2, rel=1e-12, abs=0)


@pytest.mark.parametrize("code", ["C1C", "C2W", "L1C", "L2W"])
def test_zero_placeholder_is_equivalent_to_a_missing_observation(code):
    obs, sp3, clk, _ = _synth_session(n_epochs=20)
    obs[code].values[5, 4] = np.nan
    expected = ppp_solve(obs, sp3, clk)
    obs[code].values[5, 4] = 0
    actual = ppp_solve(obs, sp3, clk)
    assert actual["trace"] == expected["trace"]
    assert obs[code].values[5, 4] == 0


def test_half_cycle_flags_exclude_only_the_affected_phase():
    obs, sp3, clk, _ = _synth_session(n_epochs=20)
    lli = np.zeros_like(obs["L2W"].values)
    lli[3, :] = 2
    obs["L2Wlli"] = (("time", "sv"), lli)
    obs["L2W"].values[3] += 0.5
    actual = ppp_solve(obs, sp3, clk)
    obs["L2W"].values[3] = np.nan
    expected = ppp_solve(obs.drop_vars("L2Wlli"), sp3, clk)
    assert actual["trace"] == expected["trace"]
    assert actual["trace"][3]["ambiguity_resets"]


@pytest.mark.parametrize("prior", [None, [0, 0, 0]])
def test_missing_header_position_starts_from_dual_code(prior):
    obs, sp3, clk, truth = _synth_session()
    obs.attrs.clear()
    # The first epoch has too few code observations to initialize.
    obs["C1C"].values[0, 2:] = np.nan
    result = ppp_solve(obs, sp3, clk, initial_position_ecef=prior, elevation_mask_deg=5)
    assert np.linalg.norm(result["position"] - truth) < 0.1
    with pytest.raises(ValueError, match="four independent"):
        ppp_solve(obs.isel(sv=slice(0, 3)), sp3, clk)
    with pytest.raises(ValueError, match="three finite"):
        ppp_solve(obs, sp3, clk, initial_position_ecef=(0, 1, np.nan))


def test_ppp_selects_each_gps_signal_pair_and_its_own_lock_flags():
    obs, sp3, clk, _ = _synth_session(n_epochs=24)
    reference = ppp_solve(obs, sp3, clk)
    # Half the receiver channels track L2C long code rather than P(Y).
    for first, second in (("C2W", "C2L"), ("L2W", "L2L")):
        obs[second] = obs[first].copy(deep=True)
        obs[first].values[:, 1::2] = np.nan
        obs[second].values[:, ::2] = np.nan
    actual = ppp_solve(obs, sp3, clk)
    assert actual["obs_codes_by_sv"]["G01"] == ("C1C", "C2W", "L1C", "L2W")
    assert actual["obs_codes_by_sv"]["G02"] == ("C1C", "C2L", "L1C", "L2L")
    assert actual["trace"] == reference["trace"]
    forced = ppp_solve(obs, sp3, clk, obs_codes=("C1C", "C2W", "L1C", "L2W"))
    assert forced["trace"][0]["n_used"] < actual["trace"][0]["n_used"]
    lli = np.zeros_like(obs.L2L.values)
    lli[4] = 1
    obs["L2Llli"] = (("time", "sv"), lli)
    # Include every synthetic satellite to isolate the lock-flag selection.
    groups = ppp_solve(obs, sp3, clk, elevation_mask_deg=-90)["trace"][4]["ambiguity_resets"]
    assert groups == obs.sv.values[1::2].tolist()


def test_ppp_does_not_pick_empty_first_choice_or_use_undeclared_flags():
    obs, sp3, clk, _ = _synth_session(n_epochs=12)
    reference = ppp_solve(obs, sp3, clk)
    obs["L2X"] = obs["L2W"].copy()
    obs["C2X"] = obs["C2W"].copy()
    obs["L2W"].values[:] = np.nan
    obs["L2Wlli"] = (("time", "sv"), np.full_like(obs.L1C.values, 2))
    result = ppp_solve(obs, sp3, clk)
    assert result["obs_codes"] == ("C1C", "C2X", "L1C", "L2X")
    assert result["trace"] == reference["trace"]
    with pytest.raises(ValueError, match="obs_codes"):
        ppp_solve(obs, sp3, clk, obs_codes=("C1C", "C2X", "L1C", "L5Z"))


def test_ppp_rinex2_pair_and_wavelength_flag_transitions():
    obs, sp3, clk, _ = _synth_session(n_epochs=12)
    reference = ppp_solve(obs, sp3, clk)
    old = obs.rename({"C1C": "C1", "C2W": "P2", "L1C": "L1", "L2W": "L2"})
    old.attrs["version"] = 2.11
    actual = ppp_solve(old, sp3, clk)
    assert actual["trace"] == reference["trace"]
    assert actual["obs_codes"] == ("C1", "P2", "L1", "L2")
    lli = np.zeros_like(old.L2.values)
    lli[2:5, :] = 2
    old["L2lli"] = (("time", "sv"), lli)
    trace = ppp_solve(old, sp3, clk)["trace"]
    assert [i for i, row in enumerate(trace) if row["ambiguity_resets"]] == [2, 5]


def test_ppp_bias_keys_follow_each_selected_code():
    obs, sp3, clk, _ = _synth_session(n_epochs=8)
    reference = ppp_solve(obs, sp3, clk)
    for first, second in (("C2W", "C2L"), ("L2W", "L2L")):
        obs[second] = obs[first].copy()
        obs[first].values[:, 1] = np.nan
        obs[second].values[:, [j for j in range(obs.sizes["sv"]) if j != 1]] = np.nan
    obs["C2L"].values[:, 1] += 30.0
    from rinexpy.ssr import SSRCorrections

    ssr = SSRCorrections()
    seen = set()

    def correction(sv, code):
        seen.add((sv, code))
        return 30.0 if (sv, code) == ("G02", "C2L") else 0.0

    ssr.code_bias_m = correction
    result = ppp_solve(obs, sp3, clk, ssr=ssr)
    assert ("G02", "C2L") in seen
    assert ("G02", "C2W") not in seen
    np.testing.assert_allclose(result["position"], reference["position"], rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    "codes",
    [
        ("C1C", "C5Q", "L1C", "L5Q"),
        ("C2W", "C1C", "L1C", "L2W"),
        ("C1C", "C2W", "L1Clli", "L2W"),
        ("C1C", "C2W", "C1C", "L2W"),
        ("C1C", "C2W", "L1C", "D2W"),
    ],
)
def test_forced_signal_order_and_carrier_frequencies(codes):
    obs, sp3, clk, _ = _synth_session(n_epochs=24)
    obs["C5Q"] = obs.C2W
    obs["L5Q"] = obs.L2W * (1176.45 / 1227.6)
    obs["L1Clli"] = obs.L1C.copy()
    obs["D2W"] = obs.L2W.copy()
    with pytest.raises(ValueError, match="obs_codes"):
        ppp_solve(obs, sp3, clk, obs_codes=codes)


def test_custom_names_and_system_metadata_on_explicit_signals():
    obs, sp3, clk, _ = _synth_session(n_epochs=24)
    original = ppp_solve(obs, sp3, clk)
    aliases = ("pseudorange_a", "pseudorange_b", "carrier_a", "carrier_b")
    renamed = obs.rename(dict(zip(original["obs_codes"], aliases, strict=True)))
    assert ppp_solve(renamed, sp3, clk, obs_codes=aliases)["trace"] == original["trace"]
    renamed["carrier_b"].attrs["systems"] = "E"
    with pytest.raises(ValueError, match="not declared for GPS"):
        ppp_solve(renamed, sp3, clk, obs_codes=aliases)


@pytest.mark.parametrize("keep", ["code", "phase"])
def test_partial_coverage_still_uses_the_right_satellite_channel(keep):
    obs, sp3, clk, _ = _synth_session(n_epochs=24)
    for code in ("L2W",) if keep == "code" else ("C2W",):
        obs[code].values[:, 1] = np.nan
    reference = ppp_solve(obs, sp3, clk, elevation_mask_deg=-90)
    for original, new in (("C2W", "C2L"), ("L2W", "L2L")):
        obs[new] = obs[original].copy()
        obs[original].values[:, 1] = np.nan
        obs[new].values[:, np.arange(obs.sizes["sv"]) != 1] = np.nan
    result = ppp_solve(obs, sp3, clk, elevation_mask_deg=-90)
    assert result["obs_codes_by_sv"]["G02"] == ("C1C", "C2L", "L1C", "L2L")
    assert result["trace"] == reference["trace"]
    assert result["trace"][0]["n_used"] == obs.sizes["sv"]
    obs["C2L"].values[:, 1] = np.nan
    obs["L2L"].values[:, 1] = np.nan
    absent = ppp_solve(obs, sp3, clk, elevation_mask_deg=-90)
    assert "G02" not in absent["obs_codes_by_sv"]
    assert absent["trace"][0]["n_used"] == obs.sizes["sv"] - 1


def test_externally_detected_slips_only_restart_the_affected_carrier():
    from rinexpy.qc import detect_slips

    obs, sp3, clk, _ = _synth_session(n_epochs=50, sigma_phase_m=0, sigma_code_m=0)
    original = ppp_solve(obs, sp3, clk, elevation_mask_deg=-90)
    obs["L1C"].values[14:, 2] += 45
    flags = detect_slips(obs, bands=(1, 2), adaptive=True, as_mask=True)["slips_by_sv"]
    assert flags["G03"][14]
    saved = flags["G03"].copy()
    result = ppp_solve(obs, sp3, clk, elevation_mask_deg=-90, slip_masks=flags)
    assert result["trace"][14]["ambiguity_resets"] == ["G03"]
    assert result["trace"][14]["n_used"] == obs.sizes["sv"]
    np.testing.assert_array_equal(saved, flags["G03"])
    np.testing.assert_allclose(result["position"], original["position"], rtol=0, atol=0.001)
    # The mask still describes the full input if only the first 20 epochs are processed.
    truncated = ppp_solve(obs, sp3, clk, max_epochs=20, elevation_mask_deg=-90, slip_masks=flags)
    assert truncated["trace"] == result["trace"][:20]


def test_validate_satellites_shape_type_and_labels_of_slip_masks():
    import xarray as xr

    obs, sp3, clk, _ = _synth_session(n_epochs=16)
    flags = np.zeros(16, dtype=bool)
    labeled = xr.DataArray(flags, dims="time", coords={"time": obs.time})
    expected = ppp_solve(obs, sp3, clk)
    assert ppp_solve(obs, sp3, clk, slip_masks={"G01": labeled})["trace"] == expected["trace"]
    for invalid in (
        {"G99": flags},
        {"G01": flags[:-1]},
        {"G01": flags.astype(float)},
        {"G01": labeled[::-1]},
        {"G01": labeled.assign_coords(sv="G02")},
        {"G01": labeled.assign_coords(time_residual_ps=("time", np.arange(16)))},
    ):
        with pytest.raises(ValueError, match="slip_masks"):
            ppp_solve(obs, sp3, clk, slip_masks=invalid)


@pytest.mark.parametrize("indexed", [False, True])
def test_subtract_osb_before_coarse_fix_and_observe_validity_windows(indexed):
    from datetime import datetime

    import rinexpy as rp

    obs, sp3, clk, _ = _synth_session(n_epochs=32)
    obs["C1C"].values[2, 0] = -1
    expected = ppp_solve(obs, sp3, clk, initial_position_ecef=(0, 0, 0))
    records = [
        {
            "prn": "G01",
            "station": "",
            "obs1": "C1C",
            "obs2": "",
            "value": -23.0,
            "unit": "m",
            "start": datetime(2024, 1, 1),
            "end": datetime(2024, 1, 1, 0, 5),
            "time_system": "G",
        },
        {
            "prn": "G",
            "station": "ABCD",
            "obs1": "C2W",
            "obs2": "",
            "value": 7.0,
            "unit": "m",
            "start": None,
            "end": None,
            "time_system": "G",
        },
    ]
    obs["C1C"].values[:10, 0] -= 23
    obs["C2W"].values[:] += 7
    saved = obs.copy(deep=True)
    actual = ppp_solve(
        obs,
        sp3,
        clk,
        initial_position_ecef=(0, 0, 0),
        station_id="ABCD",
        dcb_records=rp.BiasIndex(records) if indexed else records,
    )
    assert actual["trace"] == expected["trace"]
    assert saved.identical(obs)
    with pytest.raises(ValueError, match="GPS time"):
        ppp_solve(obs, sp3, clk, dcb_records=[dict(records[0], time_system="UTC")])


@pytest.mark.parametrize("i", range(3))
def test_reject_conflicting_time_scales_and_repeated_satellites(i):
    products = list(_synth_session(n_epochs=12)[:3])
    source = products[i]
    products[i] = source.assign_attrs(time_system="UTC")
    with pytest.raises(ValueError, match="GPS time"):
        ppp_solve(*products)
    products[i] = source.isel(sv=np.repeat(np.arange(source.sizes["sv"]), 2))
    with pytest.raises(ValueError, match="unique satellite"):
        ppp_solve(*products)


def test_precise_orbit_labels_determine_xyz_order():
    obs, sp3, clk, _ = _synth_session(n_epochs=20)
    expected = ppp_solve(obs, sp3, clk)
    shuffled = sp3.sel(ECEF=["y", "x", "z"]).assign_coords(ECEF=["Y", "X", "Z"])
    assert ppp_solve(obs, shuffled, clk)["trace"] == expected["trace"]
    with pytest.raises(ValueError, match="coordinates"):
        ppp_solve(obs, sp3.assign_coords(ECEF=["x", "x", "z"]), clk)


@pytest.mark.parametrize("wet", [True, False])
def test_initial_receiver_clock_shift_does_not_move_the_station(wet):
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    obs, sp3, clk, truth = _synth_session(n_epochs=20)
    reference = ppp_solve(obs, sp3, clk, initial_position_ecef=truth, estimate_zwd=wet)
    milliseconds = 1.0e-3
    common = milliseconds * 299_792_458.0
    for code in ("C1C", "C2W"):
        obs[code].values[:] += common
    obs["L1C"].values[:] += common / LAMBDA_L1
    obs["L2W"].values[:] += common / LAMBDA_L2
    shifted = ppp_solve(obs, sp3, clk, initial_position_ecef=truth, estimate_zwd=wet)
    for a, b in zip(reference["trace"], shifted["trace"], strict=True):
        np.testing.assert_allclose(a["position"], b["position"], atol=1e-5, rtol=0)
        assert b["clock_bias_s"] - a["clock_bias_s"] == pytest.approx(milliseconds, abs=1e-12)


@pytest.mark.parametrize("mask", [np.nan, 91.0, -91.0])
def test_reject_invalid_elevation_mask(mask):
    obs, sp3, clk, _ = _synth_session(n_epochs=12)
    with pytest.raises(ValueError, match="elevation_mask"):
        ppp_solve(obs, sp3, clk, elevation_mask_deg=mask)


def test_transmission_in_middle_of_one_second_orbit_stays_in_bounds():
    from rinexpy.kalman import StaticPPPFilter
    from rinexpy.ppp import _aligned_products, _transmit_positions

    _, orbit, _, rx = _synth_session(n_epochs=10)
    orbit = orbit.isel(time=slice(0, 3), sv=[0]).copy(deep=True)
    origin = np.datetime64("2024-05-01T00:00:00", "ns")
    orbit["time"] = origin + np.array([-500, 0, 500], dtype="timedelta64[ms]")
    position = np.array([[19463251.0, 11397522.0, 14589000.0]])
    velocity = np.array([[-2025.0, 635.0, 2134.0]])
    accel = np.array([[0.125, 0.125, -0.375]])
    t = np.array([-0.5, 0, 0.5])[:, None, None]
    orbit.position.values[:] = position + t * velocity + t * t * accel / 2
    times = origin + np.array([-300, 0, 300], dtype="timedelta64[ms]")
    results = list(
        _aligned_products(
            orbit,
            None,
            times,
            ["G01"],
            1,
            None,
            None,
            None,
            receiver=StaticPPPFilter(1, tuple(rx)),
            light_time=True,
            relativity=False,
        )
    )
    assert len(results) == 3
    for k, _, observed, _ in results:
        dt = (times[k] - origin) / np.timedelta64(1, "s")
        expected, _ = _transmit_positions(
            rx,
            position + dt * velocity + dt**2 * accel / 2,
            velocity + dt * accel,
            accel,
        )
        np.testing.assert_allclose(observed, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("bias_s", [0.0002781, -0.0003974, 0.001])
def test_light_time_with_receiver_bias_and_corresponding_time_tags(bias_s):
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    obs, sp3, clk, truth = _synth_session(n_epochs=60)
    # Simulate a receiver tracking linear orbits. All derivatives come
    # directly from the synthetic products. Iterate signal travel and
    # Earth rotation independently of the PPP interpolation stencil.
    c, omega = 299792458.0, 7.2921151467e-5
    velocity = np.diff(sp3.position.values[:2], axis=0)[0] / 900
    times = (obs.time.values - sp3.time.values[0]) / np.timedelta64(1, "s")
    rx_orbit = sp3.position.values[0] + times[:, None, None] * velocity
    measured = rx_orbit
    for _ in range(6):
        dt = np.linalg.norm(measured - truth, axis=-1) / c
        tx = rx_orbit - velocity * dt[..., None]
        angle = -omega * dt
        horizontal = (tx[..., 0] + 1j * tx[..., 1]) * np.exp(1j * angle)
        measured = np.stack((horizontal.real, horizontal.imag, tx[..., 2]), axis=-1)
    rho = np.linalg.norm(measured - truth, axis=-1)
    raw = rho + c * (bias_s - clk.bias.values[0])
    obs["time"] = obs.time.values + np.timedelta64(round(bias_s * 1e9), "ns")
    obs.C1C.values[:] = obs.C2W.values[:] = raw
    obs.L1C.values[:] = raw / LAMBDA_L1 + 71
    obs.L2W.values[:] = raw / LAMBDA_L2 - 543
    # Continue on phase alone through an epoch with no measured travel times.
    obs.C1C.values[30, :] = np.nan
    result = ppp_solve(
        obs,
        sp3,
        clk,
        apply_tropo=False,
        apply_light_time=True,
        apply_relativity=False,
        elevation_mask_deg=-90,
    )
    assert result["n_epochs"] == 60
    errors = np.array([row["position"] for row in result["trace"]]) - truth
    assert np.max(np.linalg.norm(errors, axis=-1)) < 0.0001
    assert result["clock_bias_s"] == pytest.approx(bias_s, abs=1e-12)


def test_travel_time_disregards_one_bad_code():
    from rinexpy.ppp import _transmit_positions

    rx = np.array([0, 0, 6378137])
    xyz = np.tile([0.0, 0.0, 26_000_000.0], (5, 1))
    velocity = np.tile([0.0, 0.0, 332.0], (5, 1))
    c, bias = 299792458.0, -0.0004
    exact_travel = (xyz[0, 2] - rx[2] - bias * 332) / (c + 332)
    delay = np.full(5, exact_travel + bias)
    delay[0] += 10e-3
    delay[1] = np.nan
    corrected, _ = _transmit_positions(
        rx, xyz, velocity, np.zeros_like(xyz), measured_delay_s=delay
    )
    np.testing.assert_allclose(corrected[:, 2], rx[2] + c * exact_travel, rtol=0, atol=1e-6)


@pytest.mark.parametrize("wet", [True, False])
def test_solid_tide_model_recovers_station_and_uses_utc(wet):
    import rinexpy as rp
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    obs, sp3, clk, truth = _synth_session(n_epochs=100)
    pristine = ppp_solve(obs, sp3, clk, estimate_zwd=wet)
    assert "solid_tide_ecef_m" not in pristine["trace"][0]
    times = obs.time.values
    # January 2024 GPST is 18 s ahead of UTC. Calculate the forward
    # displacement of the receiver, with unchanged satellite coordinates.
    shifts = rp.solid_earth_tides(truth, times - np.timedelta64(18, "s"))
    xyz = rp.interpolate_sp3(sp3, times).position.values
    correction = np.linalg.norm(xyz - (truth + shifts[:, None]), axis=-1)
    correction -= np.linalg.norm(xyz - truth, axis=-1)
    for variable, wavelength in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[variable].values[:] += correction / wavelength
    original = obs.copy(deep=True)
    adjusted = ppp_solve(obs, sp3, clk, estimate_zwd=wet, apply_solid_tides=True)
    uncorrected = ppp_solve(obs, sp3, clk, estimate_zwd=wet)
    np.testing.assert_allclose(
        [sample["solid_tide_ecef_m"] for sample in adjusted["trace"]], shifts, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(adjusted["position"], pristine["position"], atol=1e-5, rtol=0)
    assert np.linalg.norm(np.subtract(uncorrected["position"], pristine["position"])) > 0.03
    assert obs.identical(original)


@pytest.mark.parametrize("estimate_zwd", [True, False])
def test_gross_false_lock_drops_both_observables_and_resets_ambiguity(estimate_zwd):
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    obs, sp3, clk, _ = _synth_session(n_epochs=30)
    clean = obs.copy(deep=True)
    # Both code and carrier have the same large range error, as on
    # July 16, 2018 at YELL. A phase-only slip check cannot remove it.
    for key, wavelength in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[key].values[7:10, 1] += 38_000_000 / wavelength
        clean[key].values[7:10, 1] = np.nan
    saved = obs.copy(deep=True)
    actual = ppp_solve(obs, sp3, clk, estimate_zwd=estimate_zwd)
    expected = ppp_solve(clean, sp3, clk, estimate_zwd=estimate_zwd)
    assert obs.identical(saved)
    assert [row["code_outliers"] for row in actual["trace"]][6:11] == [
        [],
        ["G02"],
        ["G02"],
        ["G02"],
        [],
    ]
    assert "G02" in actual["trace"][7]["ambiguity_resets"]
    assert actual["position"] == expected["position"]


def test_initial_bad_code_and_common_receiver_clock_step():
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    obs, sp3, clk, truth = _synth_session()
    for key, wavelength in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[key].values[0, 1] += 299792.458 / wavelength
        obs[key].values[5:, :] += 299792.458 / wavelength
    out = ppp_solve(obs, sp3, clk, initial_position_ecef=(0, 0, 0))
    assert out["trace"][0]["code_outliers"] == ["G02"]
    assert all(not row["code_outliers"] for row in out["trace"][1:])
    assert np.linalg.norm(out["position"] - truth) < 0.1


def test_range_screen_can_be_changed_or_disabled():
    obs, sp3, clk, _ = _synth_session(n_epochs=5)
    obs["C1C"].values[2, 1] += 120
    for threshold, expected in ((100, ["G02"]), (None, []), (1000, [])):
        out = ppp_solve(obs, sp3, clk, max_code_residual_m=threshold)
        assert out["trace"][2]["code_outliers"] == expected
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="max_code_residual_m"):
            ppp_solve(obs, sp3, clk, max_code_residual_m=bad)


@pytest.mark.parametrize(("include_solid", "spectrum"), [(True, 11), (False, 11), (True, 342)])
def test_ocean_loading_models_station_motion_separately(include_solid, spectrum):
    from io import StringIO

    import rinexpy as rp
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    from .test_otl import SAMPLE_BLQ

    if spectrum == 342:
        pytest.importorskip("pyhardisp")
    obs, sp3, clk, truth = _synth_session(n_epochs=48)
    entry = rp.read_blq(StringIO(SAMPLE_BLQ))["OSLO"]
    clean = rp.ppp_solve(obs, sp3, clk)
    assert "ocean_tide_ecef_m" not in clean["trace"][0]
    utc = obs.time.values - np.timedelta64(18, "s")
    ocean = rp.ocean_tide_loading_ecef(entry, truth, utc, constituents=spectrum)
    solid = rp.solid_earth_tides(truth, utc)
    marker = truth + ocean
    if include_solid:
        marker += solid
    targets = rp.interpolate_sp3(sp3, obs.time.values).position.values
    delta = np.linalg.norm(targets - marker[:, None], axis=-1) - np.linalg.norm(
        targets - truth, axis=-1
    )
    for name, scale in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[name].values[:] += delta / scale

    original = obs.copy(deep=True)
    corrected = rp.ppp_solve(
        obs,
        sp3,
        clk,
        apply_solid_tides=include_solid,
        ocean_loading=entry,
        ocean_constituents=spectrum,
        max_epochs=37,
    )
    baseline = rp.ppp_solve(original, sp3, clk, apply_solid_tides=include_solid, max_epochs=37)
    expected = clean["trace"][36]["position"]
    assert len(corrected["trace"]) == 37
    np.testing.assert_allclose(corrected["position"], expected, atol=1e-5, rtol=0)
    assert np.linalg.norm(np.subtract(baseline["position"], expected)) > 1e-3
    for k, row in enumerate(corrected["trace"]):
        np.testing.assert_allclose(row["ocean_tide_ecef_m"], ocean[k], rtol=0, atol=1e-11)
        assert ("solid_tide_ecef_m" in row) == include_solid
        if include_solid:
            np.testing.assert_allclose(row["solid_tide_ecef_m"], solid[k], rtol=0, atol=1e-11)
    assert obs.identical(original)


def test_selecting_expanded_spectrum_requires_station():
    obs, sp3, clk, _ = _synth_session(n_epochs=8)
    with pytest.raises(ValueError, match="requires ocean_loading"):
        ppp_solve(obs, sp3, clk, ocean_constituents=342)


@pytest.mark.parametrize("ocean", [True, False])
def test_pole_displacements_follow_system_time_and_keep_separate_traces(ocean):
    import xarray as xr

    import rinexpy as rp
    from rinexpy.multifreq import LAMBDA_L1, LAMBDA_L2

    from .test_polar_motion import _pole_file

    obs, sp3, clk, truth = _synth_session(n_epochs=30)
    clean = ppp_solve(obs, sp3, clk)
    utc = obs.time.values - np.timedelta64(18, "s")
    eop = xr.Dataset(
        {"x": ("time", [0.4, 0.2]), "y": ("time", [0.35, 0.58])},
        coords={"time": utc[[0, -1]]},
    )
    grid = rp.load_ocean_pole_grid(_pole_file()) if ocean else None
    solid = rp.pole_tide_displacement(truth, eop, utc, convention="2018")
    marker = truth + solid
    if ocean:
        loading = rp.ocean_pole_tide_displacement(truth, eop, utc, grid=grid, convention="2018")
        marker += loading
    targets = rp.interpolate_sp3(sp3, obs.time.values).position.values
    delta = np.linalg.norm(targets - marker[:, None], axis=-1)
    delta -= np.linalg.norm(targets - truth, axis=-1)
    for key, scale in (("C1C", 1), ("C2W", 1), ("L1C", LAMBDA_L1), ("L2W", LAMBDA_L2)):
        obs[key].values[:] += delta / scale
    corrected = ppp_solve(obs, sp3, clk, pole_eop=eop, ocean_pole_grid=grid)
    np.testing.assert_allclose(corrected["position"], clean["position"], atol=1e-5, rtol=0)
    for k, row in enumerate(corrected["trace"]):
        np.testing.assert_allclose(row["pole_tide_ecef_m"], solid[k], rtol=0, atol=1e-11)
        assert ("ocean_pole_ecef_m" in row) == ocean
        if ocean:
            np.testing.assert_allclose(row["ocean_pole_ecef_m"], loading[k], rtol=0, atol=1e-11)
        assert "ocean_tide_ecef_m" not in row and "solid_tide_ecef_m" not in row

    if ocean:
        with pytest.raises(ValueError, match="requires pole_eop"):
            ppp_solve(obs, sp3, clk, ocean_pole_grid=grid)
    with pytest.raises(ValueError, match="requires Earth orientation in UTC"):
        ppp_solve(obs, sp3, clk, pole_eop=eop.assign_attrs(time_system="GPS"))
