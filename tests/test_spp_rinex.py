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


def _noiseless_gps(pair):
    """Simulate ranges with a large receiver clock offset and no atmosphere."""
    obs, nav = pair
    obs = obs.sel(sv=nav.sv.values[nav.sv.values != "G08"]).isel(time=[1])
    reference = np.array(obs.attrs["position"])
    receive = obs.time.values[0]
    receiver_clock = 0.003
    delay = np.full(obs.sizes["sv"], 0.07)
    c = 299792458.0
    for _ in range(5):
        tx = receive - np.rint((receiver_clock + delay) * 1e9).astype("timedelta64[ns]")
        state = rp.broadcast_state(nav, obs.sv.values, tx)
        distance = []
        for pos, tau in zip(state["position_m"], delay, strict=True):
            # Rotate the receiver forward to compare positions in the TX frame.
            a = 7.2921151467e-5 * tau
            rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            distance.append(np.linalg.norm(pos - rotation @ reference))
        delay = np.array(distance) / c
    obs["C1"].values[:] = c * (delay + receiver_clock - state["clock_bias_s"] + state["tgd_s"])
    return obs, nav, reference, receiver_clock


def test_spp_position_and_clock_from_synthetic_ranges_on_real_orbits(pair):
    obs, nav, truth, clock = _noiseless_gps(pair)
    fix = rp.spp_from_rinex(
        obs,
        nav,
        initial_guess=(0.0, 0.0, 0.0),
        apply_tropo=False,
        apply_klobuchar=False,
        elevation_mask_deg=0,
    )
    assert fix.status.item() == "ok" and fix.n_used.item() == 6
    np.testing.assert_allclose(fix.position.values[0], truth, rtol=0, atol=0.001)
    assert fix.clock_bias_s.item() == pytest.approx(clock, abs=1e-11)
    assert abs(fix.residual_m).max() < 1e-3
    assert fix.PDOP.item() > 0


def test_rinex_spp_raim_preserves_original_labels_and_rejects_millisecond_blunder(pair):
    obs, nav, truth, _ = _noiseless_gps(pair)
    obs["C1"].loc[{"sv": "G03"}] += 299792.458
    options = {
        "elevation_mask_deg": 0,
        "apply_tropo": False,
        "apply_klobuchar": False,
        "raim": True,
    }
    failed = rp.spp_from_rinex(obs, nav, **options, max_exclusions=0)
    assert failed.status.item() == "raim_failed"
    assert failed.position.isnull().all() and not failed.excluded.any()
    good = rp.spp_from_rinex(obs, nav, **options)
    assert good.status.item() == "ok"
    assert good.excluded.sum().item() == 1 and good.excluded.sel(sv="G03").item()
    assert good.residual_m.sel(sv="G03").isnull()
    assert good.n_used.item() == 5
    np.testing.assert_allclose(good.position.values[0], truth, rtol=0, atol=0.001)


def test_rinex_spp_dataset_and_file_inputs_include_all_epochs(pair):
    obs, nav = pair
    path = fixture("14601736.18o")
    nav_path = fixture("14601736.18n")
    full = rp.spp_from_rinex(path, nav_path)
    assert full.equals(rp.spp_from_rinex(obs, nav))
    assert full.attrs["klobuchar"] == full.attrs["saastamoinen"] == 1
    assert full.sizes["time"] == 3
    assert np.all(full.status.values == "ok")
    assert full.isel(time=[2]).equals(rp.spp_from_rinex(path, nav_path, epoch=-1))
    assert np.linalg.norm(full.position.values[0] - obs.attrs["position"]) < 4.0
    dual = rp.spp_from_rinex(path, nav_path, dual_frequency=True)
    assert dual.attrs["klobuchar"] == 0 and dual.attrs["combination"] == "L1/L2"
    with pytest.raises(IndexError, match="epoch"):
        rp.spp_from_rinex(obs, nav, epoch=3)


def test_spp_unavailable_data_and_missing_models(pair):
    obs, nav = pair
    obs["C1"].values[1] = np.nan
    ds = rp.spp_from_rinex(obs, nav)
    assert ds.status.values.tolist() == ["ok", "insufficient_satellites", "ok"]
    assert ds.position.isel(time=1).isnull().all() and not ds.used.isel(time=1).any()
    nav.attrs.clear()
    assert rp.spp_from_rinex(obs, nav).attrs["klobuchar"] == 0
    for options in (
        {"apply_klobuchar": True},
        {"dual_frequency": True, "apply_klobuchar": True},
        {"elevation_mask_deg": np.nan},
        {"raim": True, "max_exclusions": -1},
    ):
        with pytest.raises(ValueError):
            rp.spp_from_rinex(obs, nav, **options)


def test_fixed_receiver_geometry_in_reception_frame(pair):
    obs, nav = pair
    obs.coords["time_residual_ps"] = ("time", [10, 222, 666])
    station = np.array(obs.attrs["position"])
    raw = rp.gps_transmit_states(obs, nav)
    data = rp.gps_transmit_states(obs, nav, receiver_ecef_m=station)
    xr_pos = data.reception_frame_position
    assert data.position.identical(raw.position)
    assert data.elevation_deg.dims == ("time", "sv")
    assert data.elevation_deg.time_residual_ps.identical(obs.time_residual_ps)
    assert data.azimuth_deg.isnull().equals(~raw.valid)
    assert data.geometric_range_m.isnull().equals(~raw.valid)
    assert (xr_pos.isnull().all("ECEF") == ~raw.valid).all()
    for i, j in zip(*np.where(raw.valid)):
        point = raw.position.values[i, j]
        corrected = point
        # Independently iterate the Earth rotation matrix to convergence.
        for _ in range(5):
            a = 7.2921151467e-5 * np.linalg.norm(station - corrected) / 299792458.0
            c, s = np.cos(a), np.sin(a)
            corrected = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ point
        np.testing.assert_allclose(xr_pos.values[i, j], corrected, rtol=0, atol=1e-8)
        enu = rp.geodesy.ecef_to_enu(corrected, station)
        el = np.rad2deg(np.arcsin(enu[2] / np.linalg.norm(enu)))
        az = np.rad2deg(np.arctan2(*enu[:2])) % 360
        assert data.elevation_deg.values[i, j] == pytest.approx(el, abs=1e-9)
        assert data.azimuth_deg.values[i, j] == pytest.approx(az, abs=2e-8)
        assert data.geometric_range_m.values[i, j] == pytest.approx(np.linalg.norm(enu), abs=3e-8)


@pytest.mark.parametrize("bad", [[0, 0, 0], [1.0, np.nan, 2.0], [1.0], [[1, 2, 3]]])
def test_invalid_geometry_receiver(pair, bad):
    with pytest.raises(ValueError, match="receiver_ecef_m"):
        rp.gps_transmit_states(*pair, receiver_ecef_m=bad)


def test_klobuchar_on_masked_satellites(pair):
    # Reference from the scalar two-stage solve with each visible link's
    # ionospheric correction evaluated independently by RTKLIB explorer
    # c89aadd88 ionmodel(). This checks the angle and range indexing as
    # the set of usable satellites changes across epochs.
    result = rp.spp_from_rinex(*pair, elevation_mask_deg=18, apply_tropo=False)
    np.testing.assert_array_equal(result.n_used, [4, 5, 5])
    expected = [
        [-4647153.83012714, 2562201.184502918, -3526633.010384491],
        [-4647154.960752009, 2562202.6952979295, -3526632.679154024],
        [-4647184.710298685, 2562229.1915786974, -3526642.8375272285],
    ]
    np.testing.assert_allclose(result.position, expected, rtol=0, atol=2e-6)
    clocks = [-6.504536003117269e-5, -7.570782656384089e-5, -8.624928561020585e-5]
    np.testing.assert_allclose(result.clock_bias_s, clocks, rtol=0, atol=1e-14)


@pytest.mark.parametrize("raim", [False, True])
def test_coarse_visibility_and_final_dop_use_their_own_frames(pair, raim):
    from rinexpy.geodesy import azimuth_elevation, dop
    from rinexpy.positioning import spp_solve
    from rinexpy.spp import _receive_frame

    obs, nav = pair
    # A moderate code error leaves the preliminary geometry usable and
    # exercises a distinct final frame after RAIM excludes the bad link.
    obs.C1.loc[{"sv": "G03"}] += 180.0
    fix = rp.spp_from_rinex(obs, nav, raim=raim)
    raw = rp.gps_transmit_states(obs, nav)
    assert (fix.status.values == "ok").any()
    if raim:
        assert fix.excluded.values.any()
    for k in np.flatnonzero(fix.status.values == "ok"):
        idx = np.flatnonzero(raw.valid.values[k])
        sv = raw.position.values[k, idx]
        pr = raw.corrected_range_m.values[k, idx]
        coarse = spp_solve(sv, pr, initial_guess=tuple(obs.attrs["position"]))["position"]
        rotated = _receive_frame(sv, np.asarray(coarse))
        az, el = azimuth_elevation(coarse, rotated)
        np.testing.assert_allclose(fix.azimuth_deg.values[k, idx], az, rtol=0, atol=1e-12)
        np.testing.assert_allclose(fix.elevation_deg.values[k, idx], el, rtol=0, atol=1e-12)
        expected = dop(rotated[fix.used.values[k, idx]], fix.position.values[k])
        for name, value in expected.items():
            assert fix[name].values[k] == pytest.approx(value, abs=1e-12)
