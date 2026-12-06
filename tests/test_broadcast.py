"""GPS broadcast selection and positions at arbitrary GPST transmit times."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from rinexpy.broadcast import BroadcastEphemeris, broadcast_state
from rinexpy.nav2 import rinexnav2
from rinexpy.nav3 import rinexnav3

from .conftest import fixture

_EPOCH = np.datetime64("2018-07-29T00:00:00", "ns")  # Sunday of GPS week 2012


def _two_broadcasts() -> xr.Dataset:
    """Keep physical orbital elements, with controlled reference and transmission times."""
    nav = rinexnav2(fixture("demo.10n"), records=True).isel(record=[1, 1])
    nav = nav.assign_coords(time=("record", _EPOCH + np.array([0, 7200], dtype="timedelta64[s]")))
    nav.GPSWeek.values[:] = 2012
    nav.Toe.values[:] = [0, 7200]
    nav.TransTime.values[:] = [-120, 3900]
    nav.TGD.values[:] = [1e-9, 2e-9]
    return nav


@pytest.mark.parametrize("records", [True, False])
def test_rtklib_positions_and_relativistic_clocks(records):
    """RTKLIB 71db0ffa eph2pos evaluated at Toc + 423.125 s for both PRNs."""
    nav = rinexnav2(fixture("demo.10n"), records=records)
    result = broadcast_state(nav, ["G06", "G13"], "1999-09-02T19:07:03.125")
    assert result["valid"].all()
    expected = [
        [-4890435.000779795, -25482329.66251045, 5119334.113148427],
        [-14323049.8000106, -17767166.85507792, 13682518.46138397],
    ]
    np.testing.assert_allclose(result["position_m"], expected, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        result["clock_bias_s"], [-0.000839718960365102, 0.0004900257981649802], rtol=0, atol=1e-15
    )
    # G06's Toe is 4096 s before Toc.
    np.testing.assert_array_equal(result["age_s"], [4519.125, 423.125])
    np.testing.assert_array_equal(result["tgd_s"], [0, 0])


def test_scalar_and_transmit_time_per_satellite():
    nav = rinexnav2(fixture("demo.10n"))
    eph = BroadcastEphemeris(nav)
    query = datetime(1999, 9, 2, 19, 0, 0)
    scalar = eph.state("G13", query)
    assert scalar["position_m"].shape == (3,)
    assert scalar["valid"].shape == ()
    assert scalar["valid"].item()
    times = np.array(["1999-09-02T19:07:03.125", "1999-09-02T19:00:00"], dtype="datetime64[ns]")
    vector = eph.state(["G06", "G13"], times)
    assert vector["position_m"].shape == (2, 3)
    np.testing.assert_array_equal(vector["position_m"][1], scalar["position_m"])
    np.testing.assert_allclose(
        vector["clock_bias_s"], [-0.000839718960365102, 0.0004900246545031111], rtol=0, atol=1e-15
    )


def test_nearest_and_available_have_distinct_information_sets():
    nav = _two_broadcasts().isel(record=[1, 0])  # unsorted
    eph = BroadcastEphemeris(nav)
    time = _EPOCH + np.array([-121, -120, 3600, 3700, 3900], dtype="timedelta64[s]")
    nearest = eph.state("G13", time)
    available = eph.state("G13", time, selection="available")
    np.testing.assert_array_equal(nearest["tgd_s"], [1e-9, 1e-9, 1e-9, 2e-9, 2e-9])
    np.testing.assert_array_equal(available["tgd_s"], [np.nan, 1e-9, 1e-9, 1e-9, 2e-9])
    np.testing.assert_array_equal(available["age_s"], [np.nan, 120, 3600, 3700, 3300])
    np.testing.assert_array_equal(available["valid"], [False, True, True, True, True])


def test_available_accepts_transmission_in_the_following_week():
    nav = _two_broadcasts().isel(record=[0])
    nav.GPSWeek.values[:] = 2011
    nav.Toe.values[:] = 604780
    nav.TransTime.values[:] = 604805
    times = _EPOCH + np.array([4, 5, 6], dtype="timedelta64[s]")
    state = broadcast_state(nav, "G13", times, selection="available")
    np.testing.assert_array_equal(state["age_s"], [np.nan, 25, 26])
    np.testing.assert_array_equal(state["valid"], [False, True, True])


def test_unknown_transmission_never_becomes_available():
    nav = _two_broadcasts()
    nav.TransTime.values[:] = [np.nan, 999999999.999]
    eph = BroadcastEphemeris(nav)
    assert eph.state("G13", _EPOCH)["valid"]
    assert not eph.state("G13", _EPOCH, selection="available")["valid"]


def test_real_unsorted_gps_data():
    nav = rinexnav2(fixture("ab422100.18n"))
    eph = BroadcastEphemeris(nav)
    # The 04:00 broadcast arrives before the 03:59:44 update.
    t = ["2018-07-29T02:37:35", "2018-07-29T02:37:36"]
    available = eph.state("G20", t, selection="available")
    np.testing.assert_array_equal(available["age_s"], [4945, 4928])
    np.testing.assert_array_equal(eph.state("G20", t)["age_s"], [2255, 2256])


def test_health_filter_duplicate_suffixes_and_snapshot():
    nav = rinexnav2(fixture("demo.10n")).sel(sv=["G13", "G13"])
    nav = nav.assign_coords(sv=["G13", "G13_1"])
    nav.health.values[0] = [1, 0]
    nav.TGD.values[0] = [1e-9, 2e-9]
    eph = BroadcastEphemeris(nav)
    nav.TGD.values[:] = 0  # Later edits must not change a cached model.
    t = nav.time.values[0]
    assert eph.state("G13", t)["tgd_s"] == 2e-9
    assert eph.state("G13", t, healthy_only=False)["tgd_s"] == 1e-9
    unknown = nav.drop_vars(["health", "TGD"])
    state = broadcast_state(unknown, "G13", t)
    assert not state["valid"]
    state = broadcast_state(unknown, "G13", t, healthy_only=False)
    assert state["valid"]
    assert np.isnan(state["tgd_s"])


def test_maximum_age_is_inclusive_and_does_not_repeat_next_week():
    old = _two_broadcasts().isel(record=0)
    times = _EPOCH + np.array([7_200_000_000_000, 7_200_000_000_001], dtype="timedelta64[ns]")
    state = broadcast_state(old, "G13", times)
    np.testing.assert_array_equal(state["valid"], [True, False])
    assert not broadcast_state(old, "G13", _EPOCH + np.timedelta64(7, "D"))["valid"]
    assert broadcast_state(old, "G13", _EPOCH, max_age_s=0)["valid"]


def test_mixed_grid_and_record_layouts_skip_unavailable_satellites():
    path = fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz")
    labels = ["C06", "G02", "G99", "G02X", "R01"]
    times = np.array(["2018-07-28T22:00", "2018-07-28T22:10", "NaT"], dtype="datetime64[m]")[
        :, None
    ]
    dense = broadcast_state(rinexnav3(path), labels, times)
    compact = broadcast_state(rinexnav3(path, records=True), labels, times)
    for key in dense:
        np.testing.assert_array_equal(dense[key], compact[key])
    assert dense["position_m"].shape == (3, 5, 3)
    assert dense["age_s"].shape == (3, 5)
    assert dense["valid"].sum() == 2
    assert dense["valid"][:2, 1].all()
    for name in ("clock_bias_s", "tgd_s", "age_s", "position_m"):
        assert np.isnan(dense[name][~dense["valid"]]).all()


def test_empty_or_malformed_inputs():
    nav = rinexnav2(fixture("p1462100.18g"))
    eph = BroadcastEphemeris(nav)
    assert not eph.state("G01", _EPOCH)["valid"]
    assert eph.state([], _EPOCH)["position_m"].shape == (0, 3)
    assert eph.state("G01", [])["valid"].shape == (0,)
    for value in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="max_age_s"):
            eph.state("G01", _EPOCH, max_age_s=value)
    with pytest.raises(ValueError, match="selection"):
        eph.state("G01", _EPOCH, selection="past")
    with pytest.raises(TypeError, match="time"):
        eph.state("G01", 12345)


@pytest.mark.parametrize("policy", ["nearest", "available"])
@pytest.mark.parametrize("years_apart", [False, True])
def test_index_matches_exhaustive_scan_including_multi_decade_archive(policy, years_apart):
    nav = rinexnav2(fixture("brdc2800.15n"), records=True)
    if years_apart:
        # A second archive 20 years later puts the product of satellite
        # count and time span outside the range of a signed 64-bit key.
        later = nav.copy(deep=True)
        later.GPSWeek.values[:] += 1040
        later = later.assign_coords(time=later.time + np.timedelta64(1040 * 7, "D"))
        nav = xr.concat([nav, later], dim="record")

    # Keep an unambiguous marker for the exact source row through selection.
    nav.TGD.values[:] = np.arange(nav.sizes["record"])
    rng = np.random.default_rng(1024)
    reference = np.datetime64("1980-01-06", "ns") + (
        nav.GPSWeek.values * 604800 + nav.Toe.values
    ).astype("timedelta64[s]")
    sent = reference + (nav.TransTime.values - nav.Toe.values).astype("timedelta64[s]")
    epochs = reference[rng.integers(0, reference.size, 200)]
    epochs += rng.integers(-10800, 10800, epochs.size).astype("timedelta64[s]")
    labels = rng.choice(np.append(nav.sv.values, ["G00", "G99"]), epochs.size)
    markers = np.full(epochs.size, np.nan)
    healthy = nav.health.values == 0
    for i, (sv, epoch) in enumerate(zip(labels, epochs, strict=True)):
        candidates = np.flatnonzero((nav.sv.values == sv) & healthy)
        if policy == "available":
            candidates = candidates[sent[candidates] <= epoch]
        if not candidates.size:
            continue
        if policy == "available":
            chosen = candidates[sent[candidates].argmax()]
        else:
            chosen = min(candidates, key=lambda j: (abs(reference[j] - epoch), reference[j]))
        if abs(reference[chosen] - epoch) <= np.timedelta64(7200, "s"):
            markers[i] = chosen
    state = broadcast_state(nav, labels, epochs, selection=policy)
    np.testing.assert_array_equal(state["tgd_s"], markers)


def _civil(message: str) -> xr.Dataset:
    # Use the G13 elements at their shared Toe/Toc, plus nonzero rates and
    # signal corrections sampled from DLR day 100/2024 GPS CNAV fields.
    nav = rinexnav2(fixture("demo.10n"), records=True).isel(record=[1])
    nav = nav.drop_vars(["GPSWeek", "Toe"]).assign_coords(message_type=("record", [message]))
    nav["ADot"] = "record", [0.0028395652771]
    nav["DeltaNDot"] = "record", [-3.394132032125e-14]
    nav["TGD"] = "record", [5.122274160385e-9]
    nav["ISC_L1CA"] = "record", [-2.619344741106e-10]
    nav["Top"] = "record", [140400]
    nav["WnOp"] = "record", [1024]
    return nav


@pytest.mark.parametrize("message", ["CNAV", "CNV2"])
def test_civil_message_derivatives_and_separate_l1ca_bias(message):
    nav = _civil(message)
    t = nav.time.values[0] + np.timedelta64(1800250, "ms")
    result = broadcast_state(nav, "G13", t, message_type=message, selection="available")
    assert result["valid"]
    assert result["age_s"] == 1800.25
    # Independent 50-digit solution of IS-GPS-200N Table 30-II using
    # a complex orbital plane and a scalar root solve for eccentric anomaly.
    np.testing.assert_allclose(
        result["position_m"],
        [-11828081.851303607, -16826379.245281704, 16882693.000365626],
        rtol=0.0,
        atol=1e-5,
    )
    assert result["clock_bias_s"] == pytest.approx(0.0004900295328094887, abs=1e-15)
    assert result["tgd_s"] == 5.122274160385e-9
    assert result["isc_l1ca_s"] == -2.619344741106e-10
    assert not broadcast_state(nav, "G13", t)["valid"]


@pytest.mark.parametrize(
    ("message", "health", "flags", "valid"),
    [
        ("CNAV", 1, np.nan, True),  # L5 unavailable, L1 usable.
        ("CNAV", 3, 1, True),
        ("CNAV", 4, 0, False),
        ("CNAV", np.nan, 0, False),
        ("CNAV", 0, 4, False),  # Alert
        ("CNV2", 1, np.nan, False),  # L1C health is a single bit.
        ("CNV2", 0, np.nan, True),
    ],
)
def test_civil_health_and_alert_bits(message, health, flags, valid):
    nav = _civil(message)
    nav.health.values[:] = health
    nav["CNAVFlags"] = "record", [flags]
    eph = BroadcastEphemeris(nav, message_type=message)
    t = nav.time.values[0]
    assert eph.state("G13", t)["valid"].item() == valid
    assert eph.state("G13", t, healthy_only=False)["valid"]


@pytest.mark.parametrize(
    ("bands", "allowed"),
    [
        ("L1", [0, 1, 2, 3]),
        ("L2", [0, 1, 4, 5]),
        ("L5", [0, 2, 4, 6]),
        (("L1", "L2"), [0, 1]),
        (("L2", "L5"), [0, 4]),
        (("L5", "L1"), [0, 2]),
        (["L2", "L1", "L5"], [0]),
    ],
)
def test_select_cnav_carrier_health(bands, allowed):
    # RINEX 4.02 Table A10. The health field contains three bits.
    health = [*range(8), -1, 8, 0.5, np.nan, 0]
    labels = [f"G{i + 1:02d}" for i in range(len(health))]
    nav = _civil("CNAV").isel(record=[0] * len(health)).assign_coords(sv=("record", labels))
    nav["health"] = "record", health
    nav["CNAVFlags"] = "record", [0] * (len(health) - 1) + [4]  # final row has an alert
    t = nav.time.values[0]
    result = broadcast_state(nav, labels, t, message_type="CNAV", cnav_health_bands=bands)
    np.testing.assert_array_equal(np.flatnonzero(result["valid"]), allowed)
    eph = BroadcastEphemeris(nav, message_type="CNAV", cnav_health_bands=bands)
    assert eph.state(labels, t, healthy_only=False)["valid"].all()


@pytest.mark.parametrize(
    ("message", "bands"),
    [("LNAV", "L2"), ("CNV2", "L1"), ("CNAV", ()), ("CNAV", ["L2", "L6"])],
)
def test_cnav_health_selection_validates_even_on_empty_inputs(message, bands):
    with pytest.raises(ValueError, match="cnav_health_bands"):
        BroadcastEphemeris(xr.Dataset(), message_type=message, cnav_health_bands=bands)


@pytest.mark.parametrize("message", ["CNAV", "CNV2"])
def test_civil_biases_follow_the_selected_upload(message):
    nav = _civil(message).isel(record=[0, 0])
    t = nav.time.values[0]
    # Corrections from BRD400DLR day 100/2024, then a synthetic update.
    nav["ISC_L2C"] = "record", [-2.270098775625e-9, 0.0]
    nav["ISC_L5I5"] = "record", [6.926711648703e-9, np.nan]
    nav["ISC_L5Q5"] = "record", [6.810296326876e-9, 1e-9]
    nav["TransTime"] = "record", nav.TransTime.values + [0, 10]
    transmission = np.datetime64("1999-09-02T18:00:00")  # 410400 s of GPS week 1024
    times = transmission + np.array([-1, 0, 10], dtype="timedelta64[s]")
    result = broadcast_state(nav, "G13", times, message_type=message, selection="available")
    np.testing.assert_array_equal(result["valid"], [False, True, True])
    for field in ("ISC_L2C", "ISC_L5I5", "ISC_L5Q5"):
        np.testing.assert_array_equal(
            result[field.lower() + "_s"], np.r_[np.nan, nav[field].values]
        )
    missing = broadcast_state(_civil(message), "G13", t, message_type=message)
    assert missing["valid"] and np.isnan(missing["isc_l2c_s"])
    assert np.isnan(missing["isc_l5i5_s"]) and np.isnan(missing["isc_l5q5_s"])


def test_message_selection_keeps_simultaneous_uploads_separate():
    legacy = rinexnav2(fixture("demo.10n"), records=True).isel(record=[1])
    modern = _civil("CNAV")
    mix = xr.concat([legacy.assign_coords(message_type=("record", ["LNAV"])), modern], dim="record")
    t = legacy.time.values[0]
    assert broadcast_state(mix, "G13", t)["tgd_s"] == 0.0
    assert broadcast_state(mix, "G13", t, message_type="CNAV")["tgd_s"] == modern.TGD.item()
    assert not broadcast_state(legacy, "G13", t, message_type="CNAV")["valid"]
    assert not broadcast_state(modern.drop_vars("ADot"), "G13", t, message_type="CNAV")["valid"]
    with pytest.raises(ValueError, match="message_type"):
        BroadcastEphemeris(legacy, message_type="D2")


@pytest.mark.parametrize(
    ("message", "expected_velocity", "expected_drift"),
    [
        (
            "LNAV",
            [2019.1193232317307, 681.0395365851189, 2092.6382998486324],
            2.7129996059175823e-12,
        ),
        (
            "CNAV",
            [2019.1169981998507, 681.0378995692764, 2092.639766085783],
            2.7129993285560683e-12,
        ),
        (
            "CNV2",
            [2019.1169981998507, 681.0378995692764, 2092.639766085783],
            2.7129993285560683e-12,
        ),
    ],
)
def test_analytic_velocity_and_clock_drift(message, expected_velocity, expected_drift):
    # Independent 50-digit scalar orbits using the complex orbital plane.
    # Centered differences at +/-1 ns avoid round-off in the reference.
    nav = rinexnav2(fixture("demo.10n")) if message == "LNAV" else _civil(message)
    t = np.datetime64("1999-09-02T19:30:00.25")
    result = broadcast_state(nav, "G13", t, message_type=message, velocity=True)
    assert result["velocity_m_per_s"].shape == (3,)
    assert result["clock_drift_s_per_s"].shape == ()
    np.testing.assert_allclose(result["velocity_m_per_s"], expected_velocity, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["clock_drift_s_per_s"], expected_drift, rtol=0, atol=1e-23)
    positions_only = broadcast_state(nav, "G13", t, message_type=message)
    assert "velocity_m_per_s" not in positions_only
    for name, values in positions_only.items():
        np.testing.assert_array_equal(result[name], values)


def test_receiver_range_rate_with_satellite_clock_drift():
    nav = rinexnav2(fixture("demo.10n"), records=True)
    nav.SVclockDriftRate.values[:] = [1e-18, -4e-18]
    eph = BroadcastEphemeris(nav)
    times = nav.time.values[:1] + np.arange(-3000, 3001, 60, dtype="timedelta64[s]")[:, None]
    labels = ["G06", "G13", "G99"]
    state = eph.state(labels, times, velocity=True)
    # A fixed receiver on Earth's surface. The negative clock sign
    # corresponds to observed code range with receiver clock held fixed.
    rx = np.array([-1268265.0, -4725384.0, 4075610.0])
    c = 299792458.0

    def path_length(t):
        output = eph.state(labels, t)
        return np.linalg.norm(output["position_m"] - rx, axis=-1) - c * output["clock_bias_s"]

    step = np.timedelta64(125, "ms")
    finite_difference = (path_length(times + step) - path_length(times - step)) / 0.25
    los = state["position_m"] - rx
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    radial = np.sum(los * state["velocity_m_per_s"], axis=-1)
    calculated = radial - c * state["clock_drift_s_per_s"]
    assert np.isfinite(calculated[:, :2]).all()
    assert not np.isfinite(calculated[:, 2]).any()
    np.testing.assert_allclose(calculated, finite_difference, atol=1e-6, rtol=0.0)


def test_velocity_does_not_differentiate_across_an_upload():
    nav = _two_broadcasts()
    nav.M0.values[1] += 0.5  # Discontinuous ephemerides at the selection boundary.
    t = _EPOCH + np.timedelta64(3600, "s")
    both = broadcast_state(nav, "G13", t, velocity=True)
    first = broadcast_state(nav.isel(record=0), "G13", t, velocity=True)
    np.testing.assert_array_equal(both["velocity_m_per_s"], first["velocity_m_per_s"])
    assert 1000 < np.linalg.norm(both["velocity_m_per_s"]) < 6000


@pytest.mark.parametrize(
    "invalid", ["G130", "G13x", "G13_bad", "G13_0", "G13_1x", "G13_", "G1", "G 3", "Gxx"]
)
def test_unrecognized_satellite_labels_cannot_alias_a_prn(invalid):
    nav = _two_broadcasts().isel(record=[0]).assign_coords(sv=("record", [invalid]))
    with pytest.raises(ValueError, match="satellite label"):
        BroadcastEphemeris(nav)


def test_numeric_suffix_keeps_the_original_physical_prn():
    nav = _two_broadcasts().isel(record=[0]).assign_coords(sv=("record", ["G13_117"]))
    assert broadcast_state(nav, "G13", _EPOCH)["valid"]


@pytest.mark.parametrize(
    "field", ["sqrtA", "Eccentricity", "M0", "SVclockBias", "SVclockDriftRate"]
)
def test_partial_gps_products_do_not_publish_a_state(field):
    nav = _two_broadcasts().drop_vars(field)
    result = broadcast_state(nav, "G13", _EPOCH, velocity=True, healthy_only=False)
    assert not result["valid"]
    assert all(np.isnan(value).all() for key, value in result.items() if key != "valid")


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("sqrtA", 1e-120),
        ("sqrtA", 1e180),
        ("Eccentricity", 0.99),
        ("M0", 1e290),
        ("Crs", 2048),
        ("SVclockBias", 1e200),
        ("SVclockDriftRate", 1e300),
        ("GPSWeek", 2012.5),
    ],
)
def test_bad_orbit_cannot_hide_a_valid_duplicate(field, invalid):
    nav = _two_broadcasts().isel(record=[0, 0])
    nav[field].values[0] = invalid
    nav.TGD.values[:] = [1e-9, 2e-9]
    with np.errstate(all="raise"):
        model = BroadcastEphemeris(nav)
        for policy in ("nearest", "available"):
            state = model.state("G13", _EPOCH, selection=policy, healthy_only=False)
            assert state["valid"].item()
            assert state["tgd_s"].item() == 2e-9
        assert not broadcast_state(nav.isel(record=0), "G13", _EPOCH)["valid"]


@pytest.mark.parametrize("message", ["CNAV", "CNV2"])
def test_civil_parameters_use_their_own_ranges(message):
    nav = _civil(message).assign(Crs=3000.0)
    time = nav.time.values[0]
    assert broadcast_state(nav, "G13", time, message_type=message)["valid"]
    for bad in (
        nav.assign(ADot=10),
        nav.assign(sqrtA=("record", [5200])),
        nav.assign(DeltaNDot=1e-8),
    ):
        assert not broadcast_state(bad, "G13", time, message_type=message)["valid"]


@pytest.mark.parametrize("policy,change", [("nearest", 3601), ("available", 3900)])
def test_previous_message_for_velocity_across_upload(policy, change):
    nav = _two_broadcasts()
    nav.SVclockBias.values[1] += 0.0003
    earlier = _EPOCH + np.timedelta64(change - 1, "s")
    end = earlier + np.arange(1, 4).astype("timedelta64[s]")
    pinned = broadcast_state(
        nav, "G13", end, selection_time=earlier, selection=policy, velocity=True
    )
    normal = broadcast_state(nav, "G13", end, selection=policy, velocity=True)
    first = broadcast_state(nav.isel(record=[0]), "G13", end, selection=policy, velocity=True)
    for name in first:
        np.testing.assert_array_equal(pinned[name], first[name])
    assert np.all(pinned["tgd_s"] == 1e-9)
    assert np.all(normal["tgd_s"] == 2e-9)


def test_pinned_query_requires_both_epochs_within_age_limit():
    nav = _two_broadcasts()
    earlier = _EPOCH + np.array([-181, -180, 0, 0, "NaT"], dtype="timedelta64[s]")
    end = _EPOCH + np.array([0, 0, 180, 181, 0], dtype="timedelta64[s]")
    states = broadcast_state(
        nav, ["G13", "G99"], end[:, None], selection_time=earlier[:, None], max_age_s=180
    )
    np.testing.assert_array_equal(states["valid"][:, 0], [False, True, True, False, False])
    assert not states["valid"][:, 1].any()
    with pytest.raises(ValueError, match="selection_time"):
        broadcast_state(nav, "G13", _EPOCH, selection_time=end[2])
    with pytest.raises(ValueError, match="require GPS time"):
        broadcast_state(
            nav, "G13", _EPOCH, selection_time=xr.DataArray(_EPOCH, attrs={"time_system": "UTC"})
        )


def test_available_updates_stop_fallback_without_changing_defaults():
    # The second transmission arrives inside the first message's fit interval.
    nav = _two_broadcasts().isel(record=[0, 1, 1])
    nav.health.values[:] = [0, 63, 0]
    nav.TransTime.values[-1] = 4100
    arrival = _EPOCH + np.timedelta64(3900, "s")
    times = arrival + np.array([-1, 0, 199_999_999_999, 200_000_000_000], dtype="timedelta64[ns]")
    common = broadcast_state(nav, "G13", times, selection="available")
    np.testing.assert_array_equal(common["tgd_s"], [1e-9, 1e-9, 1e-9, 2e-9])
    strict = broadcast_state(nav, "G13", times, selection="available", respect_health_updates=True)
    np.testing.assert_array_equal(strict["valid"], [True, False, False, True])
    np.testing.assert_array_equal(strict["tgd_s"], [1e-9, np.nan, np.nan, 2e-9])
    assert np.isnan(strict["position_m"][1:3]).all()
    model = BroadcastEphemeris(nav, respect_health_updates=True)
    nav.health.values[:] = 0  # An index is a snapshot.
    assert model.state("G13", times)["valid"].all()  # nearest is unchanged
    assert model.state("G13", times, selection="available", healthy_only=False)["valid"].all()
    held = model.state("G13", times, selection="available", selection_time=times[0])
    np.testing.assert_array_equal(held["valid"], [True, False, False, False])


@pytest.mark.parametrize("health", [1, 63, np.nan])
@pytest.mark.parametrize("bad_first", [True, False])
def test_bad_health_on_same_transmission_vetoes_either_row_order(health, bad_first):
    nav = _two_broadcasts().isel(record=[0, 1, 1, 1])
    nav.health.values[1:3] = [health, 0] if bad_first else [0, health]
    nav = nav.assign_coords(sv=("record", ["G13", "G13", "G13", "G16"]))
    time = _EPOCH + np.timedelta64(4000, "s")
    state = broadcast_state(
        nav, ["G13", "G16", "G99"], time, selection="available", respect_health_updates=True
    )
    np.testing.assert_array_equal(state["valid"], [False, True, False])
    assert broadcast_state(nav, "G13", time, selection="available")["valid"]


def test_health_updates_require_a_usable_model_and_known_transmission():
    nav = _two_broadcasts().isel(record=[0, 1, 1])
    nav.health.values[1:] = [1, 1]
    nav.TransTime.values[1] = np.nan
    nav.Eccentricity.values[2] = 2
    time = _EPOCH + np.timedelta64(4000, "s")
    model = BroadcastEphemeris(nav, respect_health_updates=True)
    assert model.state("G13", time, selection="available")["tgd_s"] == 1e-9


def test_cnav_health_update_respects_carriers_and_alerts():
    nav = _civil("CNAV").isel(record=[0, 0, 0])
    nav.TransTime.values[:] = [414000, 414100, 414200]  # Thursday at 19:00 GPST
    nav.health.values[:] = [1, 3, 1]  # L5 always bad, L2 bad on second report
    nav["CNAVFlags"] = "record", [0, 0, 4]  # alert on last report
    time = nav.time.values[0] + np.array([0, 100, 200], dtype="timedelta64[s]")
    for bands, expect in [(("L1",), [True, True, False]), (("L1", "L2"), [True, False, False])]:
        model = BroadcastEphemeris(
            nav, message_type="CNAV", cnav_health_bands=bands, respect_health_updates=True
        )
        np.testing.assert_array_equal(
            model.state("G13", time, selection="available")["valid"], expect
        )
