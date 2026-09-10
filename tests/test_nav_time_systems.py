"""Native broadcast epoch labels and selection from mixed constellations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture

_MIXED = "ELKO00USA_R_20182100000_01D_MN.rnx.gz"


@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize(
    ("name", "scale"),
    [
        ("demo.10n", "GPS"),
        ("ceda2100.18e", "GAL"),
        ("p1462100.18g", "GLO"),
        ("qzss_nav3.14n", "QZS"),
    ],
)
def test_uniform_clock_scale(name, scale, records):
    nav = rp.rinexnav(fixture(name), records=records)
    assert nav.attrs["time_system"] == scale
    assert nav.time_system.dims == nav.sv.dims
    np.testing.assert_array_equal(nav.time_system.values, scale)


@pytest.mark.parametrize("records", [True, False])
def test_mixed_clocks_and_gps_glonass_states(records):
    nav = rp.rinexnav(fixture(_MIXED), records=records)
    assert "time_system" not in nav.attrs
    assert nav.time_system.dims == nav.sv.dims
    expected = {"G": "GPS", "R": "GLO", "E": "GAL", "C": "BDT"}
    np.testing.assert_array_equal(nav.time_system, [expected[sv[0]] for sv in nav.sv.values])

    dim = "record" if records else "sv"
    gps = nav.isel({dim: nav.time_system == "GPS"})
    glo = nav.isel({dim: nav.time_system == "GLO"})
    for subset in (gps, glo):
        for coord in rp.keplerian2ecef(subset):
            xr.testing.assert_equal(coord.time_system, subset.time_system)

    obs = xr.Dataset(
        {"C1C": (("time", "sv"), [[21e6]])},
        coords={"time": np.array(["2018-07-29T00:00:30"], "datetime64[ns]"), "sv": ["G02"]},
        attrs={"time_system": "GPS"},
    )
    state = rp.gps_transmit_states(obs, gps)
    assert state.valid.item()
    xr.testing.assert_identical(state, rp.gps_transmit_states(obs, nav))

    epoch = np.datetime64("2018-07-28T23:45:00", "ns")
    fdma = rp.glonass_state(glo, "R01", epoch)
    assert fdma["valid"].item()
    mixed = rp.glonass_state(nav, "R01", epoch)
    for key in fdma:
        np.testing.assert_array_equal(fdma[key], mixed[key])


@pytest.mark.needs_netcdf
@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize("name", ["p1462100.18g", _MIXED])
def test_clock_metadata_netcdf(tmp_path, records, name):
    pytest.importorskip("netCDF4")
    path = tmp_path / "broadcast.nc"
    nav = rp.load(fixture(name), out=path, records=records)
    with rp.rinexnav(path) as restored:
        assert restored.attrs.get("time_system") == nav.attrs.get("time_system")
        xr.testing.assert_identical(restored.time_system, nav.time_system)


@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize(
    ("index", "satellite", "epoch", "scale", "alias", "conflict"),
    [
        (rp.BroadcastEphemeris, "G02", "2018-07-29T00:00:30", "GPS", " gpst ", "UTC"),
        (rp.GlonassEphemeris, "R01", "2018-07-28T23:45:00", "GLO", "utc", "GPS"),
    ],
)
def test_explicit_broadcast_clock_conflicts(
    index, satellite, epoch, scale, alias, conflict, records
):
    nav = rp.rinexnav(fixture(_MIXED), records=records)
    with pytest.raises(ValueError, match="broadcast epochs"):
        index(nav.assign_attrs(time_system=conflict))
    with pytest.raises(ValueError, match="broadcast epochs"):
        index(nav.assign_coords(time=nav.time.assign_attrs(time_system=conflict)))
    wrong = nav.time_system.where(nav.time_system != scale, conflict)
    with pytest.raises(ValueError, match="broadcast epochs"):
        index(nav.assign_coords(time_system=wrong))

    # Preserve support for untagged custom arrays and common scale aliases.
    legacy = nav.drop_vars("time_system")
    tagged = legacy.assign_attrs(time_system=alias)
    stamp = xr.DataArray(np.datetime64(epoch, "ns"))
    expected = index(legacy).state(satellite, stamp)
    assert expected["valid"].item()
    actual = index(tagged).state(satellite, stamp.assign_attrs(time_system=alias))
    np.testing.assert_array_equal(actual["position_m"], expected["position_m"])
    with pytest.raises(ValueError, match="broadcast epochs"):
        index(nav).state(satellite, stamp.assign_attrs(time_system=conflict))
    with pytest.raises(ValueError, match="broadcast epochs"):
        index(nav).state(satellite, stamp.assign_coords(time_system=conflict))


def test_nav_clock_coordinate_must_identify_broadcasts():
    nav = rp.rinexnav(fixture("demo.10n")).drop_vars("time_system")
    with pytest.raises(ValueError, match="dimensions"):
        rp.BroadcastEphemeris(nav.assign_coords(time_system=("other", ["GPS"])))


def test_query_times_cannot_wrap_onto_an_old_ephemeris():
    nav = rp.rinexnav(fixture("demo.10n"), records=True).isel(record=[1])
    # Casting this date directly to datetime64[ns] wraps onto G13 in
    # September 1999 to within a microsecond.
    future = datetime(2584, 3, 22, 18, 34, 33, 709551)
    model = rp.BroadcastEphemeris(nav)
    for query in (
        future,
        np.datetime64(future),
        future.isoformat(),
        [nav.time.values[0], np.datetime64(future)],
        "1999-09-02T19:00:00.0000000001",
    ):
        with pytest.raises(ValueError, match="datetime64"):
            model.state("G13", query)
    with pytest.raises(ValueError, match="datetimes"):
        model.state("G13", np.array([nav.time.values[0].astype(np.int64)], dtype=object))
    bad = nav.assign_coords(time=("record", [future.isoformat()]))
    for function in (rp.BroadcastEphemeris, rp.keplerian2ecef):
        with pytest.raises(ValueError, match="datetime64"):
            function(bad)


@pytest.mark.parametrize(
    "query",
    [
        datetime(1999, 9, 2, 19, tzinfo=UTC),
        "1999-09-02T19:00:00Z",
        ["1999-09-02T19:00:00", "1999-09-02T21:00:00+02:00"],
    ],
)
def test_gps_query_requires_naive_gpst(query):
    index = rp.BroadcastEphemeris(rp.rinexnav(fixture("demo.10n")))
    with pytest.raises(ValueError, match="timezone-naive"):
        index.state("G13", query)


def test_glonass_handles_offsets_without_losing_nanoseconds():
    index = rp.GlonassEphemeris(rp.rinexnav(fixture("p1462100.18g")))
    stamp = datetime(2018, 7, 29, 5, 15, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    target = np.array(
        [stamp, "2018-07-29T05:15:00.000000001+05:30", b"2018-07-28T23:45:00.000000002Z"],
        dtype=object,
    )
    state = index.state("R22", target)
    np.testing.assert_array_equal(state["age_s"], [0, 1e-9, 2e-9])


def test_iso_queries_keep_nanosecond_boundaries_and_missing_labels():
    index = rp.BroadcastEphemeris(rp.rinexnav(fixture("demo.10n")))
    target = ["1999-09-02T19:00:00.000000001000", "1999-09-02T19:00:00.000000002", "NaT"]
    state = index.state("G13", target, max_age_s=1e-9)
    np.testing.assert_array_equal(state["valid"], [True, False, False])
    assert state["age_s"][0] == 1e-9
    assert not index.state("G13", None)["valid"]


@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize(("scale", "wrong"), [("GAL", "UTC"), ("BDT", "GPS"), ("GPS", "BDT")])
def test_keplerian_epoch_labels_use_native_whole_second_scale(records, scale, wrong):
    nav = rp.rinexnav(fixture(_MIXED), records=records)
    subset = nav.isel({nav.sv.dims[0]: nav.time_system == scale})
    with pytest.raises(ValueError, match="broadcast epochs"):
        rp.keplerian2ecef(subset.assign_attrs(time_system=wrong))
    with pytest.raises(ValueError, match="broadcast epochs"):
        rp.keplerian2ecef(subset.assign_coords(time=subset.time.assign_attrs(time_system=wrong)))
    tags = nav.time_system.where(nav.time_system != scale, wrong)
    with pytest.raises(ValueError, match="broadcast epochs"):
        rp.keplerian2ecef(nav.assign_coords(time_system=tags))
    # Older manually assembled products can omit scale metadata.
    actual = rp.keplerian2ecef(subset.drop_vars("time_system"))
    np.testing.assert_array_equal(actual, rp.keplerian2ecef(subset))
