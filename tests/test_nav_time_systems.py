"""Native broadcast epoch labels and selection from mixed constellations."""

from __future__ import annotations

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
