"""Tests for the Keplerian -> ECEF conversion."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from pytest import approx

import rinexpy as rp
from rinexpy.keplerian import keplerian2ecef

from .conftest import fixture


def test_keplerian_gps_sanity():
    """ECEF position magnitudes should be on the order of Earth radius+GPS altitude."""
    nav = rp.load(fixture("demo.10n"))
    sv = nav.sel(sv="G13").dropna(dim="time", how="all")
    if sv.time.size == 0:
        pytest.skip("no usable data in fixture for G13")
    X, Y, Z = keplerian2ecef(sv)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    # GPS orbit altitude is ~20200 km; total radius ~26600 km = 2.66e7 m.
    assert np.all(np.abs(r - 2.66e7) < 1e6)


def test_keplerian_unsupported_system():
    nav = rp.load(fixture("demo.10n"))
    sv = nav.copy()
    sv.attrs["svtype"] = ["Z"]
    with pytest.raises(ValueError, match="unsupported"):
        keplerian2ecef(sv)


def test_keplerian_constants():
    """The module-level GM and OMEGA_E constants match the WGS-84 / GPS-ICD."""
    from rinexpy.keplerian import _GM, _OMEGA_E

    assert approx(3.986004418e14) == _GM
    assert approx(7.2921151467e-5) == _OMEGA_E


@pytest.mark.parametrize(
    ("source", "sv", "expected"),
    [
        # The GPS clock epoch is 4096 s after Toe, so the GPS gravitational
        # parameter affects the computed position.
        ("demo.10n", "G06", [-5025270.642015051, -25156727.68150546, 6400599.212551791]),
        # RINEX reports GALWeek=2012 aligned with the continuous GPS week.
        ("ceda2100.18e", "E18", [-12996074.01590684, -23486537.62862615, -6099217.648552876]),
    ],
)
def test_clock_epoch_position_against_rtklib(source, sv, expected):
    """RTKLIB 71db0ffa eph2pos, using the indicated RINEX fields at Toc."""
    row = rp.load(fixture(source)).sel(sv=sv).dropna(dim="time", how="all")
    actual = np.asarray(keplerian2ecef(row)).reshape(3)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-5)


def test_grid_axes_transpose_and_scalar_selection():
    nav = rp.load(fixture("brdc2800.15n"))
    grid = keplerian2ecef(nav)
    transposed = keplerian2ecef(nav.transpose("sv", "time"))
    for component, swapped, name in zip(grid, transposed, "XYZ", strict=True):
        assert isinstance(component, xr.DataArray)
        assert component.dims == ("time", "sv")
        assert component.name == name
        assert component.attrs["units"] == "m"
        xr.testing.assert_identical(component, swapped.transpose())
        np.testing.assert_array_equal(np.isnan(component), np.isnan(nav.sqrtA))
    row = nav.sel(sv="G01").dropna(dim="time", how="all").isel(time=0)
    for component, expected in zip(keplerian2ecef(row), grid, strict=True):
        assert component.dims == ()
        xr.testing.assert_identical(component, expected.sel(sv="G01", time=row.time))


def test_mixed_system_records_and_dense_positions():
    path = fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz")
    use = {"G", "E", "R"}
    nav = rp.rinexnav3(path, use=use)
    compact = rp.rinexnav3(path, use=use, records=True)
    grid = keplerian2ecef(nav)
    records = keplerian2ecef(compact)
    for component, record, axis in zip(grid, records, "XYZ", strict=True):
        assert record.dims == ("record",)
        assert record.time.equals(compact.time)
        assert record.sv.equals(compact.sv)
        assert np.isfinite(record).all()
        # GLONASS positions are already in SI units in the input dataset.
        glo = compact.sv.values == "R01"
        np.testing.assert_array_equal(record.values[glo], compact[axis].values[glo])
        np.testing.assert_array_equal(component.sel(sv="R01"), nav[axis].sel(sv="R01"))
        # Check both dense and selected-satellite views despite the mixed attrs.
        gps = compact.sv.values == "G02"
        np.testing.assert_array_equal(
            record.values[gps], component.sel(sv="G02").sel(time=compact.time.values[gps])
        )

    gal = nav.sel(sv="E04", time="2018-07-28T22:50:00")
    # RTKLIB 71db0ffa eph2pos for the first ELKO E04 broadcast at Toc.
    np.testing.assert_allclose(
        np.asarray(keplerian2ecef(gal)),
        [12011103.56994985, -14966565.72022782, 22548948.99234512],
        atol=1e-5,
        rtol=0.0,
    )
    for actual, expected in zip(keplerian2ecef(gal), grid, strict=True):
        xr.testing.assert_identical(actual, expected.sel(sv="E04", time=gal.time))


@pytest.mark.parametrize("records", [False, True])
def test_empty_navigation_filter(records):
    empty = rp.rinexnav3(fixture("demo_nav3.17n"), use={"S"}, records=records)
    for component in keplerian2ecef(empty):
        assert component.sizes == empty.sizes
        assert not component.size


def test_invalid_elements_are_not_propagated():
    nav = rp.rinexnav2(fixture("demo.10n"), records=True)
    nav.sqrtA.values[0] = 0
    nav.Eccentricity.values[1] = 1.2
    with np.errstate(invalid="raise", divide="raise"):
        assert np.isnan(keplerian2ecef(nav)).all()


def test_qzss_and_navic_legacy_week_fields():
    # RTKLIB 71db0ffa eph2pos for the bundled QZSS navigation message.
    qzss = rp.rinexnav3(fixture("qzss_nav3.14n"), records=True)
    expected = [-30959077.25846226, 18967965.44578153, -16755256.46086189]
    np.testing.assert_allclose(np.asarray(keplerian2ecef(qzss))[:, 0], expected, atol=1e-5, rtol=0)
    # IRNSS SPS ICD 1.1 Appendix B uses the same model. RINEX stores the
    # week on the GPS epoch but in IRNWeek. Check both together.
    navic = qzss.rename(GPSWeek="IRNWeek").assign_coords(sv=("record", ["I02"]))
    mixed = xr.concat([qzss, navic], dim="record")
    x, y, z = keplerian2ecef(mixed)
    np.testing.assert_allclose(np.stack([x, y, z], axis=1), [expected, expected], atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("system", "message"),
    [("G", "CNAV"), ("G", "CNV2"), ("J", "CNAV"), ("J", "CNV2"), ("I", "L1NV")],
)
def test_modern_shared_clock_epoch_is_not_prediction_time(system, message):
    gps = rp.rinexnav2(fixture("demo.10n"), records=True).isel(record=[1])
    # G13 has identical clock and ephemeris epochs. Storing the same
    # elements in a message with only Toc should preserve that position.
    modern = gps.drop_vars(["GPSWeek", "Toe"]).assign_coords(
        sv=("record", [system + "01"]), message_type=("record", [message])
    )
    modern["Top"] = "record", [1200.0]
    modern["WnOp"] = "record", [1024.0]
    modern["IODEC"] = "record", [128.0]
    expected = np.asarray(keplerian2ecef(gps))
    np.testing.assert_array_equal(keplerian2ecef(modern), expected)
    mixed = xr.concat([gps.assign_coords(message_type=("record", ["LNAV"])), modern], dim="record")
    np.testing.assert_array_equal(keplerian2ecef(mixed), np.repeat(expected, 2, axis=1))


@pytest.mark.parametrize(
    ("path", "sv", "message", "at_clock", "later"),
    [
        (
            "ELKO00USA_R_20182100000_01D_MN.rnx.gz",
            "C07",
            "D1",
            [-16206737.48440348, 21418425.57299966, 32549205.71736988],
            [-16712856.50947586, 21421054.56528415, 32279244.11190501],
        ),
        (
            "VILL00ESP_R_20181700000_01D_MN.rnx.gz",
            "C05",
            "D2",
            [21894312.31505702, 36011834.5928688, -988006.2255585329],
            [21893221.28691176, 36011650.7792098, -999403.7692040615],
        ),
    ],
)
def test_beidou_ecef_including_geostationary_rotation(path, sv, message, at_clock, later):
    """RTKLIB 71db0ffa eph2pos at Toc and Toc+423.125 s, using BDT clock labels."""
    nav = rp.rinexnav3(fixture(path), records=True)
    xyz = np.stack(keplerian2ecef(nav), axis=1)
    idx = np.flatnonzero(nav.sv.values == sv)[0]
    np.testing.assert_allclose(xyz[idx], at_clock, atol=1e-5, rtol=0)
    selected = nav.isel(record=idx)
    shifted = selected.assign_coords(time=selected.time + np.timedelta64(423125, "ms"))
    for row in (shifted, shifted.assign_coords(message_type=message)):
        np.testing.assert_allclose(keplerian2ecef(row), later, atol=1e-5, rtol=0)


@pytest.mark.parametrize("message", ["CNV1", "CNV2", "CNV3"])
def test_beidou_civil_derivatives_and_week_resolution(message):
    path = fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz")
    nav = rp.rinexnav3(path, records=True)
    legacy = nav.isel(record=np.flatnonzero(nav.sv.values == "C07")[0])
    modern = legacy.drop_vars("BDTWeek").assign_coords(
        message_type=message, time=legacy.time + np.timedelta64(423125, "ms")
    )
    modern["ADot"] = -0.002301692962646
    modern["DeltaNDot"] = 2.644240305053e-14
    # Some DLR CNV2 uploads of the same orbit have contradictory SatType
    # values. These civil data use the MEO/IGSO equations.
    modern["SatType"] = 1.0
    # 50-digit scalar calculation of BDS-SIS-ICD-B1C-1.0 Table 7-9.
    np.testing.assert_allclose(
        keplerian2ecef(modern),
        [-16712856.212989949, 21421054.032370042, 32279243.34447696],
        rtol=0,
        atol=1e-5,
    )

    # Saturday's Toe with a clock one second into Sunday, week 656.
    previous = legacy.assign_coords(time=np.datetime64("2018-07-29T00:00:01", "ns"))
    previous["Toe"] = 604799.0
    previous["BDTWeek"] = 655.0
    shared = previous.drop_vars("BDTWeek").assign_coords(message_type=message)
    shared["ADot"] = 0.0
    shared["DeltaNDot"] = 0.0
    np.testing.assert_array_equal(keplerian2ecef(shared), keplerian2ecef(previous))


def test_sparse_mask_aligns_independently_transposed_orbit_fields():
    nav = rp.load(fixture("brdc2800.15n"))
    mixed = nav.assign(Eccentricity=nav.Eccentricity.T, Io=nav.Io.T)
    expected = keplerian2ecef(nav)
    for actual, reference in zip(keplerian2ecef(mixed), expected, strict=True):
        xr.testing.assert_identical(actual, reference)

    # A user may substitute one eccentricity per satellite on a dense grid.
    eccentricity = nav.Eccentricity.mean("time")
    reference_grid = nav.assign(Eccentricity=eccentricity.broadcast_like(nav.sqrtA))
    per_satellite = nav.assign(Eccentricity=eccentricity)
    for actual, reference in zip(
        keplerian2ecef(per_satellite), keplerian2ecef(reference_grid), strict=True
    ):
        xr.testing.assert_identical(actual, reference)


@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize(
    ("path", "sv", "field", "propagate"),
    [
        ("demo.10n", "G13", "sqrtA", rp.broadcast_state),
        ("p1462100.18g", "R22", "X", rp.glonass_state),
    ],
)
def test_shared_scalar_template_broadcasts_over_orbit_axes(records, path, sv, field, propagate):
    nav = rp.rinexnav(fixture(path), records=records)
    if records:
        first = np.flatnonzero(nav.sv.values == sv)[0]
        nav = nav.isel(record=[first, first])
    else:
        nav = nav.sel(sv=[sv]).dropna("time", how="all").isel(time=[0, 0])
    shared = nav.assign({field: float(nav[field].values.flat[0])})
    for expected, actual in zip(keplerian2ecef(nav), keplerian2ecef(shared), strict=True):
        xr.testing.assert_identical(expected, actual)
    state = propagate(nav, sv, nav.time.values)
    assert state["valid"].all()
    result = propagate(shared, sv, nav.time.values)
    for key in state:
        np.testing.assert_array_equal(result[key], state[key])
