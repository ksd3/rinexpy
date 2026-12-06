"""GPS range error study against controlled clocks and orbital reference points."""

import csv
from copy import deepcopy
from datetime import date

import numpy as np
import pytest
import xarray as xr
from benchmarks import gps_sisre_month as monthly
from benchmarks.check_gps_sisre import _conflicts, _reference, _relativity, _report, evaluate

import rinexpy as rp

from .conftest import fixture

_C = 299_792_458.0


def _products():
    """Use two actual orbits on a synthetic 2024 grid, with known radial offsets."""
    nav = rp.rinexnav(fixture("demo.10n"), records=True)
    epoch = np.datetime64("2024-04-09T00:00:00", "ns")
    nav = nav.assign_coords(time=("record", [epoch, epoch]))
    nav.GPSWeek.values[:] = 2309
    nav.Toe.values[:] = 172800
    nav.TransTime.values[:] = 172700
    nav.TGD.values[:] = [1.5e-8, -0.5e-8]
    times = epoch + np.arange(16) * np.timedelta64(300, "s")
    state = rp.broadcast_state(nav, nav.sv.values, times[:, None], velocity=True)
    assert state["valid"].all()
    axes = state["position_m"]
    offsets = np.array([0.6, 1.4])
    # Positive ANTEX Z points inward. Center of mass is farther out.
    com = axes + axes / np.linalg.norm(axes, axis=-1, keepdims=True) * offsets[:, None]
    radial = np.sum(axes * state["velocity_m_per_s"], axis=-1)
    # Remove periodic relativity and add a different common clock datum at each epoch.
    clocks = state["clock_bias_s"] + 2 * radial / _C**2 + np.arange(16)[:, None] / _C
    dims = ("time", "sv")
    ref = xr.Dataset(
        {
            "position": ((*dims, "ECEF"), com / 1000, {"units": "km"}),
            "clock": (dims, clocks * 1e6, {"units": "us"}),
        },
        coords={"time": times, "sv": nav.sv.values, "ECEF": ["x", "y", "z"]},
        attrs={"coord_sys": "IGS20", "time_system": "GPS"},
    )
    for flag in ("clock_predicted", "orbit_predicted", "orbit_maneuver", "clock_event"):
        ref[flag] = dims, np.zeros(clocks.shape, bool)
    antex = []
    for prn, meters in zip(nav.sv.values, offsets, strict=True):
        values = {
            "north": 0,
            "east": 0,
            "up": meters * 1000,
            "zenith_deg": [0, 14],
            "noazi": [0, 0],
        }
        antex.append(
            {"serial": prn, "svn": f"G0{prn[1:]}", "frequencies": {"G01": values, "G02": values}}
        )
    return nav, ref, antex


def test_correct_apc_sign_precise_relativity_and_constellation_clock():
    nav, ref, atx = _products()
    original = ref.copy(deep=True)
    result = evaluate(nav, ref.isel(sv=[1, 0]), atx, atx)
    np.testing.assert_array_equal(result.sv, nav.sv)
    np.testing.assert_allclose(result.orbit_error, 0, atol=1e-8)
    np.testing.assert_allclose(result.relativity_check, 0, atol=1e-6)
    np.testing.assert_allclose(result.clock_mean.values[:, 0], -np.arange(16), atol=1e-6)
    np.testing.assert_allclose(result.sisre, 0, atol=1e-6)
    xr.testing.assert_identical(ref, original)


def test_polynomial_radius_rate_including_shifted_stencils():
    times = np.datetime64("2024-01-08") + np.arange(15) * np.timedelta64(900, "s")
    seconds = np.arange(15) * 900.0
    x = 2.6e7 + 1e-3 * seconds**2
    y = -1.2e6 + 1e-9 * seconds**3
    xyz = np.column_stack((x, y, np.zeros_like(x)))
    expected = -2 * (x * 2e-3 * seconds + y * 3e-9 * seconds**2) / _C**2
    actual = _relativity(times, xyz[:, None, :])
    np.testing.assert_allclose(actual[:, 0], expected, rtol=0, atol=1e-16)


def test_missing_antenna_or_different_clock_references(capsys):
    nav, ref, atx = _products()
    other = deepcopy(atx)
    other[1]["frequencies"]["G01"]["up"] -= 0.1
    with pytest.raises(ValueError, match="clock reference"):
        evaluate(nav, ref, atx, other)
    result = evaluate(nav, ref, atx, atx[:1])
    assert np.isnan(result.orbit_only.sel(sv="G13")).all()
    assert result.clock_count.values.max() == 1
    assert np.isnan(result.sisre).all()
    with pytest.raises(ValueError, match="no usable"):
        _report(result)
    assert "16 skipped for missing antenna" in capsys.readouterr().out


def test_vehicle_model_follows_prn_reassignment_and_never_guesses_identity():
    nav, ref, atx = _products()
    old = deepcopy(atx)
    old[0]["serial"] = "G11"
    old[1]["serial"] = "G06"
    result = evaluate(nav, ref, old, atx)
    np.testing.assert_allclose(result.sisre, 0, atol=1e-6)
    # A missing vehicle remains missing even if a different SVN used its PRN.
    result = evaluate(nav, ref, old[1:], atx)
    assert result.orbit_only.sel(sv="G06").isnull().all()
    assert result.orbit_only.sel(sv="G13").notnull().all()


def test_ambiguous_vehicle_or_calibration_rejected():
    nav, ref, atx = _products()
    old = deepcopy(atx)
    old[0]["cospar"] = "2000-001A"
    atx[0]["cospar"] = "2001-002B"
    with pytest.raises(ValueError, match="COSPAR"):
        evaluate(nav, ref, old, atx)
    old[0]["frequencies"]["G01"]["up"] += 1
    with pytest.raises(ValueError, match="time-dependent"):
        evaluate(nav, ref, [*atx, *old], atx)


def test_reference_flags_and_unhealthy_broadcasts(capsys):
    nav, ref, atx = _products()
    ref.orbit_maneuver.values[2, 0] = True
    ref.orbit_predicted.values[3, 0] = True
    ref.clock_event.values[11, 1] = True
    ref.clock_predicted.values[12, 0] = True
    ref.clock.values[15, 0] = np.nan
    nav.TransTime.values[0] = 172801
    result = evaluate(nav, ref, atx, atx)
    assert not result.broadcast_available.values[0, 0]
    assert np.isnan(result.orbit_only.values[2:4, 0]).all()
    assert np.isfinite(result.orbit_only.values[11:, :]).all()
    # Both tracks lose their clock datum when one of two clocks is unusable.
    valid = result.sisre.notnull().all("sv")
    np.testing.assert_array_equal(np.flatnonzero(valid), [8, 9, 10, 13, 14])
    _report(result)
    assert "2 skipped for missing or flagged SP3 orbit" in capsys.readouterr().out
    nav.health.values[0] = 63
    assert not evaluate(nav, ref, atx, atx).broadcast_available.values[:, 0].any()


@pytest.mark.parametrize(
    ("key", "value"), [("coord_sys", "IGb14"), ("time_system", "UTC"), ("coord_sys", "")]
)
def test_reference_requires_sp3_frame(key, value):
    _, ref, _ = _products()
    with pytest.raises(ValueError, match="IGS20"):
        _reference(ref.assign_attrs({key: value}))


def test_reference_time_window_and_missing_epochs():
    _, ref, _ = _products()
    with pytest.raises(ValueError, match="regularly"):
        _reference(ref.drop_isel(time=5))
    with pytest.raises(ValueError, match="nine"):
        _reference(ref.isel(time=slice(8)))
    with pytest.raises(ValueError, match="WGS84"):
        _reference(ref.assign_coords(time=ref.time - np.timedelta64(365, "D")))
    ending = ref.assign_coords(time=ref.time + np.timedelta64(1365, "m"))
    checked, _ = _reference(ending)
    assert checked.sizes["time"] == 15
    with pytest.raises(ValueError, match="single"):
        _reference(ending.assign_coords(time=ending.time + np.timedelta64(1, "m")))


def test_unmasked_sp3_placeholders_in_custom_axis_order():
    _, ref, _ = _products()
    ref.position.values[0, 1] = 0
    ref.clock.values[12, 1] = 999999.999999
    checked, _ = _reference(ref.transpose("sv", "ECEF", "time"))
    assert checked.position.dims == ("time", "sv", "ECEF")
    assert np.isnan(checked.position.values[0, 1]).all()
    assert np.isnan(checked.clock.values[12, 1])
    assert np.isfinite(checked.clock.values[12, 0])


def test_repeat_transmission_with_same_issue_identifies_changed_fields():
    nav, _, _ = _products()
    nav = nav.isel(record=[0, 0, 1])
    nav.TransTime.values[1] += 600
    assert not _conflicts(nav)
    nav.IDOT.values[1] -= 2e-10
    saved = nav.copy(deep=True)
    result = _conflicts(nav)
    assert len(result) == 1 and "G06" in result[0] and "differing IDOT" in result[0]
    xr.testing.assert_identical(nav, saved)


def _civil_products():
    nav, ref, atx = _products()
    lnav = nav.assign_coords(message_type=("record", ["LNAV", "LNAV"]))
    cnav = nav.assign_coords(message_type=("record", ["CNAV", "CNAV"]))
    cnav["ADot"] = "record", [0.0, 0.0]
    cnav["DeltaNDot"] = "record", [0.0, 0.0]
    cnav["ISC_L1CA"] = "record", [0.25e-9, -0.75e-9]
    cnav["ISC_L2C"] = "record", [1.25e-9, -1.75e-9]
    both = xr.concat([lnav, cnav], dim="record")
    records = []
    for first, second, values in (
        ("C1C", "C1W", [1.0, -2.0]),
        ("C1W", "C2W", [-8.0, 5.0]),
        ("C2W", "C2X", [-0.3, 2.5]),
    ):
        for prn, value in zip(nav.sv.values, values, strict=True):
            records.append(
                {
                    "prn": prn,
                    "obs1": first,
                    "obs2": second,
                    "unit": "ns",
                    "value": value,
                    "time_system": "G",
                }
            )
    return both, ref, atx, records


@pytest.mark.parametrize("case", ["A", "C", "D"])
def test_signal_delays_against_bias_sinex_and_is_gps_200(case):
    nav, ref, atx, records = _civil_products()
    result = evaluate(nav, ref, atx, atx, case=case, dcb=rp.BiasIndex(records))
    # In ns, assign C1W=0, C2W=[8,-5], C1C=[1,-2], C2X=[8.3,-7.5].
    # Compute each effective code delay directly relative to IF(P1,P2).
    gamma = (77 / 60) ** 2
    tgd = np.array([15, -5])
    c1 = np.array([1, -2])
    c2 = np.array([8.3, -7.5])
    pp = -np.array([8, -5]) / (gamma - 1)
    l1 = tgd - np.array([0.25, -0.75])
    l2 = tgd - np.array([1.25, -1.75])
    reference = (gamma * c1 - c2) / (gamma - 1) - pp if case == "D" else c1 - pp
    broadcast = {"A": tgd, "C": l1, "D": (gamma * l1 - l2) / (gamma - 1)}[case]
    np.testing.assert_allclose(result.precise_delay.values[0] * 1e9, reference, atol=1e-10)
    np.testing.assert_allclose(result.broadcast_delay.values[0] * 1e9, broadcast, atol=1e-10)
    raw = (reference - broadcast) * _C * 1e-9
    aligned = np.broadcast_to(raw - raw.mean(), result.sisre.shape)
    np.testing.assert_allclose(result.clock_difference, aligned, atol=1e-6)
    np.testing.assert_allclose(result.sisre, np.abs(aligned) * 0.98, atol=1e-6)


def test_missing_l2c_signal_or_bias_cannot_be_counted_as_zero(capsys):
    nav, ref, atx, records = _civil_products()
    nav.health.values[-2] = 2
    dcb = rp.BiasIndex(records)
    assert evaluate(nav, ref, atx, atx, case="C", dcb=dcb).sisre.notnull().all()
    assert evaluate(nav, ref, atx, atx, case="D", dcb=dcb).sisre.isnull().all()
    nav.health.values[-2] = 0
    nav.ISC_L2C.values[-2] = np.nan
    records.pop()
    result = evaluate(nav, ref, atx, atx, case="D", dcb=rp.BiasIndex(records))
    assert result.orbit_only.notnull().all()
    assert result.clock_count.max().item() == 0
    with pytest.raises(ValueError, match="no usable"):
        _report(result)
    out = capsys.readouterr().out
    assert "16 skipped for missing broadcast TGD or ISC" in out
    assert "16 skipped for missing precise signal bias" in out


def test_missing_bias_product_and_different_time_system():
    nav, ref, atx, records = _civil_products()
    with pytest.raises(ValueError, match="GPS time"):
        evaluate(nav, ref, atx, atx, case="A")
    other = rp.BiasIndex([{**row, "time_system": "UTC"} for row in records])
    with pytest.raises(ValueError, match="GPS time"):
        evaluate(nav, ref, atx, atx, case="C", dcb=other)
    with pytest.raises(ValueError, match="case"):
        evaluate(nav, ref, atx, atx, case="X")


def test_month_manifest_adjoins_each_calendar_boundary_and_gps_week():
    files = list(monthly.urls("2024-04", "igs20_2309.atx"))
    assert len(set(files)) == len(files) == 94
    assert files[2].endswith("/2024/091/BRD400DLR_S_20240910000_01D_MN.rnx.gz")
    assert files[-1].endswith("/2024/122/BRD400DLR_S_20241220000_01D_MN.rnx.gz")
    assert any("/2309/CAS0OPSRAP_20241000000_" in path for path in files)
    assert len(monthly._days("2024-02")) == 29
    for date_text in ("2023-12", "2024-01", "2025-02"):
        with pytest.raises(ValueError, match="full month"):
            monthly._days(date_text)


def test_monthly_pooled_rms_and_percentiles_weight_individual_samples():
    def samples(values):
        full = np.array(values)
        return monthly._Samples(
            len(values) + 1,
            {"no_clock": 1},
            full,
            full,
            full[:1],
            max(values),
            "G13",
            "2024-04-09",
            lost=1,
            replaced=2,
        )

    report = monthly._summary(
        "2024-04", "B", "exclude_conflicts", [samples([1]), samples([3, 3, 3])]
    )
    assert report["samples"] == 6
    assert report["no_clock"] == 2
    assert report["sisre_n"] == 4 and report["paired_n"] == 2
    assert float(report["sisre_rms_m"]) == pytest.approx(np.sqrt(7), abs=1e-6)
    assert float(report["paired_rms_m"]) == pytest.approx(np.sqrt(5), abs=1e-6)
    assert float(report["p95_m"]) == 3
    assert report["replaced"] == 4 and report["lost"] == 2


def test_monthly_audit_separates_changed_models_from_adjusted_clock_datum():
    nav, ref, atx, records = _civil_products()
    # G06 has an earlier healthy issue and then two mutually inconsistent
    # uploads. G13 is unaffected apart from the common clock datum.
    nav = nav.isel(record=[0, 1, 2, 3, 0, 0])
    nav.TransTime.values[-2:] = [172801, 172802]
    nav.IODC.values[-2:] += 1
    nav.IODE.values[-2:] += 1
    nav.SVclockBias.values[-2:] += [1e-8, 2e-8]
    result = monthly._day_samples(nav, ref, rp.BiasIndex(records), atx, atx)
    assert len(result) == 6
    checked = result["B", "exclude_conflicts"]
    assert checked.replaced == 15 and checked.lost == 0
    assert len(checked.paired) == 32
    assert checked.peak < 1e-6
    assert result["B", "available"].peak > 2.8
    assert result["D", "available"].replaced == 0


@pytest.mark.parametrize("strict", [True, False])
def test_missing_day_gives_partial_csv_and_unsuccessful_status(
    monkeypatch, tmp_path, capsys, strict
):
    nav, ref, atx, records = _civil_products()
    times = ref.time.values[0] + np.arange(288) * np.timedelta64(5, "m")
    ref = ref.reindex(time=times)
    for flag in ("clock_predicted", "orbit_predicted", "orbit_maneuver", "clock_event"):
        ref[flag] = ref[flag].fillna(False).astype(bool)

    def navigation(path, **kwargs):
        if "20241020000" in path.name:
            raise FileNotFoundError(path.name)
        return nav

    monkeypatch.setattr(monthly, "_days", lambda _: [date(2024, 4, 9), date(2024, 4, 10)])
    monkeypatch.setattr(rp, "rinexnav", navigation)
    monkeypatch.setattr(rp, "load_antex", lambda *args, **kwargs: atx)
    monkeypatch.setattr(rp, "load_sp3", lambda *args, **kwargs: ref)
    monkeypatch.setattr(rp, "read_bsx", lambda *args, **kwargs: records)
    assert monthly._run("2024-04", "igs20_2309.atx", tmp_path, respect_health_updates=strict) == 1
    out = capsys.readouterr()
    assert "Skipped 2024-04-10" in out.err
    rows = list(csv.DictReader(out.out.splitlines()))
    assert len(rows) == 12
    assert all(row["policy"].endswith("+health_updates") == strict for row in rows)
    assert [row["period"] for row in rows] == ["2024-04-09"] * 6 + ["2024-04"] * 6
    assert all(row["days"] == "1" and int(row["samples"]) == 576 for row in rows)
    assert all(
        sum(int(row[field]) for field in row if field.startswith("no_")) + int(row["sisre_n"])
        == 576
        for row in rows
    )


def test_monthly_health_updates_can_stop_an_older_message_in_one_family():
    nav, ref, atx, records = _civil_products()
    nav = nav.isel(record=[0, 1, 2, 3, 0])
    nav.TransTime.values[-1] = 172801
    nav.health.values[-1] = 63
    dcb = rp.BiasIndex(records)
    default = monthly._day_samples(nav, ref, dcb, atx, atx)
    strict = monthly._day_samples(nav, ref, dcb, atx, atx, respect_health_updates=True)
    for key, sample in strict.items():
        assert default[key].skips["no_broadcast"] == 0
        if key[0] in ("A", "B"):
            assert sample.skips["no_broadcast"] == 15
            assert sample.combined.size == 2  # subsequent epochs have only one clock
        else:
            np.testing.assert_array_equal(sample.combined, default[key].combined)
