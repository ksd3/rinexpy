"""Signed and time-dependent Bias-SINEX lookups."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from rinexpy.dcb import C_M_PER_S, BiasIndex, get_bias

_DAY = np.datetime64("2024-04-09", "ns")


def _record(value=2.0, **fields):
    return {"prn": "G02", "obs1": "C1C", "value": value, "unit": "m", **fields}


@pytest.mark.parametrize("indexed", [True, False])
def test_exact_scope_excludes_other_systems_and_station_specific_prns(indexed):
    rows = [
        _record(-7.9041, unit="ns", station="ABMF", prn="E"),
        _record(90, station="WTZZ"),
        _record(91, prn="G", station="WTZZ"),
        _record(-9.9628, unit="ns"),
        _record(92, prn="G"),
        _record(93, prn="---", station="YKRO"),
    ]
    source = BiasIndex(rows) if indexed else rows
    assert get_bias(source, station="ABMF", system="G", obs1="C1C") is None
    assert get_bias(source, station="ABMF", obs1="C1C") is None
    assert get_bias(source, station="ABMF", system="E", obs1="C1C") == pytest.approx(
        -7.9041 * C_M_PER_S * 1e-9
    )
    assert get_bias(source, prn="G02", obs1="C1C") == pytest.approx(-9.9628 * C_M_PER_S * 1e-9)
    assert get_bias(source, prn="G02", station="WTZZ", obs1="C1C") == 90
    assert get_bias(source, system="G", station="WTZZ", obs1="C1C") == 91
    assert get_bias(source, system="G", obs1="C1C") == 92
    assert get_bias(source, station="ykro", obs1="c1c") == 93
    with pytest.raises(ValueError, match="system"):
        get_bias(source, prn="G02", system="E", obs1="C1C")


def test_osb_includes_one_receiver_contribution_per_epoch():
    rows = [
        _record(1.5),
        _record(200, station="ABMF", prn="E"),
        _record(1, station="ABMF", prn="---"),
        _record(2, station="ABMF", prn="G", start=_DAY),
        _record(3, station="ABMF", start=_DAY, end=_DAY),
        _record(8, station="ABMF00GLP", start=_DAY, end=_DAY),
    ]
    idx = BiasIndex(rows)
    rows[0]["value"] = 100  # A built index is a snapshot.
    times = _DAY + np.array([-1, 0, 1], dtype="timedelta64[ns]")
    kwargs = {"station": "ABMF", "obs_code": "C1C"}
    np.testing.assert_array_equal(idx.osb_m(times, prn="G02", **kwargs), [2.5, 4.5, 3.5])
    np.testing.assert_array_equal(idx.osb_m(times, prn="G03", **kwargs), [1, 2, 2])
    assert idx.osb_m(None, prn="G02", **kwargs).item() == 4.5
    assert idx.osb_m(_DAY, prn="G02", **kwargs).item() == 4.5
    assert idx.osb_m(_DAY, prn="G02", obs_code="C1C", station="ABMF00GLP").item() == 9.5
    assert idx.osb_m(_DAY, prn="G03", obs_code="C1C").item() == 0.0
    assert np.isnan(idx.values(_DAY, prn="G03", obs1="C1C"))


def test_obs_order_and_bias_type_are_distinct():
    idx = BiasIndex(
        [
            _record(4, obs2="C2W", bias_type="ISB"),
            _record(5, obs2="C2W"),
            _record(6),
        ]
    )
    assert idx.get(prn="G02", obs1="C1C") == 6
    assert idx.get(prn="G02", obs1="C1C", obs2="C2W") == 5
    assert idx.get(prn="G02", obs1="C1C", obs2="C2W", bias_type="ISB") == 4
    assert idx.get(prn="G02", obs1="C2W", obs2="C1C") is None
    with pytest.raises(ValueError, match="OSB"):
        idx.get(prn="G02", obs1="C1C", obs2="C2W", bias_type="OSB")


def test_timestamps_are_evaluated_in_the_product_scale():
    local = datetime(2024, 4, 9, 2, tzinfo=timezone(timedelta(hours=2)))
    idx = BiasIndex([_record(4, start=_DAY, end=_DAY, time_system="G")])
    assert idx.time_system == "G"
    assert idx.get(prn="G02", obs1="C1C", epoch=local) == 4
    assert idx.get(prn="G02", obs1="C1C", epoch="2024-04-08T23:00:00-01:00") == 4
    assert idx.get(prn="G02", obs1="C1C", epoch=_DAY + np.timedelta64(1, "ns")) is None
    np.testing.assert_array_equal(
        idx.values([local, local.astimezone(UTC)], prn="G02", obs1="C1C"), [4, 4]
    )
    np.testing.assert_array_equal(
        idx.values(["2024-04-09", "2024-04-09T00:00:00.000000001"], prn="G02", obs1="C1C"),
        [4, np.nan],
    )
    with pytest.raises(ValueError, match="different time systems"):
        BiasIndex([_record(time_system="G"), _record(time_system="UTC")])
    with pytest.raises(ValueError, match="datetime64"):
        idx.values(np.array(["2500"], dtype="datetime64[Y]"), prn="G02", obs1="C1C")


def test_validity_overlaps_slopes_and_open_bounds():
    times = _DAY + np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7], dtype="timedelta64[s]")
    idx = BiasIndex(
        [
            _record(80, start=times[4], end=times[5], slope=2),
            _record(90, start=times[4], end=times[5]),  # identical start, lower priority
            _record(10, start=times[1], end=times[7], slope=2),
            _record(0, start=None, end=times[1], slope=3),
            _record(50, start=times[7], end=None, slope=4),
        ]
    )
    assert idx.get(prn="G02", obs1="C1C") == 80
    expected = np.array([-3, 4, 6, 8, 79, 81, 14, 50, 54])
    order = np.array([[1, 0, 5, 5], [4, 8, 7, 3], [2, 6, 0, 1]])
    np.testing.assert_array_equal(idx.values(times[order], prn="G02", obs1="C1C"), expected[order])
    scalar = [idx.get(prn="G02", obs1="C1C", epoch=t) for t in times]
    np.testing.assert_array_equal(scalar, expected)
    assert idx.get(prn="G02", obs1="C1C", epoch=np.datetime64("NaT", "ns")) is None
    assert np.isnan(idx.values(np.datetime64("NaT", "ns"), prn="G02", obs1="C1C"))
    assert idx.values([], prn="G02", obs1="C1C").shape == (0,)


def test_single_slope_in_ns_per_second_and_fractional_epochs():
    row = _record(1.5, unit="ns", slope=-0.5, start=_DAY, end=_DAY + np.timedelta64(4, "s"))
    idx = BiasIndex([row])
    times = _DAY + np.array([0, 500, 2000, 4000, 4001], dtype="timedelta64[ms]")
    expected = np.array([2.5, 2.25, 1.5, 0.5, np.nan]) * C_M_PER_S * 1e-9
    np.testing.assert_allclose(idx.values(times, prn="G02", obs1="C1C"), expected)
    assert idx.get(prn="G02", obs1="C1C", epoch=times[1]) == pytest.approx(expected[1])


@pytest.mark.parametrize("sat,code,hz", [("G02", "L1C", 1575.42e6), ("E01", "L5Q", 1176.45e6)])
def test_phase_cycles_use_carrier_wavelength(sat, code, hz):
    idx = BiasIndex([_record(0.25, prn=sat, obs1=code, unit="cyc")])
    assert idx.get(prn=sat, obs1=code) == pytest.approx(0.25 * C_M_PER_S / hz)
    assert idx.get(prn=sat, obs1=code, wavelength_m=0.25) == 0.0625


def test_channel_dependent_cycles_and_invalid_units():
    idx = BiasIndex([_record(1.5, prn="R01", obs1="L1C", unit="cyc")])
    with pytest.raises(ValueError, match="wavelength_m"):
        idx.get(prn="R01", obs1="L1C")
    np.testing.assert_allclose(
        idx.values([_DAY], prn="R01", obs1="L1C", wavelength_m=0.187), [1.5 * 0.187]
    )
    for unit in ("cyc", "bogus"):
        with pytest.raises(ValueError, match="unit"):
            get_bias([_record(unit=unit)], prn="G02", obs1="C1C")
    with pytest.raises(ValueError, match="sloping"):
        BiasIndex([_record(slope=1)])


@pytest.mark.parametrize("indexed", [True, False])
def test_pseudorange_and_spp_remove_signed_satellite_and_station_errors(indexed):
    from rinexpy.dcb import correct_pseudorange
    from rinexpy.positioning import spp_solve

    rng = np.random.default_rng(170)
    truth = np.array([-1268265, -4725384, 4075610])
    vectors = rng.normal(size=(10, 3))
    xyz = vectors * (26_560_000 / np.linalg.norm(vectors, axis=1, keepdims=True))
    labels = [f"G{i:02d}" for i in range(1, 11)]
    ranges = np.linalg.norm(xyz - truth, axis=1)
    satellite = np.linspace(-4, 5, len(labels))
    rows = [
        _record(1000, station="SITE", prn="E"),
        _record(1, station="SITE", prn="G"),
        _record(-2, station="SITE", prn=labels[0]),
        *[_record(value, prn=sv) for sv, value in zip(labels, satellite, strict=True)],
    ]
    receiver = np.ones(len(labels))
    receiver[0] = -2
    raw = ranges + satellite + receiver
    original = raw.copy()
    records = BiasIndex(rows) if indexed else rows
    corrected = [
        correct_pseudorange(p, prn=sv, obs_code="C1C", records=records, station="SITE")
        for p, sv in zip(raw, labels, strict=True)
    ]
    np.testing.assert_allclose(corrected, ranges, rtol=0, atol=1e-8)
    fitted = spp_solve(
        xyz,
        raw,
        sv_labels=labels,
        dcb_records=records,
        dcb_obs_code="C1C",
        dcb_station="SITE",
        dcb_epoch=datetime(2024, 4, 9),
    )
    np.testing.assert_allclose(fitted["position"], truth, rtol=0, atol=1e-6)
    assert abs(fitted["clock_bias"]) < 1e-13
    np.testing.assert_array_equal(raw, original)
    with pytest.raises(ValueError, match="sv_labels"):
        spp_solve(xyz, raw, sv_labels=labels[:-1], dcb_records=records, dcb_obs_code="C1C")
