"""Stored-value divisors are per signal and apply to measurements only."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native, _obs

from .conftest import fixture


def _record(text, label="SYS / SCALE FACTOR"):
    return f"{text:60}{label:20}\n"


def _cell(value, flags="  "):
    return " " * 16 if value is None else f"{value:14.3f}{flags}"


def _obs3(version="3.05", records=None):
    if records is None:
        records = ["G   10   1 L1C", "G 1000   1 D1C", "R  100   1 L1C"]
    text = (
        _record(f"     {version}           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("G    4 C1C L1C D1C S1C", "SYS / # / OBS TYPES")
        + _record("R    4 S1C D1C L1C C1C", "SYS / # / OBS TYPES")
        + "".join(_record(r) for r in records)
        + _record("  2019     7    19     0     0    0.0000000     GPS", "TIME OF FIRST OBS")
        + _record("", "END OF HEADER")
    )
    for i in range(2):
        text += f"> 2019 07 19 00 00 0{i}.0000000  0  2\n"
        text += "G07" + _cell(22_234_567.890, " 8") + _cell(None if i else 1_203_456_789.123, "17")
        text += _cell(-123_456.789) + _cell(45.5) + "\n"
        text += "R03" + _cell(40.5) + _cell(47.25)
        text += _cell(1_234_567_890.123, "23") + _cell(24_000_000.000) + "\n"
    return text


def _obs2():
    return (
        _record("     2.20           OBSERVATION DATA    G", "RINEX VERSION / TYPE")
        + _record("     5    C1    LA    L1    L2    CH", "# / TYPES OF OBSERV")
        + _record("    10     3    LA    L1    L2", "OBS SCALE FACTOR")
        + _record("  2019     7    19     0     0    0.0000000     GPS", "TIME OF FIRST OBS")
        + _record("", "END OF HEADER")
        + " 19  7 19  0  0  0.0000000  0  1G01\n"
        + _cell(21_000_000.0)
        + _cell(1234.567, "16")
        + _cell(-3456.789)
        + _cell(32_100.987)
        + _cell(5.0)
        + "\n"
    )


@pytest.mark.parametrize("backend", ["numpy", "native", "jit"])
@pytest.mark.parametrize("version", ["3.05", "4.02"])
def test_selected_measurements_use_per_constellation_divisors(monkeypatch, backend, version):
    if backend == "native":
        pytest.importorskip("rinexpy_native")
    if backend == "jit":
        pytest.importorskip("numba")
    monkeypatch.setattr(_obs, "_BATCH_BYTES", 16)
    ds = rp.rinexobs3(
        StringIO(_obs3(version)),
        meas=["L", "D"],
        useindicators=True,
        use_native=backend == "native",
        use_jit=backend == "jit",
    )
    assert ds.sv.values.tolist() == ["G07", "R03"]
    assert "C1C" not in ds
    np.testing.assert_allclose(
        ds.L1C.values,
        [[120_345_678.9123, 12_345_678.90123], [np.nan, 12_345_678.90123]],
        rtol=0,
        atol=2e-8,
    )
    np.testing.assert_allclose(ds.D1C.values, [[-123.456789, 47.25]] * 2, rtol=0, atol=1e-13)
    np.testing.assert_equal(ds.L1Clli.values, [[1, 2], [np.nan, 2]])
    np.testing.assert_equal(ds.L1Cssi.values, [[7, 3], [np.nan, 3]])
    assert ds.L1C.attrs["scale_factors"] == "G=10 R=100"
    assert ds.D1C.attrs["scale_factors"] == "G=1000"
    assert "scale_factors" not in ds.L1Clli.attrs


def test_header_full_selection_and_streamed_system_subset():
    text = _obs3()
    header = rp.rinexheader(StringIO(text))
    assert header["scale_factors"] == {"G": {"L1C": 10, "D1C": 1000}, "R": {"L1C": 100}}
    assert "R  100" in header["SYS / SCALE FACTOR"]
    chunks = list(rp.iter_obs_chunks(StringIO(text), chunk_size=1, use="R", meas="L"))
    assert len(chunks) == 2
    for part in chunks:
        assert part.L1C.attrs["scale_factors"] == "R=100"
        assert part.L1C.item() == pytest.approx(12_345_678.90123, abs=2e-9)


def test_reference_values_for_glonass_and_galileo_scale_records():
    # Orekit's RinexObservationParserTest, bbbb0000.00o and bbbb0000.01o.
    # R10 has a selected scaled code and unscaled strength. E05 uses
    # the default for all Galileo observables, including L8Q.
    text = (
        _record("     3.03           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("R    2 C1C S2C", "SYS / # / OBS TYPES")
        + _record("E    1 L8Q", "SYS / # / OBS TYPES")
        + _record("R 1000   1 C1C")
        + _record("E 1000")
        + _record("", "END OF HEADER")
        + "> 2018 01 29 00 00 00.0000000  0  2\n"
        + "R10"
        + _cell(19_186_904.493, " 9")
        + _cell(49.25)
        + "\n"
        + "E05"
        + _cell(103_747_111.324, "08")
        + "\n"
    )
    ds = rp.load(StringIO(text), useindicators=True)
    assert ds.C1C.sel(sv="R10").item() == pytest.approx(19_186.904493, abs=1e-11)
    assert ds.C1Cssi.sel(sv="R10").item() == 9
    assert ds.S2C.sel(sv="R10").item() == 49.25
    assert ds.L8Q.sel(sv="E05").item() == pytest.approx(103_747.111324, abs=2e-11)
    assert ds.L8Qssi.sel(sv="E05").item() == 8


@pytest.mark.needs_netcdf
def test_netcdf_preserves_physical_values_without_a_second_scale(tmp_path):
    pytest.importorskip("netCDF4")
    from rinexpy.netcdf import write_dataset

    ds = rp.load(StringIO(_obs3()), useindicators=True)
    path = write_dataset(ds, tmp_path / "scaled.nc", group="OBS")
    for decode in (False, True):
        with xr.open_dataset(path, group="OBS", decode_cf=decode) as restored:
            np.testing.assert_equal(restored.L1C.values, ds.L1C.values)
            assert restored.L1C.attrs["scale_factors"] == "G=10 R=100"


@pytest.mark.parametrize("count", ["", "0"])
def test_system_wide_divisor_with_blank_or_zero_count(count):
    ds = rp.load(StringIO(_obs3(records=[f"G   10  {count:>2}"])), useindicators=True)
    np.testing.assert_equal(ds.S1C.values, [[4.55, 40.5]] * 2)
    assert ds.C1C[0, 0].item() == pytest.approx(2_223_456.789, abs=1e-9)
    np.testing.assert_equal(ds.C1Cssi.values, [[8, np.nan]] * 2)
    assert ds.L1C.attrs["scale_factors"] == "G=10"


@pytest.mark.parametrize("n", [12, 13, 24, 25])
def test_scale_continuation_boundaries_and_later_records(n):
    codes = rp.rinexheader(fixture("obs3.05gage.19o"))["fields"]["C"][:n]
    all_codes = [*codes, "S1C"]
    text = _record("     3.05           OBSERVATION DATA    C", "RINEX VERSION / TYPE")
    for i in range(0, len(all_codes), 13):
        prefix = f"C{len(all_codes):5}" if not i else " " * 6
        text += _record(prefix + " " + " ".join(all_codes[i : i + 13]), "SYS / # / OBS TYPES")
    for i in range(0, n, 12):
        prefix = f"C   10  {n:2}" if not i else " " * 10
        text += _record(prefix + " " + " ".join(codes[i : i + 12]))
    text += _record("C  100   1 S1C") + _record("", "END OF HEADER")
    text += "> 2019 07 19 00 00 00.0000000  0  1\nC03"
    text += "".join(_cell(10.0 * (i + 1)) for i in range(n + 1)) + "\n"
    ds = rp.load(StringIO(text), meas=[codes[0], codes[-1], "S1C"])
    assert ds[codes[0]].item() == 1
    assert ds[codes[-1]].item() == n
    assert ds.S1C.item() == pytest.approx((n + 1) / 10)


def test_leo_observation_scale_factor_preserves_legacy_flags():
    text = _obs2()
    assert rp.rinexheader(StringIO(text))["scale_factors"] == {
        "*": dict.fromkeys(("LA", "L1", "L2"), 10)
    }
    ds = rp.load(StringIO(text), useindicators=True)
    assert ds.LA.item() == pytest.approx(123.4567)
    assert ds.L1.item() == pytest.approx(-345.6789)
    assert ds.LA.attrs["scale_factors"] == "*=10"
    assert ds.LAlli.item() == 1 and ds.LAssi.item() == 6
    assert ds.C1.item() == 21_000_000.0 and ds.CH.item() == 5
    chunk = next(rp.iter_obs_chunks(StringIO(text), chunk_size=1, meas="L2"))
    assert chunk.L2.item() == pytest.approx(3210.0987, abs=1e-12)


@pytest.mark.parametrize("source", [_obs2, _obs3])
def test_compact_numeric_and_text_paths_agree_with_plain_records(tmp_path, source, monkeypatch):
    hatanaka = pytest.importorskip("hatanaka")
    text = source()
    raw = hatanaka.rnx2crx(text.encode("ascii"))
    path = tmp_path / ("sample.19d" if source is _obs2 else "sample.crx")
    path.write_bytes(raw)
    expected = rp.load(StringIO(text), useindicators=True)
    compact = rp.load(path, useindicators=True)
    xr.testing.assert_equal(compact, expected)
    # Exercise pure Python differential reconstruction even with a current
    # native wheel installed. Caller-owned streams stay in this process.
    monkeypatch.setattr(_native, "CrinexSVDecoder", None)
    decoded = rp.load(StringIO(raw.decode("ascii")), useindicators=True)
    xr.testing.assert_equal(decoded, expected)


@pytest.mark.parametrize("filename", ["obs3.01gage.10o", "obs3.05gage.19o"])
def test_unit_factors_in_existing_examples_leave_data_unchanged(filename):
    path = fixture(filename)
    plain = "".join(
        line for line in path.read_text().splitlines(True) if "SYS / SCALE FACTOR" not in line
    )
    actual = rp.load(path, useindicators=True)
    xr.testing.assert_equal(actual, rp.load(StringIO(plain), useindicators=True))
    assert all("scale_factors" not in var.attrs for var in actual.data_vars.values())


@pytest.mark.parametrize(
    "records",
    [
        ["G    0   1 L1C"],
        ["G    3   1 L1C"],
        ["G   10   2 L1C", "R   10   1 L1C"],
        ["G   10   1 L1C C1C"],
        ["G   10   0 L1C"],
        ["G   10   1 L9X"],
        ["G   10   1 L1C", "G  100   1 L1C"],
        ["E   10   0"],
        ["           L1C"],
    ],
)
def test_invalid_declarations_do_not_silently_change_units(records):
    with pytest.raises(ValueError, match="SYS / SCALE FACTOR"):
        rp.load(StringIO(_obs3(records=records)))


def test_scale_changes_inside_an_event_are_not_treated_as_ordinary_observations():
    event3 = ">                              4  1\n" + _record("G  100   1 L1C")
    with pytest.raises(ValueError, match=r"mid-file.*SCALE FACTOR"):
        rp.load(StringIO(_obs3() + event3))
    event2 = " 19  7 19  0  0  1.0000000  4  1\n" + _record(
        "   100     1    L1", "OBS SCALE FACTOR"
    )
    with pytest.raises(ValueError, match=r"mid-file.*SCALE FACTOR"):
        rp.load(StringIO(_obs2() + event2))
