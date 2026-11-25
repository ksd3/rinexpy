"""Tests for the RINEX-2 NAV reader."""

from __future__ import annotations

from datetime import datetime
from io import StringIO

import numpy as np
import pytest
import xarray as xr
from pytest import approx

import rinexpy as rp

from .conftest import fixture


def test_navtime2():
    times = rp.gettime(fixture("ab422100.18n"))
    assert times[0] == datetime(2018, 7, 29, 1, 59, 44)
    assert times[-1] == datetime(2018, 7, 30)


def test_nav2_data():
    nav = rp.load(fixture("ab422100.18n"))
    nav0 = nav.sel(time="2018-07-29T03:59:44").dropna(dim="sv", how="all")
    assert nav0.sv.values.tolist() == ["G18", "G20", "G24", "G27"]

    g20 = nav0.sel(sv="G20")
    expected = [
        5.1321554929e-4,
        6.821210263e-13,
        0.0,
        11,
        -74.125,
        4.944134514e-09,
        0.736990015,
        -3.810971975327e-06,
        4.055858473293e-03,
        1.130439341068e-5,
        5.153679727554e3,
        14384,
        -2.980232238770e-8,
        -2.942741,
        -5.587935447693e-8,
        9.291603197140e-01,
        144.8125,
        2.063514928857,
        -8.198555788471e-09,
        2.935836575092e-10,
        1,
        2012,
        0.0,
        2.0,
        0.0,
        -8.381903171539e-09,
        11,
        9456,
        4,
    ]
    assert g20.to_dataarray().values == approx(expected)


def test_nav2_galileo():
    nav = rp.load(fixture("ceda2100.18e"))
    e18 = nav.sel(sv="E18").dropna(dim="time", how="all")
    assert rp.to_datetime(e18.time) == datetime(2018, 7, 29, 12, 40)


def test_nav2_mangled():
    nav = rp.load(fixture("14601736.18n"))
    times = rp.to_datetime(nav.time)
    assert times == datetime(2018, 6, 22, 8)


def test_nav2_glonass_units():
    """GLONASS positions/velocities should be reported in meters, not km."""
    nav = rp.load(fixture("p1462100.18g"))
    # All position values should have magnitudes typical of meters (1e6+).
    nonzero = nav.X.values[~np.isnan(nav.X.values)]
    if nonzero.size:
        assert np.median(np.abs(nonzero)) > 1e6


def test_nav2_tlim_past_eof():
    nav = rp.load(
        fixture("p1462100.18g"),
        tlim=("2018-07-29T23:45", "2018-07-30"),
    )
    times = rp.to_datetime(nav.time)
    assert times == datetime(2018, 7, 29, 23, 45)


def test_nav2_ionospheric_correction():
    nav = rp.load(fixture("14601736.18n"))
    assert nav.attrs["ionospheric_corr_GPS"] == approx(
        [
            0.4657e-08,
            0.1490e-07,
            -0.5960e-07,
            -0.1192e-06,
            0.8192e05,
            0.9830e05,
            -0.6554e05,
            -0.5243e06,
        ]
    )


@pytest.mark.needs_netcdf
def test_nav2_vs_reference_nc():
    pytest.importorskip("netCDF4")
    truth = xr.open_dataset(fixture("r2all.nc"), group="NAV")
    nav = rp.load(fixture("demo.10n"))
    # The legacy archive predates explicit native time labels.
    truth = truth.assign_coords(time_system=("sv", ["GPS"] * truth.sizes["sv"]))
    assert nav.equals(truth)


def test_nav2_unsorted_time_window():
    # Four ephemerides in ab422100 are broadcast with a clock epoch just
    # before 04:00, after records with later clock epochs.
    fn = fixture("ab422100.18n")
    epoch = datetime(2018, 7, 29, 3, 59, 44)
    window = rp.load(fn, tlim=(epoch, epoch))
    expected = rp.load(fn).sel(time=[epoch]).dropna(dim="sv", how="all")
    assert window.sv.values.tolist() == ["G18", "G20", "G24", "G27"]
    xr.testing.assert_identical(window, expected)


@pytest.mark.parametrize("second", ["12.1", "20.2", "59.9"])
def test_nav2_decimal_tenths_survive_time_filter(second):
    raw = fixture("minimal2.10n").read_text().replace("19  0  0.0", f"19  0 {second}")
    t = datetime(1999, 9, 2, 19, 0, int(second[:2]), int(second[-1]) * 100_000)
    np.testing.assert_array_equal(rp.gettime(StringIO(raw)), np.array([t], "datetime64[ms]"))
    ds = rp.load(StringIO(raw), tlim=(t, t))
    np.testing.assert_array_equal(ds.time.values, np.array([t], "datetime64[ns]"))


def test_nav2_duplicate_epochs_do_not_erase_other_broadcasts():
    data = fixture("minimal2.10n").read_text().splitlines()
    header = "\n".join(data[:2])
    record = "\n".join(data[2:])
    other = record.replace("910000000000D+02", "920000000000D+02")
    later = record.replace("19  0  0.0", "20  0  0.0")
    ds = rp.load(StringIO("\n".join([header, record, other, later])))
    assert ds.sv.values.tolist() == ["G06", "G06_1"]
    np.testing.assert_array_equal(ds.IODE.values, [[91, 92], [91, np.nan]])


@pytest.mark.parametrize("padding", [0, 4, 18, 19])
def test_nav2_omitted_fields_do_not_shift_next_line(padding):
    lines = fixture("minimal2.10n").read_text().splitlines()
    lines[3] = lines[3][:60].ljust(60 + padding)  # Missing M0.
    lines[-1] = lines[-1][:22].ljust(22 + padding)  # Missing FitIntvl.
    nav = rp.load(StringIO("\n".join(lines).replace("D+", "d+").replace("D-", "d-")))
    assert np.isnan(nav.M0.item())
    assert nav.Cuc.item() == approx(4.84101474285e-06)
    assert nav.TransTime.item() == 406800
    assert np.isnan(nav.FitIntvl.item())


def test_nav2_padded_galileo_line():
    lines = fixture("ceda2100.18e").read_text().splitlines()
    padded = "\n".join(line.ljust(79) for line in lines)
    xr.testing.assert_equal(rp.load(StringIO(padded)), rp.load(fixture("ceda2100.18e")))


def test_nav2_resumes_at_next_prn_after_truncated_record(caplog):
    lines = fixture("minimal2.10n").read_text().splitlines()
    text = "\n".join(lines[:-2] + lines[2:])
    nav = rp.load(StringIO(text))
    assert "truncated" in caplog.text
    assert nav.sv.values.tolist() == ["G06"]
    assert nav.TransTime.item() == 406800


def test_navtime2_skips_incomplete_and_merges_padded_dates():
    lines = fixture("minimal2.10n").read_text().splitlines()
    valid = "\n".join(lines[2:])
    padded = valid.replace("99  9  2", "99 09 02")
    truncated = "\n".join(lines[2:4]).replace("19  0", "20  0")
    text = "\n".join([*lines[:2], valid, truncated, padded])
    times = rp.gettime(StringIO(text))
    assert times.dtype == np.dtype("datetime64[ms]")
    np.testing.assert_array_equal(times, rp.load(StringIO(text)).time.values)


def test_nav2_compact_preserves_repeated_original_prn():
    data = fixture("minimal2.10n").read_text().splitlines()
    header = "\n".join(data[:2])
    record = "\n".join(data[2:])
    other = record.replace("910000000000D+02", "920000000000D+02")
    raw = StringIO("\n".join([header, record, other]))
    nav = rp.rinexnav2(raw, records=True)
    assert nav.sizes == {"record": 2}
    assert nav.sv.values.tolist() == ["G06", "G06"]
    assert nav.IODE.values.tolist() == [91, 92]
    assert nav.time.values[0] == nav.time.values[1]


def test_nav2_compact_filtered_empty():
    nav = rp.rinexnav2(
        fixture("p1462100.18g"), records=True, tlim=(datetime(1980, 1, 1), datetime(1980, 1, 2))
    )
    assert nav.sizes == {"record": 0}
    assert nav.X.dims == ("record",)
    assert nav.time.dtype == np.dtype("datetime64[ns]")


def test_direct_nav2_uses_precise_mixed_bounds():
    from rinexpy.nav2 import rinexnav2

    path = fixture("ab422100.18n")
    end = np.datetime64("2018-07-29T03:59:44")
    nav = rinexnav2(path, tlim=("2018-07-29T05:59:44+02:00", end), records=True)
    assert nav.sizes["record"] == 4
    assert (nav.time.values == end).all()
    empty = rinexnav2(path, tlim=("2018-07-29T03:59:44.000000000001", "2018-07-29T03:59:45"))
    assert empty.sizes["time"] == 0


def test_nav2_corrupt_fields_leave_other_broadcasts_usable(caplog):
    lines = fixture("minimal2.10n").read_text().splitlines()
    intact = "\n".join(lines[2:])
    broken = "\n".join([lines[2], lines[3][:60] + "?" * 18 + "\ufffd", *lines[4:]])
    records = [intact] * 130
    for i in (0, 63, 64, 129):
        records[i] = broken
    text = StringIO("\n".join([*lines[:2], *records]))
    nav = rp.rinexnav2(text, records=True)
    assert caplog.text.count("invalid NAV numeric field") == 1
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(nav.M0.values)), [0, 63, 64, 129])
    np.testing.assert_allclose(nav.Cuc.values, 4.84101474285e-06)
    t = nav.time.values[0]
    assert not rp.broadcast_state(nav.isel(record=0), "G06", t)["valid"]
    assert rp.broadcast_state(nav, "G06", t)["valid"]
