"""Standard RINEX 4 record headers and offsets from IGS Tables A33-A41."""

from __future__ import annotations

from datetime import datetime
from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy.nav3 import navtime3, rinexnav3
from rinexpy.nav4 import iter_nav4_records, load_nav4, navtime4, rinexnav4

from .conftest import fixture

_HEADER = (
    "     4.02           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n"
    "                                                            END OF HEADER\n"
)
_EPOCH = "    2024 04 09 02 03 04"


def _file(*blocks: str) -> StringIO:
    return StringIO(_HEADER + "".join(blocks))


def _row(*values: float, prefix: str = "    ") -> str:
    return prefix + "".join(f"{v: .12e}" for v in values) + "\n"


def _eph(sv: str, msg: str, n_lines: int, *, timestamp: str = _EPOCH) -> str:
    return (
        f"> EPH {sv} {msg}\n"
        + _row(1, -2, 3, prefix=sv + timestamp[3:])
        + "".join(_row(i, i + 1, i + 2, i + 3) for i in range(4, 4 * n_lines, 4))
    )


def test_sto_transmission_time_and_offset_polynomial():
    # The epoch line carries a constellation-wide source and three A18 fields.
    text = _file(
        "> STO S   SBAS\n"
        f"{_EPOCH} {'SBUT':18s} {'WAAS':18s} UTC(USNO)\n" + _row(-15, 2.3e-8, -4e-15, 3e-19)
    )
    sto = load_nav4(text)["STO"][0]
    assert sto["system"] == "S"
    assert sto["sv"] is None
    assert sto["epoch"] == datetime(2024, 4, 9, 2, 3, 4)
    assert sto["offset_type"] == "SBUT"
    assert sto["sbas_id"] == "WAAS"
    assert sto["utc_id"] == "UTC(USNO)"
    assert sto["transmission_time_s"] == -15
    assert sto["A0_s"] == 2.3e-8
    assert sto["A1_s_per_s"] == -4e-15
    assert sto["A2_s_per_s2"] == 3e-19


def test_eop_epoch_and_y_share_the_same_numeric_start_column():
    record = (
        "> EOP G24 CNVX\n"
        + _row(-0.12, 1e-4, -2e-6, prefix=_EPOCH)
        + _row(0.3, 2e-4, 3e-6, prefix=" " * 23)
        + _row(604810, -0.12, 1e-4, -2e-6)
    )
    eop = load_nav4(_file(record))["EOP"][0]
    assert eop["sv"] == "G24"
    assert eop["system"] == "G"
    assert eop["PM_X_arcsec"] == -0.12
    assert eop["PM_X_acc_arcsec_per_day2"] == -2e-6
    assert eop["PM_Y_arcsec"] == 0.3
    assert eop["PM_Y_dot_arcsec_per_day"] == 2e-4
    assert eop["PM_Y_acc_arcsec_per_day2"] == 3e-6
    assert eop["transmission_time_s"] == 604810
    assert eop["dUT1_s"] == -0.12


def test_ion_models_are_selected_by_source_and_message():
    first = _row(1, -2, 3, prefix=_EPOCH)
    second = _row(-4, 5, 6, -7)
    text = _file(
        "> ION J01 CNVX JAPN\n" + first + second + _row(8),
        "> ION E03 IFNV\n" + first + _row(12),
        "> ION C19 CNVX\n" + first + second + _row(8, 9),
        "> ION C09 D1D2\n" + first + second + _row(8),
    )
    klob, gal, bdgim, d1d2 = load_nav4(text)["ION"]
    assert klob["model"] == d1d2["model"] == "KLOB"
    assert klob["message_subtype"] == "JAPN"
    assert klob["alpha"] == d1d2["alpha"] == [1, -2, 3, -4]
    assert klob["beta"] == d1d2["beta"] == [5, 6, -7, 8]
    assert gal["model"] == "NEQG"
    assert [gal["a_i0"], gal["a_i1"], gal["a_i2"]] == [1, -2, 3]
    assert gal["disturbance_flags"] == 12
    assert bdgim["model"] == "BDGIM"
    assert bdgim["alpha"] == [1, -2, 3, -4, 5, 6, -7, 8, 9]


def test_ephemeris_true_message_lengths_and_prns():
    records = [("S01", "SBAS", 4), ("R02", "FDMA", 5), ("G03", "CNAV", 9), ("C07", "CNV2", 10)]
    text = _file(*(_eph(*args) for args in records))
    out = load_nav4(text)["EPH"]
    assert len(out) == len(records)
    for record, (sv, msg, count) in zip(out, records, strict=True):
        assert record["system"] == sv[0]
        assert record["sv"] == sv
        assert record["message_type"] == msg
        assert len(record["raw_data"]) == (count * 4 - 1) * 19
        assert float(record["raw_data"][-19:]) == count * 4 - 1


def test_record_boundary_recovery(caplog):
    valid = "> ION E02 IFNV\n" + _row(1, 2, 3, prefix=_EPOCH) + _row(1)
    text = _file(
        _eph("G01", "LNAV", 3),
        valid,
        f"> STO E   IFNV\n{_EPOCH} GAUT\n",  # missing second line
        _eph("R03", "FDMA", 5).replace("R03 2024", "R04 2024"),
        _eph("S01", "SBAS", 4),
        "> BAD X01 FUTR\nignored\n",
        valid,
    )
    out = load_nav4(text)
    assert [record["sv"] for record in out["ION"]] == ["E02", "E02"]
    assert [record["sv"] for record in out["EPH"]] == ["S01"]
    assert not out["STO"]
    assert "skipping invalid" in caplog.text
    assert "inconsistent satellite" in caplog.text


def test_stream_original_order_and_filter_before_decoding(caplog):
    valid = "> ION E02 IFNV\n" + _row(1, 2, 3, prefix=_EPOCH) + _row(1)
    text = _file(valid, _eph("G01", "LNAV", 3), _eph("S01", "SBAS", 4), valid)
    assert [rec["sv"] for rec in iter_nav4_records(text, kinds="ION")] == ["E02", "E02"]
    assert "skipping invalid" not in caplog.text
    assert [rec["type"] for rec in iter_nav4_records(text)] == ["ION", "EPH", "ION"]
    assert "skipping invalid" in caplog.text
    assert list(iter_nav4_records(text, kinds=[])) == []
    with pytest.raises(ValueError, match="unknown NAV 4"):
        list(iter_nav4_records(text, kinds={"NAV"}))


def test_navic_l1nv_regional_klobuchar_and_nequick_n():
    klob = (
        "> ION I10 L1NV KLOB\n"
        + _row(1, prefix=_EPOCH)
        + _row(1, 2, 3, 4)
        + _row(5, 6, 7, 8)
        + _row(50, 110, 0, 50)
    )
    neqn = "> ION I10 L1NV NEQN\n" + _row(2, prefix=_EPOCH)
    for i in range(3):
        neqn += _row(100 + i, -0.3, 0.01, 1)
        neqn += _row(30, 130, -30 + 20 * i, -10 + 20 * i)
    region, nequick = load_nav4(_file(klob, neqn))["ION"]
    assert region["model"] == "KLOB"
    assert region["IODK"] == 1
    assert region["alpha"] == [1, 2, 3, 4]
    assert region["beta"] == [5, 6, 7, 8]
    assert region["longitude_bounds_deg"] == [50, 110]
    assert region["latitude_bounds_deg"] == [0, 50]
    assert nequick["model"] == "NEQN"
    assert nequick["IODN"] == 2
    assert [r["a_i0"] for r in nequick["regions"]] == [100, 101, 102]
    assert nequick["regions"][2]["modip_bounds_deg"] == [10, 30]
    assert nequick["regions"][0]["IDF"] == 1


def test_glonass_lxoc_and_short_navic_record():
    short = "> ION I10 L1NV NEQN\n" + _row(2, prefix=_EPOCH) + _row(1, 2, 3, 4)
    glonass = "> ION R22 LXOC\n" + _row(1, 141, 5, prefix=_EPOCH)
    records = load_nav4(_file(short, glonass))["ION"]
    assert len(records) == 1
    record = records[0]
    assert record["model"] == "LXOC"
    assert (record["c_A"], record["c_F10_7"], record["c_Ap"]) == (1, 141, 5)


def test_ephemeris_dense_and_record_views():
    examples = [
        ("G03", "LNAV", 8),
        ("E12", "INAV", 8),
        ("E12", "FNAV", 8),
        ("S10", "SBAS", 4),
        ("R09", "FDMA", 5),
        ("I03", "LNAV", 8),
        ("C07", "D1", 8),
        ("C09", "D2", 8),
        ("J01", "LNAV", 8),
    ]
    text = _file(*(_eph(*example) for example in examples))
    dense = rinexnav4(text)
    assert dense.sizes == {"sv": len(examples), "time": 1}
    assert dense.attrs["version"] == 4.02
    assert dense.message_type.sel(sv="E12").item() == "INAV"
    assert dense.message_type.sel(sv="E12_1").item() == "FNAV"
    assert dense.IODE.sel(sv="G03").item() == 4
    assert dense.IODnav.sel(sv="E12").item() == 4
    assert dense.X.sel(sv="S10").item() == 4_000
    assert dense.dZ2.sel(sv="R09").item() == 14_000
    assert dense.HealthFlags.sel(sv="R09").item() == 19
    assert dense.IRNWeek.sel(sv="I03").item() == 22
    assert dense.BDTWeek.sel(sv="C07").item() == 22
    assert dense.AODC.sel(sv="C09").item() == 29
    assert dense.GPSWeek.sel(sv="J01").item() == 22
    assert np.isnan(dense.X.sel(sv="G03").item())
    compact = rinexnav4(text, records=True)
    assert compact.sizes == {"record": len(examples)}
    assert compact.sv.values.tolist() == [sv for sv, _, _ in examples]
    assert compact.message_type.values.tolist() == [msg for _, msg, _ in examples]
    scales = ["GPS", "GAL", "GAL", "GPS", "GLO", "IRN", "BDT", "BDT", "QZS"]
    assert compact.time_system.values.tolist() == scales
    assert dense.time_system.sel(sv="E12_1").item() == "GAL"
    assert "time_system" not in compact.attrs and "time_system" not in dense.attrs
    gps = rinexnav4(text, use={"G", "S"}, records=True)
    assert gps.attrs["time_system"] == "GPS"
    assert gps.time_system.values.tolist() == ["GPS", "GPS"]
    xr.testing.assert_identical(rinexnav3(text), dense)


def test_nav4_filters_exclude_system_messages_and_unsupported_data(caplog):
    later = _EPOCH.replace("02 03 04", "02 04 04")
    text = _file(
        _eph("G03", "LNAV", 8, timestamp=later),
        _eph("E01", "FNAV", 8),
        _eph("E01", "INAV", 8),
        _eph("G03", "FUTR", 9, timestamp=later.replace("02 04", "04 04")),
        "> STO G01 LNAV\n    2026 01 01 00 00 00 GPUT\n" + _row(1, 2, 3, 4),
    )
    epoch = datetime(2024, 4, 9, 2, 3, 4)
    filtered = rinexnav4(text, use={"E"}, message_types="INAV", tlim=(epoch, epoch))
    assert filtered.sv.values.tolist() == ["E01"]
    assert filtered.message_type.item() == "INAV"
    assert "no dataset layout" not in caplog.text
    dense = rinexnav4(text)
    assert dense.message_type.isel(time=0).sel(sv="G03").item() == ""
    assert "no dataset layout" in caplog.text
    assert navtime4(text).dtype == np.dtype("datetime64[ms]")
    np.testing.assert_array_equal(navtime4(text), dense.time.values)
    np.testing.assert_array_equal(navtime3(text), dense.time.values)
    assert len(load_nav4(text)["EPH"]) == 4
    assert rinexnav4(text, use={"J"}).sizes == {"time": 0, "sv": 0}
    assert rinexnav4(text, records=True, use={"J"}).sizes == {"record": 0}


def test_nav4_dataset_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="RINEX 4 navigation"):
        rinexnav4(fixture("demo_nav3.17n"))
    with pytest.raises(ValueError, match="RINEX 4 navigation"):
        navtime4(fixture("demo_nav3.17n"))
    with pytest.raises(ValueError, match="unknown EPH message"):
        rinexnav4(_file(), message_types="INVA")


@pytest.mark.needs_netcdf
@pytest.mark.parametrize("records", [True, False])
def test_nav4_message_type_netcdf(tmp_path, records):
    pytest.importorskip("netCDF4")
    text = _file(
        _eph("E12", "FNAV", 8),
        _eph("E12", "INAV", 8),
        _eph("R01", "FDMA", 5, timestamp=_EPOCH.replace("02 03", "02 04")),
    )
    nav = rinexnav4(text, records=records)
    out = tmp_path / "mixed.nc"
    nav.to_netcdf(out, group="NAV")
    with xr.open_dataset(out, group="NAV") as disk:
        xr.testing.assert_equal(disk, nav)


@pytest.mark.parametrize("sv", ["G04", "J02"])
def test_gps_qzss_cnav_layouts_are_distinct_from_lnav(sv):
    text = _file(_eph(sv, "LNAV", 8), _eph(sv, "CNAV", 9), _eph(sv, "CNV2", 10))
    nav = rinexnav4(text, records=True)
    assert nav.message_type.values.tolist() == ["LNAV", "CNAV", "CNV2"]
    np.testing.assert_array_equal(nav.IODE, [4, np.nan, np.nan])
    np.testing.assert_array_equal(nav.ADot, [np.nan, 4, 4])
    np.testing.assert_array_equal(nav.Top, [np.nan, 12, 12])
    np.testing.assert_array_equal(nav.Toe, [12, np.nan, np.nan])
    np.testing.assert_array_equal(nav.DeltaNDot, [np.nan, 21, 21])
    np.testing.assert_array_equal(nav.URAI_NED0, [np.nan, 22, 22])
    np.testing.assert_array_equal(nav.URAI_ED, [np.nan, 24, 24])
    np.testing.assert_array_equal(nav.URAI_NED2, [np.nan, 27, 27])
    np.testing.assert_array_equal(nav.ISC_L5Q5, [np.nan, 31, 31])
    np.testing.assert_array_equal(nav.ISC_L1Cp, [np.nan, np.nan, 33])
    np.testing.assert_array_equal(nav.TransTime, [28, 32, 36])
    np.testing.assert_array_equal(nav.WnOp, [np.nan, 33, 37])
    np.testing.assert_array_equal(nav.CNAVFlags, [np.nan, 34, 38])
    assert "" not in nav.data_vars


def test_cnav_blanks_are_not_zeros_and_legacy_writer_does_not_discard_them(tmp_path):
    from rinexpy.nav_writer import write_nav3

    lines = _eph("J02", "CNV2", 10).splitlines()
    lines[-1] = _row(180000, 2010).rstrip()  # no status flags
    lines[-2] = "    " + " " * 19 + f"{0: .12E}"
    nav = rinexnav4(_file("\n".join(lines)))
    assert np.isnan(nav.CNAVFlags.item())
    assert np.isnan(nav.ISC_L1Cd.item())
    assert nav.ISC_L1Cp.item() == 0
    assert nav.WnOp.item() == 2010
    with pytest.raises(ValueError, match="CNV2"):
        write_nav3(nav, tmp_path / "legacy.rnx")


def test_beidou_modern_delays_and_week_are_not_gps_cnav2_fields():
    text = _file(
        _eph("C20", "CNV1", 10),
        _eph("C20", "CNV2", 10),
        _eph("C20", "CNV3", 9),
        _eph("G20", "CNV2", 10),
    )
    nav = rinexnav4(text, records=True)
    np.testing.assert_array_equal(nav.Toe, [12, 12, 12, np.nan])
    np.testing.assert_array_equal(nav.SatType, [22, 22, 22, np.nan])
    np.testing.assert_array_equal(nav.Top, [23, 23, 23, 12])
    np.testing.assert_array_equal(nav.SISAI_oe, [24, 24, 24, np.nan])
    np.testing.assert_array_equal(nav.ISC_B1Cd, [28, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(nav.ISC_B2ad, [np.nan, 29, np.nan, np.nan])
    np.testing.assert_array_equal(nav.TGD_B1Cp, [30, 30, np.nan, np.nan])
    np.testing.assert_array_equal(nav.TGD_B2ap, [31, 31, np.nan, np.nan])
    np.testing.assert_array_equal(nav.TGD_B2bI, [np.nan, np.nan, 31, np.nan])
    np.testing.assert_array_equal(nav.SISMAI, [32, 32, 28, np.nan])
    np.testing.assert_array_equal(nav.IntegrityFlags, [34, 34, 30, np.nan])
    np.testing.assert_array_equal(nav.IODC, [35, 35, np.nan, np.nan])
    np.testing.assert_array_equal(nav.TransTime, [36, 36, 32, 36])
    np.testing.assert_array_equal(nav.IODE, [39, 39, np.nan, np.nan])
    np.testing.assert_array_equal(nav.WnOp, [np.nan, np.nan, np.nan, 37])
    only = rinexnav4(text, message_types="CNV3")
    assert "IODE" not in only
    assert "IODC" not in only


def test_glonass_cdma_phase_centers_and_clock_terms():
    text = _file(_eph("R02", "L1OC", 9), _eph("R02", "L3OC", 9), _eph("R02", "FDMA", 5))
    nav = rinexnav4(text, records=True)
    np.testing.assert_array_equal(nav.SVclockDriftRate, [3, 3, np.nan])
    np.testing.assert_array_equal(nav.X, [4000] * 3)
    np.testing.assert_array_equal(nav.dY, [9000] * 3)
    np.testing.assert_array_equal(nav.dZ2, [14000] * 3)
    np.testing.assert_array_equal(nav.DataValidity, [11, 11, np.nan])
    np.testing.assert_array_equal(nav.TGD_L2OCp, [15, np.nan, np.nan])
    np.testing.assert_array_equal(nav.ISC_L3OCp, [np.nan, 15, np.nan])
    np.testing.assert_array_equal(nav.AODE_days, [18, 18, np.nan])
    np.testing.assert_array_equal(nav.YawAngle, [24, 24, np.nan])
    np.testing.assert_array_equal(nav.AngularRate, [26, 26, np.nan])
    np.testing.assert_array_equal(nav.PCX, [29, 29, np.nan])
    np.testing.assert_array_equal(nav.PCZ, [31, 31, np.nan])
    np.testing.assert_array_equal(nav.URAI_orb, [32, 32, np.nan])
    np.testing.assert_array_equal(nav.TransTime, [35, 35, np.nan])


@pytest.mark.parametrize("rsf", [0, 1])
def test_navic_reference_signal_flag_and_optional_delays(rsf):
    lines = _eph("I10", "L1NV", 9).splitlines()
    lines[-4] = _row(20, 21).rstrip() + " " * 19 + f"{rsf: .12E}"
    lines[-3] = _row(24, 25).rstrip() + " " * 19 * rsf + f"{26 + rsf: .12E}"
    lines[-2] = "    " + " " * 38 * rsf + _row(28 + 2 * rsf, 29 + 2 * rsf)[4:].rstrip()
    lines[-1] = _row(32).rstrip()
    nav = rinexnav4(_file("\n".join(lines)))
    assert nav.IODEC.item() == 12
    assert nav.IDOT.item() == 20
    assert nav.DeltaNDot.item() == 21
    assert nav.RSF.item() == rsf
    assert nav.URAI.item() == 24
    assert nav.TransTime.item() == 32
    if rsf:
        assert np.isnan(nav.TGD_L1P_L5.item())
        assert np.isnan(nav.ISC_S_L1P.item())
        assert np.isnan(nav.ISC_L1D_L1P.item())
        assert nav.TGD_S_L5.item() == 27
        assert nav.ISC_L1P_S.item() == 30
        assert nav.ISC_L1D_S.item() == 31
    else:
        assert np.isnan(nav.TGD_S_L5.item())
        assert np.isnan(nav.ISC_L1P_S.item())
        assert np.isnan(nav.ISC_L1D_S.item())
        assert nav.TGD_L1P_L5.item() == 26
        assert nav.ISC_S_L1P.item() == 28
        assert nav.ISC_L1D_L1P.item() == 29


@pytest.mark.parametrize("reader", [rinexnav3, rinexnav4])
def test_direct_nav4_normalizes_bounds_for_both_entry_points(reader):
    text = _file(_eph("E12", "INAV", 8))
    dt = np.datetime64("2024-04-09T02:03:04")
    nav = reader(text, tlim=("2024-04-09T03:03:04+01:00", dt))
    assert nav.sizes["time"] == 1
    assert nav.time.values[0] == dt
    empty = reader(text, tlim=("2024-04-09T02:03:04.000000000001", "2024-04-09T03"))
    assert empty.sizes["time"] == 0


def test_single_message_layout_preserves_columns_units_and_duplicate_records():
    raw = _file(*(_eph("R02", "L1OC", 9) for _ in range(40)))
    nav = rinexnav4(raw, records=True)
    assert nav.sizes == {"record": 40}
    assert "" not in nav
    assert np.unique(nav.time.values).size == 1
    assert nav.message_type.values.tolist() == ["L1OC"] * 40
    assert nav.sv.values.tolist() == ["R02"] * 40
    np.testing.assert_array_equal(nav.X.values, [4000.0] * 40)
    np.testing.assert_array_equal(nav.PCX.values, [29.0] * 40)
    nav.X.values[0] = 123.0
    assert nav.X.values[1] == 4000.0
    assert nav.Y.values[0] == 8000.0
