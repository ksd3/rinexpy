"""Tests for the RINEX-3 NAV reader."""

from __future__ import annotations

from datetime import datetime
from io import StringIO

import numpy as np
import pytest
import xarray as xr
from pytest import approx

import rinexpy as rp

from .conftest import fixture


def test_nav3_header():
    hdr = rp.rinexheader(fixture("demo_nav3.17n"))
    assert hdr["IONOSPHERIC CORR"]["GPSA"] == approx(
        [1.1176e-08, -1.4901e-08, -5.9605e-08, 1.1921e-07]
    )
    assert hdr["TIME SYSTEM CORR"]["GPUT"] == approx(
        [-3.7252902985e-09, -1.065814104e-14, 61440, 1976]
    )


def test_nav3_time():
    times = rp.gettime(fixture("VILL00ESP_R_20181700000_01D_MN.rnx.gz"))
    assert times[0] == datetime(2018, 4, 24, 8)
    assert times[-1] == datetime(2018, 6, 20, 22)


def test_nav3_tlim_past_eof():
    nav = rp.load(
        fixture("CEDA00USA_R_20182100000_01D_MN.rnx.gz"),
        tlim=("2018-07-29T23", "2018-07-29T23:30"),
    )
    times = rp.to_datetime(nav.time)
    assert times == datetime(2018, 7, 29, 23)


def test_nav3_spare_filled():
    nav = rp.load(fixture("spare_filled_nav3.rnx"))
    g01 = nav.sel(sv="G01").dropna(dim="time", how="all")
    assert g01.time.size == 2
    assert (g01["FitIntvl"] == approx([4.0, 4.0])).all()


def test_nav3_mixed_systems():
    nav = rp.load(
        fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz"),
        tlim=(datetime(2018, 7, 28, 21), datetime(2018, 7, 28, 23)),
    )
    e04 = nav.sel(sv="E04").dropna(dim="time", how="all")
    e04_dup = nav.sel(sv="E04_1").dropna(dim="time", how="all")
    assert e04["TransTime"].values.tolist() != e04_dup["TransTime"].values.tolist()
    assert isinstance(nav, xr.Dataset)
    assert set(nav.svtype) == {"C", "E", "G", "R"}
    times = rp.to_datetime(nav.time)
    assert times.size == 15


def test_nav3_mixed_full():
    nav = rp.load(fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz"))
    expected_subset = {"C06", "E04", "G01", "R01"}
    assert expected_subset.issubset(set(nav.sv.values))


def test_nav3_ionospheric_corr_gps():
    nav = rp.load(fixture("demo_nav3.17n"))
    assert nav.attrs["ionospheric_corr_GPS"] == approx(
        [
            1.1176e-08,
            -1.4901e-08,
            -5.9605e-08,
            1.1921e-07,
            9.8304e04,
            -1.1469e05,
            -1.9661e05,
            7.2090e05,
        ]
    )


def test_nav3_ionospheric_corr_gal():
    nav = rp.load(fixture("galileo3.15n"))
    assert nav.attrs["ionospheric_corr_GAL"] == approx([0.1248e03, 0.5039, 0.2377e-01])


def test_nav3_galileo_nonspare_fields_complete():
    """The Galileo sample carries every field except trailing spare slots."""
    nav = rp.load(fixture("BRDC00IGS_R_20201360000_01D_MN.rnx"), use="E")
    df = nav.to_dataframe()
    non_spare = [c for c in df.columns if not c.startswith("spare")]
    assert df[non_spare].isna().sum().sum() == 0


def test_nav3_missing_trailing_field():
    nav = rp.load(fixture("BRDM00DLR_R_20130010000_01D_MN.rnx"), use="J")
    assert nav.to_dataframe()["FitIntvl"].to_list() == [0.0, 0.0]


@pytest.mark.parametrize(
    "rfn, ncfn",
    [
        ("demo_nav3.17n", "demo_nav3.17n.nc"),
        ("demo_nav3.10n", "demo_nav3.10n.nc"),
        ("qzss_nav3.14n", "qzss_nav3.14n.nc"),
    ],
)
def test_nav3_vs_reference_nc(rfn, ncfn):
    """Compare to upstream-georinex-emitted reference NetCDF.

    The reference files were emitted by an older georinex that left fields
    not present in a record as NaN. Some optional fields retain a legacy
    zero default. We therefore skip ``spare*`` and ``FitIntvl``
    in the per-variable check.
    """
    pytest.importorskip("netCDF4")
    truth = rp.load(fixture(ncfn))
    # The legacy archives predate explicit native time labels. SBAS uses GPS.
    tag = "QZS" if rfn == "qzss_nav3.14n" else "GPS"
    truth = truth.assign_coords(time_system=("sv", [tag] * truth.sizes["sv"]))
    nav = rp.load(fixture(rfn))
    skip = {"FitIntvl"}
    for v in nav.data_vars:
        if v.startswith("spare") or v in skip:
            continue
        assert truth[v].equals(nav[v]), f"mismatch on {v}"


def _nav_text(*records: str, version=3.04) -> StringIO:
    header = (
        f"{version:9.2f}           NAVIGATION DATA     M (MIXED)           RINEX VERSION / TYPE\n"
        "                                                            END OF HEADER\n"
    )
    return StringIO(header + "\n".join(records))


def _orbit(sv: str, *rows: list[float | None]) -> str:
    def cells(values):
        return "".join(" " * 19 if v is None else f"{v: .12E}" for v in values)

    lines = [f"{sv} 2026 05 29 02 00 00" + cells([1, -2, 3])]
    lines.extend("    " + cells(values) for values in rows)
    return "\n".join(lines)


@pytest.mark.parametrize("fifth", [[20, 655], [20, None, 655], [20, 0, 655, 0]])
@pytest.mark.parametrize("seventh", [[40], [40, 41], [40, 41, 42, 43]])
def test_nav3_beidou_spares_do_not_shift_biases(fifth, seventh):
    record = _orbit("C07", *([[1, 2, 3, 4]] * 4), fifth, [2, 0, 32, -33], seventh)
    nav = rp.load(_nav_text(record.replace("E+", "d+")))
    assert nav.BDTWeek.item() == 655
    assert nav.SVacc.item() == 2
    assert nav.SatH1.item() == 0
    assert nav.TGD1.item() == 32
    assert nav.TGD2.item() == -33
    assert nav.TransTime.item() == 40
    assert nav.AODC.item() == (41 if len(seventh) > 1 else 0)


def test_nav3_incomplete_record_does_not_swallow_following_satellite(caplog):
    incomplete = _orbit("G01", [1, 2, 3, 4])
    valid = _orbit("R01", [10, -2, 3, 1], [-11, 5, -1, -5], [12, -3, 0, 1])
    ds = rp.load(_nav_text(incomplete, valid))
    assert "truncated" in caplog.text
    assert ds.sv.values.tolist() == ["R01"]
    assert ds.X.item() == 10_000
    assert ds.dY.item() == 5_000
    assert ds.dY2.item() == -1_000
    assert ds.FreqNum.item() == -5


def test_nav3_batch_handles_partial_blanks_and_one_bad_cell(caplog):
    valid = _orbit("G01", *([[1, 2, 3, 4]] * 6), [40])
    bad = valid.replace("G01", "G02").replace("-2.000000000000E+00", "x" * 19)
    bad = bad.replace(" 4.000000000000E+00\n", "      \n", 1)
    ds = rp.load(_nav_text(valid, bad))
    assert "invalid NAV numeric field" in caplog.text
    np.testing.assert_array_equal(ds.SVclockDrift.values, [[-2, np.nan]])
    np.testing.assert_array_equal(ds.M0.values, [[4, np.nan]])
    np.testing.assert_array_equal(ds.Cuc.values, [[1, 1]])
    np.testing.assert_array_equal(ds.FitIntvl.values, [[0, 0]])
    assert np.isnan(ds.spare0.values).all()


def test_nav3_empty_filter_preserves_datetime_coordinate():
    ds = rp.load(fixture("demo_nav3.17n"), use="R")
    assert ds.time.dtype == np.dtype("datetime64[ns]")
    assert ds.sizes == {"time": 0, "sv": 0}


@pytest.mark.parametrize("pad", [False, True])
def test_nav3_navic_week_and_broadcast_fields(pad):
    # RINEX 3.05 Tables A18/A19. Orbit rows 5 and 6 both end in a spare.
    record = _orbit(
        "I01", *([[1, 2, 3, 4]] * 4), [-4.8e-10, None, 1786], [11.3, 1, -4.2e-9], [172800]
    )
    if pad:
        record = "\n".join(line.ljust(80) for line in record.splitlines())
    ds = rp.load(_nav_text(record, version=3.05))
    assert ds.IDOT.item() == -4.8e-10
    assert ds.IRNWeek.item() == 1786
    assert "BDTWeek" not in ds
    assert ds.URA.item() == 11.3
    assert ds.health.item() == 1
    assert ds.TGD.item() == -4.2e-9
    assert ds.TransTime.item() == 172800


@pytest.mark.parametrize("version", [3.04, 3.05])
def test_nav3_extended_glonass_broadcasts(version):
    core = [[10, -2, 3, 1], [-11, 5, -1, -5], [12, -3, 0, 1]]
    extended = _orbit("R01", *core, [179, 8.38e-9, 2, 3])
    blank = _orbit("R02", *core, [None, 999999999.999, 15, None])
    legacy = _orbit("R03", *core)
    ds = rp.load(_nav_text(extended, blank, legacy, version=version))
    assert ds.sv.values.tolist() == ["R01", "R02", "R03"]
    np.testing.assert_array_equal(ds.X.values, [[10_000] * 3])
    if version == 3.04:
        assert "StatusFlags" not in ds
    else:
        np.testing.assert_array_equal(ds.StatusFlags.values, [[179, np.nan, np.nan]])
        np.testing.assert_array_equal(ds.DeltaTauN.values, [[8.38e-9, 999999999.999, np.nan]])
        np.testing.assert_array_equal(ds.URAI.values, [[2, 15, np.nan]])
        np.testing.assert_array_equal(ds.HealthFlags.values, [[3, np.nan, np.nan]])


def test_navtime3_matches_filtered_truncated_records():
    first = _orbit("R01", *([[1, 2, 3, -1]] * 3))
    duplicate = first.replace("R01", "R02").replace("05 29 02", " 5 29  2")
    truncated = _orbit("G09", [1, 2, 3, 4]).replace("02 00 00", "03 00 00")
    later = first.replace("02 00 00", "04 00 00")
    text = _nav_text(later, truncated, first, duplicate)
    times = rp.gettime(text)
    assert times.dtype == np.dtype("datetime64[ms]")
    np.testing.assert_array_equal(times, rp.load(text).time.values)


def test_nav3_compact_mixed_file_order_and_filtering():
    glo = _orbit("R01", [10, 2, 3, 0], [14, 5, 6, -5], [17, 8, 9, 0])
    gal = _orbit("E12", *([[1, 2, 3, 4]] * 6), [121])
    second = gal.replace("1.210000000000E+02", "1.220000000000E+02")
    later = glo.replace("02 00 00", "03 00 00")
    text = _nav_text(later, gal, glo, second)

    nav = rp.rinexnav3(text, records=True)
    assert nav.sizes == {"record": 4}
    assert nav.sv.values.tolist() == ["R01", "E12", "R01", "E12"]
    assert nav.attrs["svtype"] == rp.rinexnav3(text).attrs["svtype"] == ["R", "E"]
    assert nav.time.values[0] > nav.time.values[1]
    np.testing.assert_array_equal(nav.TransTime.values, [np.nan, 121, np.nan, 122])
    np.testing.assert_array_equal(nav.X.values, [10_000, np.nan, 10_000, np.nan])
    epoch = datetime(2026, 5, 29, 2)
    selected = rp.rinexnav3(text, records=True, use={"E"}, tlim=(epoch, epoch))
    assert selected.TransTime.values.tolist() == [121, 122]
    assert selected.attrs["svtype"] == ["E"]
    assert "X" not in selected
    empty = rp.rinexnav3(text, records=True, use={"J"})
    assert empty.sizes == {"record": 0}


def test_nav3_compact_matches_dense_for_every_elko_field():
    fn = fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz")
    dense = rp.rinexnav3(fn)
    compact = rp.rinexnav3(fn, records=True)
    assert compact.sizes == {"record": 2118}
    assert compact.nbytes < dense.nbytes / 8
    assert set(compact.data_vars) == set(dense.data_vars)

    # Recreate the dense layout's duplicate labels in file order.
    counts = {}
    labels = []
    for t, sv in zip(compact.time.values, compact.sv.values, strict=True):
        n = counts.get((sv, t), 0)
        labels.append(f"{sv}_{n}" if n else sv)
        counts[sv, t] = n + 1
    matched = dense.sel(
        time=xr.DataArray(compact.time.values, dims="record"),
        sv=xr.DataArray(labels, dims="record"),
    )
    for field in compact.data_vars:
        np.testing.assert_array_equal(compact[field].values, matched[field].values)


def test_direct_nav3_normalizes_bounds_before_reading():
    from rinexpy.nav3 import rinexnav3

    path = fixture("demo_nav3.17n")
    nav = rinexnav3(path, tlim=("2017-11-16T22:00:00-02:00", "2017-11-17T00:00:00Z"))
    assert nav.sizes["time"] == 1
    assert nav.time.values[0] == np.datetime64("2017-11-17T00")
    with pytest.raises(ValueError, match="stop time"):
        rinexnav3(path, tlim=("2017-11-17T00:00:00.000000000001", "2017-11-17T00:00:00"))


@pytest.mark.parametrize("version", [3.04, 3.05, 4.0])
def test_glonass_unknown_channel_is_distinct_from_real_zero(version):
    records = []
    for sv, channel in (("R01", None), ("R02", 0), ("R03", -5), ("R04", 999)):
        record = _orbit(sv, [10, 2, 3, 0], [14, 5, 6, channel], [17, 8, 9, 0])
        record = record.replace(f"{999: .12E}", "?" * 19)
        if version >= 3.05:
            record += "\n    " + f"{179: .12E}"
        if version >= 4:
            record = f"> EPH {sv} FDMA\n" + record
        records.append(record)
    nav = rp.rinexnav3(_nav_text(*records, version=version))
    np.testing.assert_array_equal(nav.FreqNum.values, [[np.nan, 0, -5, np.nan]])


@pytest.mark.parametrize("version", [3.04, 4.0])
def test_transmission_time_zero_is_distinct_from_absent_or_unknown(version, tmp_path):
    from rinexpy.nav_writer import write_nav3

    records = []
    for sv, field in (("G01", None), ("G02", 0), ("G03", 999999999.999)):
        record = _orbit(sv, *([[1, 2, 3, 4]] * 5), [2, field, field, 3], [field, 4])
        if version >= 4:
            record = f"> EPH {sv} LNAV\n" + record
        records.append(record)
    nav = rp.rinexnav3(_nav_text(*records, version=version), records=True)
    for name in ("TransTime", "health", "TGD"):
        np.testing.assert_array_equal(nav[name], [np.nan, 0, 999999999.999])

    # Missing columns should stay unknown, even if the entire field was dropped.
    out = write_nav3(nav.drop_vars("TransTime"), tmp_path / "trimmed.rnx")
    reread = rp.rinexnav3(out, records=True)
    assert np.isnan(reread.TransTime.values).all()
    np.testing.assert_array_equal(reread.health.values, nav.health.values)


def test_nav3_corrupt_unicode_cell_does_not_shift_buffered_rows():
    rows = [[10, 2, 3, 0], [14, 5, 6, -5], [17, 8, 9, 0]]
    damaged = _orbit("R01", *rows).replace(f"{-5: .12E}", "?" * 18 + "\ufffd")
    valid = _orbit("R02", *rows)
    nav = rp.rinexnav3(_nav_text(damaged, valid), records=True)
    np.testing.assert_array_equal(nav.FreqNum, [np.nan, -5])
    np.testing.assert_array_equal(nav.Z, [17_000, 17_000])
    np.testing.assert_array_equal(nav.X, [10_000, 10_000])


def test_nav3_invalid_cells_retry_only_their_blocks(caplog):
    good = _orbit("G01", *([[1, 2, 3, 4]] * 6), [40])
    rows = [good] * 193
    rows[63] = good.replace(f"{-2: .12E}", "x" * 19)
    rows[64] = good.replace(f"{40: .12E}", "!" * 19)
    rows[-1] = good.replace(f"{-2: .12E}", "?" * 19)
    nav = rp.rinexnav3(_nav_text(*rows), records=True)
    drift = np.full(len(rows), -2.0)
    drift[[63, -1]] = np.nan
    sent = np.full(len(rows), 40.0)
    sent[64] = np.nan
    np.testing.assert_array_equal(nav.SVclockDrift, drift)
    np.testing.assert_array_equal(nav.TransTime, sent)
    assert caplog.text.count("invalid NAV numeric field") == 1


@pytest.mark.parametrize("version", [3.04, 3.05, 4.0])
def test_glonass_message_frame_zero_is_distinct_from_unknown(version, tmp_path):
    from rinexpy.nav_writer import write_nav3

    records = []
    for sv, frame in (("R01", " " * 19), ("R02", f"{0: .12E}"), ("R03", "?" * 19)):
        record = _orbit(sv, [10, 2, 3, 0], [14, 5, 6, 2], [17, 8, 9, 0])
        record = record[:61] + frame + record[80:]
        if version >= 3.05:
            record += "\n    " + f"{179: .12E}"
        if version >= 4:
            record = f"> EPH {sv} FDMA\n" + record
        records.append(record)
    nav = rp.rinexnav3(_nav_text(*records, version=version), records=True)
    np.testing.assert_array_equal(nav.MessageFrameTime.values, [np.nan, 0, np.nan])
    out = write_nav3(nav.drop_vars("MessageFrameTime"), tmp_path / "trimmed.rnx")
    assert np.isnan(rp.rinexnav3(out).MessageFrameTime.values).all()


@pytest.mark.parametrize("version", [3.04, 3.05, 4.0])
def test_incomplete_glonass_motion_does_not_invent_zeroes(version, tmp_path):
    from rinexpy.nav_writer import write_nav3

    record = _orbit("R01", [None, 2, 0, 0], [14, 999, 6, 2], [17, 8, None, 0])
    record = record.replace(f"{999: .12E}", "?" * 19).replace(f"{-2: .12E}", " " * 19)
    if version >= 3.05:
        record += "\n    " + f"{179: .12E}"
    if version >= 4:
        record = "> EPH R01 FDMA\n" + record
    nav = rp.rinexnav3(_nav_text(record, version=version), records=True)
    path = write_nav3(nav.drop_vars("dZ2"), tmp_path / "incomplete.rnx")
    for dataset in (nav, rp.rinexnav3(path, records=True)):
        for field in ("X", "dY", "dZ2", "SVrelFreqBias"):
            assert np.isnan(dataset[field].item())
        assert dataset.dX2.item() == 0
        assert dataset.health.item() == 0


@pytest.mark.parametrize("version", [3.04, 4.02])
@pytest.mark.parametrize(
    ("field", "line", "start"),
    [
        ("SVclockBias", 0, 23),
        ("SVclockDrift", 0, 42),
        ("SVclockDriftRate", 0, 61),
        ("M0", 1, 61),
        ("Toe", 3, 4),
        ("GPSWeek", 5, 42),
    ],
)
def test_missing_model_input_cannot_become_a_valid_zero(tmp_path, version, field, line, start):
    from rinexpy.nav_writer import write_nav3

    source = rp.rinexnav(fixture("demo.10n")).sel(sv=["G13"])
    path = write_nav3(source, tmp_path / "gps.rnx")
    good = path.read_text().split("END OF HEADER\n", 1)[1]
    prefix = "> EPH G13 LNAV\n" if version >= 4 else ""
    blocks = []
    for cell in (" " * 19, "?" * 19):
        lines = good.splitlines()
        lines[line] = lines[line][:start] + cell + lines[line][start + 19 :]
        blocks.append(prefix + "\n".join(lines))
    blocks.append(prefix + good.rstrip("\n"))
    nav = rp.rinexnav3(_nav_text(*blocks, version=version), records=True)
    assert np.isnan(nav[field].values[:2]).all()
    assert nav[field].values[2] == source[field].item()
    epoch = nav.time.values[0]
    damaged = nav.isel(record=[0, 1])
    assert not rp.broadcast_state(damaged, "G13", epoch, healthy_only=False)["valid"]
    intact = rp.broadcast_state(source, "G13", epoch)
    selected = rp.broadcast_state(nav, "G13", epoch)
    assert selected["valid"]
    np.testing.assert_array_equal(selected["position_m"], intact["position_m"])
    assert selected["clock_bias_s"] == intact["clock_bias_s"]


def test_missing_orbit_column_remains_unknown_across_nav3_write(tmp_path):
    from rinexpy.nav_writer import write_nav3

    source = rp.rinexnav(fixture("demo.10n")).drop_vars(["M0", "SVclockDrift"])
    disk = rp.rinexnav(write_nav3(source, tmp_path / "gaps.rnx"))
    assert np.isnan(disk.M0.values).all() and np.isnan(disk.SVclockDrift.values).all()
    assert not rp.broadcast_state(disk, "G13", disk.time.values)["valid"].any()


@pytest.mark.parametrize("version", [3.05, 4.02])
@pytest.mark.parametrize("records", [False, True])
@pytest.mark.parametrize(
    ("sv", "message", "fields"),
    [
        ("E07", "INAV", ("BGDe5a", "BGDe5b")),
        ("E08", "FNAV", ("BGDe5a", "BGDe5b")),
        ("C07", "D1", ("TGD1", "TGD2")),
    ],
)
def test_nav_group_delay_blanks_are_distinct_from_transmitted_zero(
    version, records, sv, message, fields
):
    def source(first, second):
        row = _orbit(sv, *([[1, 2, 3, 4]] * 4), [20, None, 655, 0], [2, 0, first, second], [40])
        if version >= 4:
            row = f"> EPH {sv} {message}\n{row}"
        return row

    for record in (source(None, None), source(4.1, None).replace(" 4.100000000000E+00", "x" * 19)):
        ds = rp.load(_nav_text(record, version=version), records=records)
        assert all(np.isnan(ds[field].item()) for field in fields)
        if sv.startswith("E"):
            assert np.isnan(ds.DataSrc.item())
    zero = rp.load(_nav_text(source(0, 0), version=version), records=records)
    assert all(zero[field].item() == 0 for field in fields)


@pytest.mark.parametrize("version", [3.05, 4.02])
@pytest.mark.parametrize("records", [False, True])
def test_gps_issue_numbers_preserve_missing_and_zero(version, records, tmp_path):
    from rinexpy.nav_writer import write_nav3

    def row(number):
        block = _orbit("G08", [number, 2, 3, 4], *([[1, 2, 3, 4]] * 4), [2, 0, 0, number], [40])
        return f"> EPH G08 LNAV\n{block}" if version >= 4 else block

    source = row(None), row(0), row(12.5).replace(" 1.250000000000E+01", "?" * 19)
    nav = rp.rinexnav(_nav_text(*source, version=version), records=records)
    saved = rp.rinexnav(write_nav3(nav, tmp_path / "issues.rnx"), records=True)
    for field in ("IODE", "IODC"):
        np.testing.assert_array_equal(nav[field].values.ravel(), [np.nan, 0.0, np.nan])
        np.testing.assert_array_equal(saved[field].values, [np.nan, 0.0, np.nan])
