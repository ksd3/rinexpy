"""Tests for the SP3 ephemeris reader."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy.sp3 import load_sp3

from .conftest import fixture


def test_sp3a():
    ds = load_sp3(fixture("example1.sp3a"))
    assert "position" in ds.data_vars
    assert "clock" in ds.data_vars
    assert "velocity" in ds.data_vars
    assert ds.sv.size > 0


def test_sparse_sp3a_preserves_satellite_ids_and_velocity():
    # The real sample omits most of the satellites between PRNs 4 and 29.
    ds = load_sp3(fixture("example2.sp3a"))
    first = ds.isel(time=0)
    assert first.position.sel(sv="5").isnull().all()
    assert first.velocity.sel(sv="5").isnull().all()
    np.testing.assert_array_equal(
        first.position.sel(sv="29"), [-1638.431050, -24391.479200, 10455.312650]
    )
    np.testing.assert_array_equal(
        first.velocity.sel(sv="31"), [3053.344058, -63.091750, 31910.454757]
    )
    assert first.dclock.sel(sv="31").item() == 0.033749
    assert ds.position.attrs["units"] == "km"
    assert ds.velocity.attrs["units"] == "dm/s"
    assert ds.clock.attrs["units"] == "us"
    assert ds.dclock.attrs["units"] == "1e-4 us/s"


def test_reordered_sp3_records_and_short_clock():
    lines = fixture("minimal.sp3c").read_text().splitlines(keepends=True)
    original = load_sp3(fixture("minimal.sp3c"))
    # Drop the clock field on G01, swap G01 and G02, and omit G03.
    lines[5:8] = [lines[6], lines[5][:46] + "\n"]
    ds = load_sp3(StringIO("".join(lines)))
    for sv in ["G01", "G02", "G04", "G32"]:
        np.testing.assert_array_equal(ds.position.sel(sv=sv), original.position.sel(sv=sv))
    assert ds.clock.sel(sv="G01").isnull().all()
    assert ds.position.sel(sv="G03").isnull().all()
    assert ds.clock.sel(sv="G03").isnull().all()
    assert ds.velocity.isnull().all()


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("G01G02", "G01G01", "duplicate SP3 satellite"),
        ("PG02", "PG01", "duplicate SP3 record"),
        ("PG02", "PG99", "undeclared satellite"),
        ("9950.635414", "9950.635xyz", "float"),
    ],
)
def test_sp3_rejects_corrupt_data(old, new, reason):
    raw = fixture("minimal.sp3c").read_text().replace(old, new, 1)
    with pytest.raises(ValueError, match=reason):
        load_sp3(StringIO(raw))


def test_sp3a_gz():
    ds = load_sp3(fixture("example1.sp3a.gz"))
    plain = load_sp3(fixture("example1.sp3a"))
    np.testing.assert_array_equal(ds.position.values, plain.position.values)
    np.testing.assert_array_equal(ds.sv.values, plain.sv.values)


def test_sp3c():
    ds = load_sp3(fixture("igs19362.sp3c"))
    assert ds.attrs["coord_sys"] == "IGS14"
    assert ds.attrs["version"] == "c"
    assert ds.attrs["rinextype"] == "sp3"
    assert ds.attrs["time_system"] == "GPS"
    assert ds.attrs["data_used"] == "ORBIT"
    assert ds.time.size == 96  # Header incorrectly declares two.
    assert ds.sv.size == 32
    # All times should be on the same day.
    assert ds.time.values[0].astype("datetime64[D]") == np.datetime64("2017-02-14")


def test_sp3_full_epoch_precision_and_rollovers():
    raw = fixture("minimal.sp3c").read_text().replace(" 0.00000000", " 0.12345678")
    raw += "\n*  2017  2 14  0  0  0.12345679\n*  2017  2 14 23 59 60.00000001\n"
    ds = load_sp3(StringIO(raw))
    expected = np.array(
        [
            "2017-02-14T00:00:00.123456780",
            "2017-02-14T00:00:00.123456790",
            "2017-02-15T00:00:00.000000010",
        ],
        dtype="datetime64[ns]",
    )
    assert ds["t0"].values == expected[0]
    np.testing.assert_array_equal(ds.time, expected)


@pytest.mark.parametrize("field", [" 0.123ab678", "61.00000000"])
def test_sp3_invalid_seconds(field):
    raw = fixture("minimal.sp3c").read_text().replace(" 0.00000000", field)
    with pytest.raises(ValueError, match="invalid SP3"):
        load_sp3(StringIO(raw))


def test_sp3d():
    ds = load_sp3(fixture("minimal.sp3d"))
    assert ds.sv.size > 0


def test_missing_clock_mask_is_opt_in():
    raw = load_sp3(fixture("igs19362.sp3c"))
    masked = load_sp3(fixture("igs19362.sp3c"), mask_missing=True)
    assert (raw.clock.sel(sv="G04") == 999999.999999).all()
    assert masked.clock.sel(sv="G04").isnull().all()
    np.testing.assert_array_equal(masked.clock.sel(sv="G03"), raw.clock.sel(sv="G03"))
    np.testing.assert_array_equal(masked.position, raw.position)


def test_read_flags_on_sparse_records():
    lines = fixture("minimal.sp3c").read_text().splitlines()
    # Reorder satellites and intersperse an optional correlation record.
    lines[5:8] = [lines[7][:60] + " " * 14 + "EP  MP", "EP", lines[5], lines[6]]
    raw = StringIO("\n".join(lines))
    assert "clock_predicted" not in load_sp3(raw)
    ds = load_sp3(raw, include_flags=True)
    for key in ("clock_event", "clock_predicted", "orbit_maneuver", "orbit_predicted"):
        assert ds[key].dtype == bool
        assert ds[key].dims == ("time", "sv")
        assert ds[key].sum().item() == 1
        assert ds[key].sel(sv="G03").item()


def test_flagged_orbits_round_trip_netcdf(tmp_path):
    pytest.importorskip("netCDF4")
    path = tmp_path / "flagged.nc"
    expected = load_sp3(fixture("minimal.sp3c"), path, include_flags=True)
    with xr.open_dataset(path) as actual:
        xr.testing.assert_identical(actual, expected)


def test_masks_zero_vectors_and_short_clock_sentinel():
    # The fractional nines in a missing clock or drift field are optional.
    source = (
        "#dV2024  1  1  0  0  0.00000000       1 ORBIT IGS14 FIT TEST\n"
        "## 2295  86400.00000000   900.00000000 60310 0.0000000000000\n"
        "+    2   G01G02\n"
        "*  2024  1  1  0  0  0.00000000\n"
        + "PG01"
        + f"{0:14.6f}" * 3
        + " 999999\n"
        + "VG01"
        + f"{0:14.6f}" * 3
        + " 999999.999\n"
        + "PG02"
        + f"{0:14.6f}{1:14.6f}{2:14.6f}{0:14.6f}\n"
        + "VG02"
        + f"{0:14.6f}{2:14.6f}{3:14.6f}{0:14.6f}\n"
    )
    ds = load_sp3(StringIO(source), mask_missing=True)
    for var in ("position", "velocity", "clock", "dclock"):
        assert ds[var].sel(sv="G01").isnull().all()
        assert ds[var].sel(sv="G02").notnull().all()


def test_sp3_missing_first_line():
    with pytest.raises(ValueError):
        load_sp3(fixture("blank.sp3"))


def test_sp3_truncated():
    # Truncated file should still parse what it can without crashing.
    ds = load_sp3(fixture("truncated.sp3"))
    assert ds.sv.size > 0


def test_sp3_write(tmp_path):
    pytest.importorskip("netCDF4")
    out = tmp_path / "out.nc"
    load_sp3(fixture("example1.sp3a"), outfn=out)
    assert out.is_file()
    assert out.stat().st_size > 1000


def test_existing_netcdf_requires_overwrite(tmp_path):
    pytest.importorskip("netCDF4")
    out = tmp_path / "orbits.nc"
    out.write_bytes(b"previous product")
    with pytest.raises(ValueError, match="overwrite"):
        load_sp3(fixture("minimal.sp3c"), out)
    assert out.read_bytes() == b"previous product"
    expected = load_sp3(fixture("minimal.sp3c"), out, overwrite=True)
    with xr.open_dataset(out) as actual:
        xr.testing.assert_identical(actual, expected)


def test_sp3b_mixed_gps_glonass_labels_and_declared_time():
    import rinexpy as rp
    from rinexpy._version import rinex_version

    # IGEX-98 added a constellation letter to every satellite ID and
    # specified the time system in the first %c line (IGEX Mail 0042).
    source = (
        "#bV1998  9 17  0  0  0.00000000       1 ORBIT ITR96 FIT TEST\n"
        "##  975 345600.00000000   900.00000000 51073 0.0000000000000\n"
        "+    2   G05R05\n"
        "%c M  cc UTC ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
        "*  1998  9 17  0  0  0.00000000\n"
        + "PR05"
        + f"{-13500:14.6f}" * 4
        + "\n"
        + "VR05"
        + f"{17:14.6f}" * 4
        + "\n"
        + "PG05"
        + f"{18800:14.6f}" * 4
        + "\n"
        + "VG05"
        + f"{-13:14.6f}" * 4
        + "\nEOF\n"
    )
    assert rinex_version(source.splitlines()[0]) == ("sp3b", False)
    assert rp.rinexinfo(StringIO(source)) == {"version": "b", "rinextype": "sp3"}
    ds = rp.load(StringIO(source))
    assert ds.attrs["version"] == "b"
    assert ds.attrs["time_system"] == "UTC"
    np.testing.assert_array_equal(ds.sv, ["G05", "R05"])
    np.testing.assert_array_equal(ds.position.sel(ECEF="z"), [[18800, -13500]])
    np.testing.assert_array_equal(ds.velocity.sel(ECEF="x"), [[-13, 17]])


@pytest.mark.parametrize(
    "sample", ["example1.sp3a.gz", "example2.sp3a", "igs19362.sp3c", "minimal.sp3d"]
)
def test_time_scan_uses_real_epochs_not_declared_count(sample):
    from rinexpy import gettime, sp3time

    path = fixture(sample)
    expected = load_sp3(path).time.values
    np.testing.assert_array_equal(sp3time(path), expected)
    np.testing.assert_array_equal(gettime(path), expected)
    precise = gettime(path, precise=True)
    xr.testing.assert_identical(
        precise, xr.DataArray(expected, dims="time", coords={"time": expected}, name="time")
    )


@pytest.mark.parametrize("size", [3, 51, 1000])
def test_time_scan_preserves_frequency_order_and_ignores_measurements(monkeypatch, size):
    from rinexpy import sp3

    monkeypatch.setattr(sp3, "_SP3_CHUNK_SIZE", size)
    src = StringIO(
        "#bP1998  9 17  0  0  0.00000000       1 ORBIT ITR96 FIT TEST\n"
        "/* An asterisk * here is not an epoch\n"
        "*  1998  9 17  0  1  0.00000001\n"
        "PG01  bad position and clock fields\n"
        "*  1998  9 17  0  0  0.12345678\n"
        "*  1998  9 17  0  0  0.12345678\n"
        "EOF\n*  1998  9 18  0  0  0.00000000\n"
    )
    times = sp3.sp3time(src)
    assert times.dtype == "datetime64[ns]"
    expected = np.datetime64("1998-09-17") + np.array(
        [60_000_000_010, 123_456_780, 123_456_780], "timedelta64[ns]"
    )
    np.testing.assert_array_equal(times, expected)
    assert not src.closed


def test_time_scan_rejects_bad_signature_empty_and_malformed_labels():
    from rinexpy.sp3 import sp3time

    with pytest.raises(ValueError, match="invalid SP3 header"):
        sp3time(StringIO("#xP2010 10 10\n"))
    with pytest.raises(ValueError, match="no SP3 epoch"):
        sp3time(StringIO("#dP2010 10 10\nEOF\n"))
    with pytest.raises(ValueError, match="SP3 time"):
        sp3time(StringIO("#dP2010 10 10\n*  2010 10 10  0  0 61.12345678\n"))


def test_sparse_epoch_positions_velocities_and_flags_share_identifiers():
    def row(tag, value, suffix=""):
        return tag + f"{value:14.6f}" * 4 + suffix + "\n"

    # The header declares positions only, but includes selected velocities.
    source = (
        "#cP2024  1  1  0  0  0.00000000       3 ORBIT IGS20 FIT TEST\n"
        "## 2295  86400.00000000   900.00000000 60310 0.0000000000000\n"
        "+    2   R05G05\n"
        "*  2024  1  1  0  0  0.00000000\n"
        + row("VG05", 3)
        + row("PR05", 4)
        + "*  2024  1  1  0 15  0.00000000\n"
        + "*  2024  1  1  0 30  0.00000000\n"
        + row("PG05", 1, " " * 14 + "EP  MP")
        + row("VR05", 2)
    )
    ds = load_sp3(StringIO(source), include_flags=True)
    np.testing.assert_array_equal(ds.clock, [[4, np.nan], [np.nan, np.nan], [np.nan, 1]])
    np.testing.assert_array_equal(ds.dclock, [[np.nan, 3], [np.nan, np.nan], [2, np.nan]])
    np.testing.assert_array_equal(
        ds.orbit_predicted, [[False, False], [False, False], [False, True]]
    )
    with pytest.raises(ValueError, match="duplicate SP3 record 'VR05' at epoch 2"):
        load_sp3(StringIO(source + row("VR05", 5)))


def test_sp3_filters_preserve_file_axes_header_and_flags_before_conversion():
    def epoch(second, g, r):
        return (
            f"*  2024  1  1  0  0 {second:11.8f}\n"
            + "PR03"
            + f"{r:>14}" * 4
            + "\n"
            + "PG03"
            + f"{g:>14}" * 4
            + " " * 14
            + "EP  MP\n"
        )

    source = (
        "#dP2024  1  1  0  0  0.00000000       3 ORBIT IGS20 FIT TEST\n"
        "## 2295  86400.00000000   900.00000000 60310 0.0000000000000\n"
        "+    2   G03R03\n"
        + epoch(0, "excluded", 0)
        + epoch(0.00000002, 2, "excluded")
        + epoch(0.00000001, 1, "excluded")
    )
    bounds = ("2023-12-31T19:00:00.000000000001-05:00", "2024-01-01T00:00:00.000000020000Z")
    ds = load_sp3(StringIO(source), use={"G"}, tlim=bounds, include_flags=True)
    np.testing.assert_array_equal(ds.clock, [[2], [1]])
    np.testing.assert_array_equal(ds.sv, ["G03"])
    assert ds.orbit_predicted.all()
    assert ds.attrs["Nepoch"] == 3
    assert ds.t0.values == np.datetime64("2024-01-01")
    with pytest.raises(ValueError, match="float"):
        load_sp3(StringIO(source))
    with pytest.raises(ValueError, match="stop time"):
        load_sp3(StringIO(source), tlim=bounds[::-1])


def test_sp3a_numeric_gps_ids_and_empty_filters():
    path = fixture("example2.sp3a")
    full = load_sp3(path, include_flags=True)
    xr.testing.assert_identical(load_sp3(path, use="G", include_flags=True), full)
    xr.testing.assert_identical(
        load_sp3(path, use="ER", include_flags=True), full.isel(sv=slice(0))
    )
    xr.testing.assert_identical(
        load_sp3(path, tlim=("2099-01-01",) * 2, include_flags=True), full.isel(time=slice(0))
    )


@pytest.mark.parametrize("sample", ["example2.sp3a", "igs19362.sp3c", "minimal.sp3d"])
@pytest.mark.parametrize("size", [7, 8192])
def test_sp3_block_boundaries_do_not_split_or_shift_an_epoch(sample, size, monkeypatch):
    from rinexpy import sp3

    expected = load_sp3(fixture(sample), include_flags=True, mask_missing=True)

    class LimitedText(StringIO):
        def read(self, n=-1):
            assert 0 < n <= size
            return super().read(n)

    stream = LimitedText(fixture(sample).read_text())
    monkeypatch.setattr(sp3, "_SP3_CHUNK_SIZE", size)
    actual = load_sp3(stream, include_flags=True, mask_missing=True)
    xr.testing.assert_identical(actual, expected)
    assert not stream.closed
    np.testing.assert_array_equal(sp3.sp3time(stream), expected.time.values)


def test_sp3_handles_fixed_width_blank_clock_and_unterminated_last_row():
    preamble = (
        "#cP2024  1  1  0  0  0.00000000       1 ORBIT IGS20 FIT TEST\n"
        "## 2295  86400.00000000   900.00000000 60310 0.0000000000000\n"
        "+    2   G01R01\n"
        "*  2024  1  1  0  0  0.00000000\n"
    )
    first = "PG01" + f"{12:14.6f}" * 3 + " " * 14 + "\n"
    last = "PR01" + f"{-8:14.6f}" * 4
    for eol in ["\n", ""]:
        ds = load_sp3(StringIO(preamble + first + last + eol))
        np.testing.assert_array_equal(ds.clock, [[np.nan, -8]])
        np.testing.assert_array_equal(ds.position[0, 0], [12, 12, 12])
