"""Round-trip and fixed-width checks for broadcast ephemerides."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.nav_writer import write_nav3

from .conftest import fixture


@pytest.mark.parametrize(
    "name",
    [
        "ELKO00USA_R_20182100000_01D_MN.rnx.gz",  # G, E, C, R plus duplicate epochs
        "minimal3.10n",  # SBAS
        "BRDM00DLR_R_20130010000_01D_MN.rnx",  # QZSS with no FitIntvl
    ],
)
@pytest.mark.parametrize("records", [True, False])
def test_nav3_preserves_every_broadcast_field(tmp_path, name, records):
    src = rp.rinexnav3(fixture(name), records=records)
    path = write_nav3(src, tmp_path / "mixed.rnx")
    body = path.read_text().split("END OF HEADER\n", 1)[1]
    assert all(len(line) == 80 for line in body.splitlines())
    assert "_1 " not in body
    actual = rp.rinexnav3(path, records=records)
    xr.testing.assert_allclose(src, actual, rtol=2e-12, atol=0)


def test_extended_glonass_navic_and_numeric_units(tmp_path):
    src = xr.Dataset(
        {
            "SVclockBias": ("record", [1e-5, -2e-5]),
            "X": ("record", [1.5e7, np.nan]),
            "dZ2": ("record", [-3e-6, np.nan]),
            "FreqNum": ("record", [-3.0, np.nan]),
            "StatusFlags": ("record", [np.nan, np.nan]),
            "DeltaTauN": ("record", [8e-9, np.nan]),
            "URAI": ("record", [2, np.nan]),
            "HealthFlags": ("record", [3, np.nan]),
            "IRNWeek": ("record", [np.nan, 1800]),
            "TGD": ("record", [np.nan, 1.2e-8]),
        },
        coords={
            "sv": ("record", ["R01", "I02"]),
            "time_system": ("record", ["GLO", "IRN"]),
            "time": ("record", np.array(["2024-01-01", "2024-01-02"], "datetime64[ns]")),
        },
    )
    path = write_nav3(src, tmp_path / "extended.rnx")
    assert rp.rinexinfo(path)["version"] == 3.05
    body = path.read_text().split("END OF HEADER\n")[1].splitlines()
    assert body[1][4:23] == " 1.500000000000D+04"
    assert body[3][42:61] == "-3.000000000000D-09"
    assert body[4][4:23] == " " * 19
    assert body[5].startswith("I02 2024 01 02 00 00 00")
    actual = rp.rinexnav3(path, records=True)
    xr.testing.assert_allclose(src, actual[list(src.data_vars)], rtol=2e-12, atol=0)


def test_nav_writer_recovers_numeric_duplicate_order(tmp_path):
    dense = xr.Dataset(
        {"SVclockBias": (("sv", "time"), np.arange(12.0).reshape(-1, 1))},
        coords={
            "sv": ["G01"] + [f"G01_{i}" for i in range(1, 12)],
            "time": np.array(["2024-01-01"], "datetime64[ns]"),
        },
    ).sortby("sv")
    path = write_nav3(dense, tmp_path / "duplicates.rnx")
    np.testing.assert_array_equal(
        rp.rinexnav3(path, records=True).SVclockBias.values, np.arange(12)
    )
    np.testing.assert_array_equal(rp.rinexnav3(path).SVclockBias, dense.SVclockBias.T)


def test_nav_writer_carry_rounding_preserves_field_width(tmp_path):
    src = rp.rinexnav3(fixture("minimal3.10n"))
    src.SVclockBias.values[:] = 9.99999999999996
    path = write_nav3(src, tmp_path / "rounded.rnx")
    assert " 1.000000000000D+01" in path.read_text()
    actual = rp.load(path)
    assert actual.SVclockBias.item() == 10.0
    assert actual.SVrelFreqBias.item() == src.SVrelFreqBias.item()


@pytest.mark.parametrize("value", [1e100, 1e-100, float("inf")])
def test_bad_field_leaves_existing_output_untouched(tmp_path, value):
    path = tmp_path / "keep.rnx"
    path.write_text("original")
    src = rp.rinexnav3(fixture("minimal3.10n"))
    src.X.values[:] = value * 1000
    with pytest.raises(ValueError, match=r"D19\.12"):
        write_nav3(src, path)
    assert path.read_text() == "original"
    assert list(tmp_path.iterdir()) == [path]


def test_nav_writer_rejects_unknown_labels_or_fractional_clocks(tmp_path):
    src = rp.rinexnav3(fixture("minimal3.10n"))
    path = tmp_path / "invalid.rnx"
    with pytest.raises(ValueError, match="satellite"):
        write_nav3(src.assign_coords(sv=["Z02"]), path)
    with pytest.raises(ValueError, match="whole-second"):
        write_nav3(src.assign_coords(time=src.time + np.timedelta64(1, "ms")), path)
    assert not path.exists()


@pytest.mark.parametrize("records", [True, False])
def test_nav2_glonass_frame_day_to_week(tmp_path, records):
    src = rp.rinexnav2(fixture("p1462100.18g"), records=records)
    out = write_nav3(src, tmp_path / "glonass.rnx")
    nav = rp.rinexnav3(out)
    # Saturday night and the next Sunday morning.
    assert nav.MessageFrameTime.sel(time="2018-07-28T23:45", sv="R22").item() == 604770
    assert nav.MessageFrameTime.sel(time="2018-07-29T00:15", sv="R22").item() == 0
    xr.testing.assert_allclose(
        nav.drop_vars("MessageFrameTime"),
        rp.rinexnav2(fixture("p1462100.18g")).drop_vars("MessageFrameTime"),
        rtol=2e-12,
        atol=0,
    )


def test_nav2_glonass_frames_straddle_midnight(tmp_path):
    epochs = ["2024-01-07T00:00", "2024-01-08T23:45", "2024-01-09T12:00", "2024-01-10T12:00"]
    src = xr.Dataset(
        {"MessageFrameTime": ("record", [86370, 30, np.nan, 999999])},
        coords={
            "sv": ("record", ["R01"] * 4),
            "time": ("record", np.array(epochs, "datetime64[ns]")),
        },
        attrs={"version": 2.11},
    )
    out = write_nav3(src, tmp_path / "frames.rnx")
    nav = rp.rinexnav3(out, records=True)
    np.testing.assert_array_equal(nav.MessageFrameTime.values, [604770, 172830, np.nan, 999999])
    np.testing.assert_array_equal(src.MessageFrameTime.values, [86370, 30, np.nan, 999999])


@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize("drop_bias", [True, False])
def test_missing_clock_bias_does_not_delete_or_invent_broadcasts(tmp_path, records, drop_bias):
    original = rp.rinexnav(fixture("ELKO00USA_R_20182100000_01D_MN.rnx.gz"), records=records)
    # Reorder dense columns so each constellation may occupy several runs.
    if not records:
        order = np.random.default_rng(912).permutation(original.sizes["sv"])
        original = original.isel(sv=order)
    nav = original.drop_vars("SVclockBias") if drop_bias else original.copy(deep=True)
    if not drop_bias:
        nav.SVclockBias.values[:] = np.nan
    path = write_nav3(nav, tmp_path / "partial.rnx")
    restored = rp.rinexnav(path, records=records)
    assert np.isnan(restored.SVclockBias).all()
    if not records:
        restored = restored.sel(sv=original.sv.values)
    xr.testing.assert_allclose(
        nav.drop_vars("SVclockBias", errors="ignore"),
        restored.drop_vars("SVclockBias"),
        rtol=2e-12,
        atol=0,
    )
    assert rp.rinexnav(path, records=True).sizes["record"] == 2118


def test_dense_occupancy_only_uses_the_satellites_own_fields(tmp_path):
    nav = xr.Dataset(
        {
            "M0": (("time", "sv"), [[1.0, 2.0], [np.nan, np.nan]]),
            "X": (("time", "sv"), [[np.nan, np.nan], [3.0, 4.0]]),
        },
        coords={
            "time": np.array(["2020-01-01", "2020-01-02"], "datetime64[ns]"),
            "sv": ["G01", "R01"],
        },
    )
    actual = rp.rinexnav(write_nav3(nav, tmp_path / "sparse.rnx"), records=True)
    np.testing.assert_array_equal(actual.sv.values, ["G01", "R01"])
    np.testing.assert_array_equal(actual.time.values, nav.time.values)
    np.testing.assert_array_equal(actual.M0.values, [1.0, np.nan])
    np.testing.assert_array_equal(actual.X.values, [np.nan, 4.0])
