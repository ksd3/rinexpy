"""GLONASS frequency assignments in observations and navigation data."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.glonass import (
    _parse_slot_freq,
    frequencies_array,
    glonass_channels,
    l1_frequency_hz,
    l2_frequency_hz,
    phase_cycles_to_meters,
)

from .conftest import fixture
from .test_obs2 import _obs2_stream
from .test_obs3 import _obs3_stream


@pytest.mark.parametrize(
    "channel",
    [-7.01, -1.5, 6.1, np.nan, np.inf, -np.inf, True, np.bool_(False), np.uint64(2**64 - 1)],
)
def test_reject_invalid_channel_before_integer_cast(channel):
    for scalar in (l1_frequency_hz, l2_frequency_hz):
        with pytest.raises(ValueError, match="channel"):
            scalar(channel)
    with pytest.raises(ValueError, match="channel"):
        frequencies_array(np.array([channel]))


def test_integer_valued_floats_from_nav_keep_full_frequency_precision():
    k = np.array([-7.0, 1.0, 6.0], dtype=np.float32)
    f1, f2 = frequencies_array(k)
    np.testing.assert_equal(f1, [l1_frequency_hz(int(x)) for x in k])
    np.testing.assert_equal(f2, [l2_frequency_hz(int(x)) for x in k])


def test_unknown_phase_band_is_not_interpreted_as_l2():
    with pytest.raises(ValueError, match="band"):
        phase_cycles_to_meters(np.array([1.0]), np.array([0]), band="L3")


def _with_table(table, *, version="3.05", event=False):
    if version == "2.11":
        body = " 19  7 19  0  0  0.0000000  0  1R01\n         1.000\n"
        if event:
            body += f" 19  7 19  0  0  1.0000000  4  1\n{'  1 R01 -7':60s}GLONASS SLOT / FRQ #\n"
        raw = _obs2_stream(body).getvalue()
    else:
        body = "> 2019 07 19 00 00 00.0000000  0  1\nR01         1.000\n"
        if event:
            body += f"> 2019 07 19 00 00 01.0000000  4  1\n{'  1 R01 -7':60s}GLONASS SLOT / FRQ #\n"
        raw = _obs3_stream(body, version=version).getvalue()
    prefix, suffix = raw.split(f"{'':60s}END OF HEADER")
    return StringIO(prefix + f"{table:60s}GLONASS SLOT / FRQ #\n{'':60s}END OF HEADER" + suffix)


def test_compact_frequency_header_normalized_for_dataset():
    path = fixture("obs3.01gage.10o")
    hdr = rp.rinexheader(path)
    assert hdr["GLONASS SLOT / FRQ #"].rstrip() == "  3 R11 -5R19 +3R23 -6"
    assert hdr["glonass_channels"] == {"R11": -5, "R19": 3, "R23": -6}
    obs = rp.load(path)
    assert obs.attrs["glonass_slot_freq"] == "  3 R11 -5 R19  3 R23 -6"


def test_multiline_frequency_header_and_filtered_chunks():
    path = fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip")
    slots = rp.rinexheader(path)["glonass_channels"]
    assert len(slots) == 24
    assert [slots[sv] for sv in ["R01", "R08", "R09", "R11", "R17", "R24"]] == [1, 6, -2, 0, 4, 2]
    for chunk in rp.iter_obs_chunks(path, chunk_size=1, use="R"):
        assert _parse_slot_freq(chunk.attrs["glonass_slot_freq"]) == slots


def test_frequency_header_netcdf_roundtrip(tmp_path):
    pytest.importorskip("netCDF4")
    ds = rp.load(fixture("obs3.05gage.19o"))
    path = tmp_path / "obs.nc"
    ds.to_netcdf(path)
    reopened = xr.load_dataset(path)
    assert reopened.attrs["glonass_slot_freq"] == "  4 R01  1 R09 -2 R15  0 R26 -5"


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_slot_table_honors_matching_channels_and_blank_padded_numbers(version):
    stream = _with_table("  3 R 1 -7 R02  6 R03 -7", version=version)
    assert rp.rinexheader(stream)["glonass_channels"] == {"R01": -7, "R02": 6, "R03": -7}
    assert rp.load(stream).attrs["glonass_slot_freq"] == "  3 R01 -7 R02  6 R03 -7"
    empty = _with_table("  0", version=version)
    assert rp.rinexheader(empty)["glonass_channels"] == {}
    assert rp.load(empty).attrs["glonass_slot_freq"] == "  0"


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_mid_file_frequency_reassignment_is_explicitly_rejected(version):
    stream = _with_table("  1 R01  6", version=version, event=True)
    with pytest.raises(ValueError, match="mid-file changes to GLONASS SLOT"):
        rp.load(stream)


@pytest.mark.parametrize(
    "table",
    [
        "  1 R01 -8",
        "  1 R01  7",
        "  1 R00  4",
        "  2 R01  2",
        "  1 R01 -5junk",
        "  2 R01  0 R01  1",
        "  1 G01  2",
        "  1 R01 -1.5",
        "    R01  0",
    ],
)
def test_invalid_table_does_not_invent_assignments(table, caplog):
    stream = _with_table(table)
    hdr = rp.rinexheader(stream)
    assert hdr["GLONASS SLOT / FRQ #"].rstrip() == table
    assert "glonass_channels" not in hdr
    ds = rp.load(stream)
    assert "glonass_slot_freq" not in ds.attrs
    assert ds.C1C.item() == 1
    assert "ignoring invalid GLONASS SLOT / FRQ #" in caplog.text


def test_channels_follow_selected_observation_order_and_skip_other_systems():
    obs = rp.load(fixture("obs3.05gage.19o"))
    ordered = obs.sel(sv=["R26", "R01", "R15"])
    channels = glonass_channels(ordered)
    assert channels.dims == ("sv",)
    assert channels.name == "glonass_channel"
    assert channels.dtype == np.int8
    assert channels.sv.values.tolist() == ["R26", "R01", "R15"]
    assert channels.values.tolist() == [-5, 1, 0]
    assert glonass_channels(obs).values.tolist() == [1, -2, 0, -5]
    assert glonass_channels(obs.sel(sv=obs.sv.str.startswith("G"))).size == 0


@pytest.mark.parametrize("records", [False, True])
def test_channels_from_real_nav_broadcasts_in_both_layouts(records):
    obs = xr.Dataset(coords={"sv": ["R24", "G02", "R11", "R08", "R10"]})
    nav = rp.rinexnav2(fixture("p1462100.18g"), records=records)
    channels = glonass_channels(obs, nav)
    assert channels.sv.values.tolist() == ["R24", "R11", "R08", "R10"]
    assert channels.values.tolist() == [2, 0, 6, -7]


def test_nav_only_fills_missing_observation_assignments():
    obs = xr.Dataset(
        coords={"sv": ["R01", "R03", "R02"]},
        attrs={"glonass_slot_freq": "  1 R03 -4"},
    )
    # Multiple disagreeing R03 broadcasts have no effect on the OBS
    # assignment. R02 is available only via a repeated broadcast.
    nav = xr.Dataset(
        {"FreqNum": (("sv", "time"), [[np.nan, 0], [1, 2], [np.nan, np.nan], [-7, -7]])},
        coords={"sv": ["R01", "R03", "R02", "R02_1"]},
    )
    assert glonass_channels(obs, nav).values.tolist() == [0, -4, -7]
    nav["FreqNum"][2, 0] = -6
    with pytest.raises(ValueError, match=r"conflicting.*R02"):
        glonass_channels(obs, nav)


@pytest.mark.parametrize("values", [[np.nan, np.nan], [-5, -4], [1.5, 1.5], [7, 7], [np.inf] * 2])
def test_bad_nav_records_do_not_invent_frequency_channels(values):
    obs = xr.Dataset(coords={"sv": ["R01"]})
    nav = xr.Dataset({"FreqNum": ("record", values)}, coords={"sv": ("record", ["R01", "R01"])})
    with pytest.raises(ValueError, match=r"channel|conflicting"):
        glonass_channels(obs, nav)


def test_missing_channels_raise_instead_of_assuming_zero():
    obs = rp.load(fixture("demo.10o"))
    with pytest.raises(ValueError, match="R11, R19, R23"):
        glonass_channels(obs)
    with pytest.raises(ValueError, match="FreqNum"):
        glonass_channels(obs, rp.load(fixture("demo.10n")))
    with pytest.raises(ValueError, match=r"missing.*R19"):
        glonass_channels(obs, rp.rinexnav2(fixture("p1462100.18g")))
