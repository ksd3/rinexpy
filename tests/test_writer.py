"""Tests for the RINEX writer."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.writer import to_rinex_obs

from .conftest import fixture


def test_round_trip_obs2(tmp_path):
    """Read OBS3, write OBS3, read back: same SVs, same times."""
    src = rp.load(fixture("obs3.01gage.10o"))
    out = tmp_path / "out.rnx"
    to_rinex_obs(src, out, version=3)
    re = rp.load(out)
    assert sorted(re.sv.values.tolist()) == sorted(src.sv.values.tolist())
    assert re.time.size == src.time.size


def test_round_trip_values(tmp_path):
    """One round-trip preserves the C1C value to 3 decimal places."""
    src = rp.load(fixture("obs3.01gage.10o"))
    out = tmp_path / "out.rnx"
    to_rinex_obs(src, out, version=3)
    re = rp.load(out)
    src_val = float(src.C1C.sel(sv="G07").values[0])
    re_val = float(re.C1C.sel(sv="G07").values[0])
    assert abs(src_val - re_val) < 1e-2


def test_writer_rejects_bad_version(tmp_path):
    src = rp.load(fixture("demo.10o"))
    with pytest.raises(ValueError):
        to_rinex_obs(src, tmp_path / "x.rnx", version=4)


@pytest.mark.parametrize(
    "name",
    [
        "demo.10o",
        "obs3.01gage.10o",
        "obs3.05gage.19o",
        "ab430140.18o.zip",
        "ABMF00GLP_R_20181330000_01D_30S_MO.zip",
        "P43300USA_R_20190012056_17M_15S_MO.crx",
    ],
)
def test_writer_preserves_signals_indicators_and_equipment(name, tmp_path):
    obs = rp.load(fixture(name), useindicators=True)
    file = to_rinex_obs(obs.transpose("sv", "time"), tmp_path / "export.obs")
    reread = rp.load(file, useindicators=True)
    if name.startswith("ABMF"):
        # The 3.02 file declares BDS B1I even in this short slice with no
        # visible BeiDou satellites. 3.05 names that same signal 2I.
        assert obs.attrs["version"] == 3.02 and reread.attrs["version"] == 3.05
        obs = obs.rename_vars(
            {
                "C1I": "C2I",
                "L1I": "L2I",
                "D1I": "D2I",
                "S1I": "S2I",
                "L1Illi": "L2Illi",
                "C1Issi": "C2Issi",
                "L1Issi": "L2Issi",
                "D1Issi": "D2Issi",
                "S1Issi": "S2Issi",
            }
        )
    xr.testing.assert_equal(obs, reread)
    for field in (
        "marker_name",
        "observer_agency",
        "antenna",
        "antenna_delta_hen",
        "receiver",
        "time_system",
        "time_offset",
        "receiver_clock_offset_applied",
    ):
        np.testing.assert_equal(obs.attrs.get(field), reread.attrs.get(field))
    for code in obs:
        assert obs[code].attrs.get("systems") == reread[code].attrs.get("systems")
    for line in file.read_text().splitlines():
        assert len(line) == 80
        if line.endswith("END OF HEADER       "):
            break


def test_obs2_continuations_multi_digit_counts_and_negative_clock(tmp_path):
    source = rp.load(fixture("demo.10o"), useindicators=True)
    # More than nine codes, twelve satellites and five fields per record.
    source = source.assign(D1=source.L1, D2=source.L2, D5=source.L2)
    output = to_rinex_obs(source, tmp_path / "a.10o")
    lines = output.read_text().splitlines()
    assert all(len(line) <= 80 for line in lines)
    assert len([s for s in lines if "# / TYPES OF OBSERV" in s]) == 2
    epoch = next(i for i, row in enumerate(lines) if "END OF HEADER" in row) + 1
    assert lines[epoch][68:] == "-0.123450000"
    assert lines[epoch + 1].startswith(" " * 32)
    # D1/D2/D5 are written with blank signal strength.
    reread = rp.load(output, useindicators=True)
    xr.testing.assert_equal(source, reread[list(source)])


@pytest.mark.parametrize("version, code", [(2, "L1"), (3, "L1C")])
def test_writer_preserves_submicrosecond_timing_power_and_lli(tmp_path, version, code):
    times = np.array(
        ["2019-01-01T12:34:05.0000001", "2019-01-01T12:34:05.9999999"], dtype="datetime64[ns]"
    )
    obs = xr.Dataset(
        {
            code: (("time", "sv"), [[1.123], [0.0]]),
            code + "lli": (("time", "sv"), [[1.0], [0.0]]),
            code + "ssi": (("time", "sv"), [[np.nan], [9.0]]),
        },
        coords={"sv": ["G07"], "time": times, "epoch_flag": ("time", [0, 1])},
        attrs={"time_system": "GPS"},
    )
    path = to_rinex_obs(obs, tmp_path / "precision.obs", version=version)
    reread = rp.load(path, useindicators=True)
    xr.testing.assert_equal(obs, reread)
    header = rp.rinexheader(path)
    assert header["t1"].microsecond == 999999


def test_failed_export_preserves_existing_file(tmp_path):
    obs = rp.load(fixture("obs3.01gage.10o"), useindicators=True)
    output = tmp_path / "known-good.rnx"
    output.write_text("previous file")
    obs["C1C"].values[-1, 0] = 1e12
    with pytest.raises(ValueError, match="width"):
        to_rinex_obs(obs, output)
    assert output.read_text() == "previous file"
    assert list(tmp_path.iterdir()) == [output]


def test_writer_refuses_to_guess_tracking_codes_or_truncate_times(tmp_path):
    out = tmp_path / "x.obs"
    obs = rp.load(fixture("demo.10o"))
    with pytest.raises(ValueError, match="observation code"):
        to_rinex_obs(obs, out, version=3)
    with pytest.raises(ValueError, match="precision"):
        to_rinex_obs(obs.assign_coords(time=obs.time + np.timedelta64(1, "ns")), out)
    assert not out.exists()


def test_export_interoperates_with_rnxcmp(tmp_path):
    hatanaka = pytest.importorskip("hatanaka")
    for source in ("demo.10o", "obs3.05gage.19o"):
        obs = rp.load(fixture(source), useindicators=True)
        out = to_rinex_obs(obs, tmp_path / "observations.rnx")
        compressed = hatanaka.rnx2crx(out.read_bytes())
        expanded = hatanaka.crx2rnx(compressed)
        xr.testing.assert_equal(
            rp.load(StringIO(expanded.decode("ascii")), useindicators=True), obs
        )


def test_rinex402_preserves_split_seconds_and_slice_clocks(tmp_path):
    times = np.array(
        [
            "2024-04-09T00:00:01.000000100",
            "2024-04-09T00:00:59.999999999",
            "2024-04-09T00:01:00.000000000",
        ],
        dtype="datetime64[ns]",
    )
    obs = xr.Dataset(
        {"C1C": (("time", "sv"), [[3.0], [4.0], [5.0]])},
        coords={
            "sv": ["G04"],
            "time": times,
            "time_residual_ps": ("time", [5, 999, 1]),
            "receiver_clock_offset": ("time", [0.0, -1e-12, np.nan]),
        },
        attrs={"time_system": "GPS", "version": 4.02, "time_offset": [0.0, -1e-12, np.nan]},
    )
    sliced = obs.isel(time=slice(1, None))
    path = to_rinex_obs(sliced, tmp_path / "pico.obs")
    records = [s for s in path.read_text().splitlines() if s.startswith(">")]
    assert records == [
        "> 2024 04 09 00 00 59.9999999  0  1      -0.000000000001 99999",
        "> 2024 04 09 00 01  0.0000000  0  1                      00001",
    ]
    xr.testing.assert_equal(sliced, rp.load(path))
    assert rp.rinexheader(path)["version"] == 4.02
    with pytest.raises(ValueError, match="precision"):
        to_rinex_obs(obs, path, version=3)
    xr.testing.assert_equal(sliced, rp.load(path))


@pytest.mark.parametrize("residual", [-1, 1.5, 1000, np.nan])
def test_invalid_picosecond_remainder(tmp_path, residual):
    obs = rp.load(fixture("obs3.01gage.10o")).assign_coords(
        time_residual_ps=("time", [1, residual])
    )
    with pytest.raises(ValueError, match="time_residual_ps"):
        to_rinex_obs(obs, tmp_path / "pico.obs", version=4)


def test_export_four_with_nanoseconds_only(tmp_path):
    obs = rp.load(fixture("obs3.01gage.10o"))
    obs = obs.assign_coords(time=obs.time + np.timedelta64(55, "ns"))
    path = to_rinex_obs(obs, tmp_path / "nano.obs", version=4)
    reread = rp.load(path)
    np.testing.assert_array_equal(obs.time.values, reread.time.values)
    assert reread.time_residual_ps.values.tolist() == [0, 0]


def test_glonass_table_header_keeps_complete_continuations(tmp_path):
    obs = rp.load(fixture("obs3.05gage.19o"))
    channels = {f"R{i:02d}": i % 14 - 7 for i in range(1, 25)}
    obs.attrs["glonass_slot_freq"] = f"{len(channels):3d}" + "".join(
        f" {sv} {k:2d}" for sv, k in channels.items()
    )
    file = to_rinex_obs(obs, tmp_path / "glonass.obs")
    rows = [row for row in file.read_text().splitlines() if "GLONASS SLOT / FRQ #" in row]
    assert len(rows) == 3
    assert [s[:3] for s in rows] == [" 24", "   ", "   "]
    assert rp.rinexheader(file)["glonass_channels"] == channels
    assert rp.load(file).attrs["glonass_slot_freq"] == obs.attrs["glonass_slot_freq"]


def test_sparse_batches_keep_satellite_order_and_each_indicator(tmp_path):
    rng = np.random.default_rng(220)
    shape = 283, 32
    values = rng.uniform(-2e5, 2e7, size=shape).round(3)
    values[rng.random(shape) < 0.4] = np.nan
    values[:, 0] = 0
    values[1, 0] = -0.0
    values[0, 1] = -999999999.999
    values[-1, 1] = 9999999999.999
    flags = rng.integers(0, 8, size=shape).astype(float)
    flags[::3, 3:] = np.nan
    svs = [system + f"{i:02d}" for i in range(16, 0, -1) for system in ("R", "G")]
    obs = xr.Dataset(
        coords={
            "time": np.datetime64("2017-05-17", "ns")
            + np.arange(shape[0]) * np.timedelta64(1, "s"),
            "sv": svs,
        }
    )
    for band in (1, 2, 5, 6):
        obs[f"L{band}C"] = (("time", "sv"), values)
        obs[f"L{band}Clli"] = (("time", "sv"), flags)
        obs[f"L{band}Cssi"] = (("time", "sv"), flags[::-1])
        obs[f"C{band}C"] = (("time", "sv"), values)
        obs[f"C{band}Cssi"] = (("time", "sv"), flags)
    path = rp.to_rinex_obs(obs, tmp_path / "rows.rnx")
    reread = rp.load(path, useindicators=True).sel(sv=svs)
    xr.testing.assert_equal(obs, reread)
    assert np.signbit(reread.L1C.values[1, 0])
    first = next(line for line in path.read_text().splitlines() if line.startswith(("R16", "G16")))
    assert first.startswith("R16")
    assert first[3:19] == f"{values[0, 0]:14.3f}{int(flags[0, 0])}{int(flags[-1, 0])}"


@pytest.mark.parametrize(
    ("suffix", "signature"), [(".gz", b"\x1f\x8b"), (".bz2", b"BZh"), (".zip", b"PK")]
)
def test_compressed_export_round_trip(tmp_path, suffix, signature):
    import zipfile

    source = rp.load(fixture("obs3.01gage.10o"), useindicators=True)
    output = tmp_path / ("survey.rnx" + suffix)
    assert to_rinex_obs(source, output) == output
    assert output.read_bytes().startswith(signature)
    if suffix == ".zip":
        with zipfile.ZipFile(output) as archive:
            assert archive.namelist() == ["survey.rnx"]
    xr.testing.assert_equal(rp.load(output, useindicators=True), source)
    source.C1C.values[-1, 1] = 1e14
    with pytest.raises(ValueError, match="width"):
        to_rinex_obs(source, output)
    xr.testing.assert_equal(
        rp.load(output, useindicators=True), rp.load(fixture("obs3.01gage.10o"), useindicators=True)
    )


@pytest.mark.parametrize(
    ("source", "outname"),
    [("demo.10o", "demo.10d"), ("obs3.01gage.10o", "test.crx"), ("obs3.05gage.19o", "test.crx.gz")],
)
def test_compact_export(source, outname, tmp_path):
    import gzip

    pytest.importorskip("hatanaka")
    obs = rp.load(fixture(source), useindicators=True)
    path = rp.to_rinex_obs(obs, tmp_path / outname)
    content = path.read_bytes()
    if path.suffix == ".gz":
        content = gzip.decompress(content)
    assert b"COMPACT RINEX FORMAT" in content.splitlines()[0]
    xr.testing.assert_equal(rp.load(path, useindicators=True), obs)


def test_compact_export_preserves_extended_time(tmp_path):
    obs = rp.load(fixture("obs3.01gage.10o"))
    obs = obs.assign_coords(time_residual_ps=("time", [1, 12]))
    path = rp.to_rinex_obs(obs, tmp_path / "test.rnx.gz", version=4)
    xr.testing.assert_equal(rp.load(path), obs)
    pytest.importorskip("hatanaka")
    out = rp.to_rinex_obs(obs, tmp_path / "test.crx.gz", version=4)
    assert rp.rinexinfo(out)["version"] == 3.1
    xr.testing.assert_equal(rp.load(out), obs)


@pytest.mark.parametrize("extension", ["15o", "15d.gz"])
def test_obs2_export_preserves_non_phase_antispoofing_flags(tmp_path, extension):
    if extension == "15d.gz":
        pytest.importorskip("hatanaka")
    obs = rp.load(
        fixture("york0440.15d"),
        tlim=("2015-02-13T00:00:00", "2015-02-13T00:05:00"),
        useindicators=True,
    )
    assert {"P2lli", "C1lli", "S1lli", "S2lli"}.issubset(obs.data_vars)
    out = rp.to_rinex_obs(obs, tmp_path / f"test0440.{extension}")
    xr.testing.assert_equal(rp.load(out, useindicators=True), obs)
