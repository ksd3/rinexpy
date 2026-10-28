"""Already applied phase corrections, including receiver-specific header forms."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.phase_shifts import phase_shift_cycles
from rinexpy.tools import concat_files

from .conftest import fixture
from .test_observation_scales import _cell, _record

_LABEL = "SYS / PHASE SHIFT"


def _source(records, *, version="3.05", satellites=("G01", "G02", "G03", "R01")):
    return (
        _record(f"     {version}           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("G    4 C1C L1C L1W L2W", "SYS / # / OBS TYPES")
        + _record("R    2 C1C L1C", "SYS / # / OBS TYPES")
        + "".join(_record(text, _LABEL) for text in records)
        + _record("", "END OF HEADER")
        + f"> 2019 07 19 00 00 00.0000000  0{len(satellites):3}\n"
        + "".join(
            sv
            + _cell(23_123_456.123)
            + _cell(100.5, "17")
            + (_cell(123.25, "28") + _cell(89.625, " 6") if sv.startswith("G") else "")
            + "\n"
            for sv in satellites
        )
    )


def test_gage_individual_satellite_assignments_and_shared_tracking_codes():
    obs = rp.load(fixture("obs3.05gage.19o"))
    combined = phase_shift_cycles(obs, "L5X")
    assert combined.attrs["units"] == "cycles"
    assert combined.attrs["signal"] == "L5X"
    assert combined.sel(sv="C24").item() == 0.25
    assert np.isnan(combined.sel(sv="C06").item())
    assert combined.phase_shift_source.sel(sv="C06").item() == "unknown"
    assert phase_shift_cycles(obs, "L1X").sel(sv="E11").item() == 0.5
    gps = phase_shift_cycles(obs.sel(sv=["R01", "G32", "G03"]), "L1W")
    np.testing.assert_equal(gps.values, [np.nan, -0.25, -0.25])
    np.testing.assert_equal(gps.phase_shift_source.values, ["not_declared", "reported", "reported"])


def test_reference_and_explicit_zero_are_distinct_and_never_change_measurements():
    source = _source(["G L1C", "G L1W -0.25000  02 G01 G02", "G L2W  0.00000", "R"])
    obs = rp.load(StringIO(source), useindicators=True)
    xr.testing.assert_equal(obs, rp.load(StringIO(_source([])), useindicators=True))
    assert obs.L1W.sel(sv="G01").item() == 123.25
    reference = phase_shift_cycles(obs, "L1C")
    np.testing.assert_equal(reference.values, [0.0, 0.0, 0.0, np.nan])
    assert reference.phase_shift_source.sel(sv="G01").item() == "reference"
    assert reference.phase_shift_source.sel(sv="R01").item() == "unknown"
    reported = phase_shift_cycles(obs, "L2W")
    assert reported.sel(sv="G02").item() == 0.0
    assert reported.phase_shift_source.sel(sv="G02").item() == "reported"
    partial = phase_shift_cycles(obs, "L1W")
    np.testing.assert_equal(partial.values, [-0.25, -0.25, np.nan, np.nan])
    selected = rp.load(StringIO(source), use="G", meas="L1W")
    assert selected.attrs["phase_shifts"] == "G L1W -0.25000  02 G01 G02"
    (chunk,) = rp.iter_obs_chunks(StringIO(source), use="R", meas="L", chunk_size=1)
    assert chunk.attrs["phase_shifts"] == "R"
    assert "phase_shifts" not in rp.load(StringIO(source), meas="C").attrs


@pytest.mark.parametrize("continuation", [" " * 18, " " * 17 + "0"])
def test_continuations_and_disjoint_satellite_groups(continuation):
    labels = [f"G{i:02}" for i in range(1, 24)]
    rows = [
        "G L1W -0.25000  21 " + " ".join(labels[:10]),
        continuation + " " + " ".join(labels[10:20]),
        continuation + " G21",
        "G L1W  0.25000   1 G22",
    ]
    obs = rp.load(StringIO(_source(rows, satellites=labels)))
    actual = phase_shift_cycles(obs, "L1W")
    np.testing.assert_equal(actual.values, [-0.25] * 21 + [0.25, np.nan])
    assert obs.attrs["phase_shifts"].splitlines()[2] == " " * 19 + "G21"


def test_abbreviated_codes_and_space_padded_prns():
    data = rp.load(StringIO(_source(["G 1C", "G 1W  -0.25000   1 G 2"])))
    assert data.attrs["phase_shifts"] == "G L1C\nG L1W -0.25000  01 G02"
    assert phase_shift_cycles(data, "L1W").sel(sv="G02").item() == -0.25


@pytest.mark.parametrize(
    "bad",
    [
        ["G L1W -0.25000   2 G01"],
        ["G L1W -0.25000   2 G01 G01"],
        ["G L1W -0.25000   1 E01"],
        ["G L1W      NaN"],
        ["G L1W  0.25000", "G L1W -0.25000   1 G02"],
    ],
)
def test_invalid_signal_does_not_corrupt_another_phase(bad, caplog):
    source = _source([*bad, "G L2W  0.25000"])
    header = rp.rinexheader(StringIO(source))
    assert _LABEL in header
    assert header["phase_shifts"] == "G L2W  0.25000"
    assert "ignoring invalid SYS / PHASE SHIFT" in caplog.text
    data = rp.load(StringIO(source))
    assert phase_shift_cycles(data, "L1W").isnull().all()
    assert phase_shift_cycles(data, "L2W").sel(sv="G01").item() == 0.25


def test_deprecated_version_four_header_is_not_interpreted():
    data = rp.load(StringIO(_source(["G L1W -0.25000"], version="4.02")))
    assert "phase_shifts" not in data.attrs
    assert phase_shift_cycles(data, "L1W").isnull().all()
    with pytest.raises(ValueError, match="carrier phase"):
        phase_shift_cycles(data, "C1C")
    with pytest.raises(ValueError, match="carrier phase"):
        phase_shift_cycles(data, "L8Q")
    with pytest.raises(ValueError, match="unique"):
        phase_shift_cycles(data.isel(sv=[0, 0]), "L1C")


def test_mid_file_revision_cannot_override_static_alignment():
    event = "> 2019 07 19 00 00 02.0000000  4  1\n" + _record("G L1W -0.25000", _LABEL)
    with pytest.raises(ValueError, match="mid-file changes"):
        rp.load(StringIO(_source([]) + event))
    rp.load(StringIO(_source([], version="4.02") + event))


@pytest.mark.parametrize("storage", ["netcdf", "zarr", "dask"])
def test_lookup_uses_only_metadata(tmp_path, storage):
    source = fixture("obs3.05gage.19o")
    obs = rp.load(source)
    if storage == "netcdf":
        pytest.importorskip("netCDF4")
        path = tmp_path / "obs.nc"
        obs.to_netcdf(path)
        cached = xr.open_dataset(path)
    elif storage == "zarr":
        pytest.importorskip("zarr")
        from rinexpy.zarr_io import to_zarr

        cached = xr.open_zarr(to_zarr(obs, tmp_path / "daily.zarr"))
    else:
        pytest.importorskip("dask.array")
        copy = tmp_path / "receiver.rnx"
        copy.write_bytes(source.read_bytes())
        cached = rp.load_lazy([copy], strict=True)
        copy.unlink()
    with cached:
        actual = phase_shift_cycles(cached, "L1W")
    xr.testing.assert_identical(actual, phase_shift_cycles(obs, "L1W"))


@pytest.mark.parametrize("suffix", [".rnx", ".crx.gz"])
def test_export_gage_preserves_all_stored_phases_and_known_corrections(tmp_path, suffix):
    if ".crx" in suffix:
        pytest.importorskip("hatanaka")
    data = rp.load(fixture("obs3.05gage.19o"), useindicators=True)
    out = rp.to_rinex_obs(data, tmp_path / ("site" + suffix))
    header = rp.rinexheader(out)
    assert _LABEL in header and _LABEL + "S" not in header
    restored = rp.load(out, useindicators=True)
    xr.testing.assert_equal(restored, data)
    for code in data.data_vars:
        if code.startswith("L") and len(code) == 3:
            xr.testing.assert_identical(
                phase_shift_cycles(restored, code), phase_shift_cycles(data, code)
            )


def test_export_recounts_continuations_for_selected_satellites(tmp_path):
    labels = [f"G{i:02}" for i in range(1, 24)]
    rows = [
        "G L1W -0.25000  22 " + " ".join(labels[:10]),
        " " * 19 + " ".join(labels[10:20]),
        " " * 19 + "G21 G22",
        "G L2W  0.00000",
    ]
    data = rp.load(StringIO(_source(rows, satellites=labels)), use="G", meas="L1W")
    partial = data.sel(sv=labels[10:])
    out = rp.to_rinex_obs(partial, tmp_path / "part.rnx")
    lines = [line for line in out.read_text().splitlines() if _LABEL in line]
    assert len(lines) == 2 and all(len(row) == 80 for row in lines)
    assert lines[0][:60].rstrip() == "G L1W -0.25000  12 " + " ".join(labels[10:20])
    assert lines[1][:60].rstrip() == " " * 19 + "G21 G22"
    restored = rp.load(out)
    np.testing.assert_equal(phase_shift_cycles(restored, "L1W").values, [-0.25] * 12 + [np.nan])
    # A completely filtered subset may not turn into a correction for all SVs.
    other = rp.to_rinex_obs(partial.sel(sv=["G23"]), tmp_path / "other.rnx")
    assert rp.rinexheader(other)["phase_shifts"] == "G"
    assert phase_shift_cycles(rp.load(other), "L1W").isnull().all()


def test_export_preserves_reference_zero_and_unknown_without_inference(tmp_path):
    data = rp.load(StringIO(_source(["G L1C", "G L2W  0.00000"])))
    path = rp.to_rinex_obs(data, tmp_path / "mixed.rnx")
    lines = [row[:60].rstrip() for row in path.read_text().splitlines() if _LABEL in row]
    assert lines == ["G L1C", "G L2W  0.00000", "R"]
    codes = rp.to_rinex_obs(data[["C1C"]], tmp_path / "codes.rnx")
    assert _LABEL not in codes.read_text()
    modern = rp.to_rinex_obs(data, tmp_path / "modern.rnx", version=4)
    assert _LABEL not in modern.read_text()


def test_export_updates_302_beidou_alias_without_touching_gps(tmp_path):
    from .test_beidou_observation_versions import _station

    end = _record("", "END OF HEADER")
    rows = _record("C L1X  0.25000", _LABEL) + _record("G L1X -0.25000", _LABEL)
    data = rp.load(StringIO(_station().replace(end, rows + end)))
    restored = rp.load(rp.to_rinex_obs(data, tmp_path / "modern.rnx"))
    assert phase_shift_cycles(restored, "L2X").sel(sv="C01").item() == 0.25
    assert phase_shift_cycles(restored, "L1X").sel(sv="G07").item() == -0.25
    assert np.isnan(phase_shift_cycles(restored, "L2X").sel(sv="G07").item())


@pytest.mark.parametrize("record", ["G L1W     1E-2", "G L1W  0.25000  01", "G\r", 1])
def test_malformed_custom_alignment_cannot_replace_an_existing_file(tmp_path, record):
    data = rp.load(StringIO(_source([])))
    data.attrs["phase_shifts"] = record
    out = tmp_path / "site.rnx"
    out.write_text("existing")
    with pytest.raises(ValueError, match=_LABEL):
        rp.to_rinex_obs(data, out)
    assert out.read_text() == "existing"


@pytest.fixture(params=["eager", "lazy"])
def join(request):
    if request.param == "lazy":
        pytest.importorskip("dask.array")
        return rp.load_lazy
    return concat_files


def _days(tmp_path, first, second):
    paths = (tmp_path / "day1.rnx", tmp_path / "day2.rnx")
    paths[0].write_text(first)
    paths[1].write_text(second.replace("2019 07 19", "2019 07 20"))
    return paths


@pytest.mark.parametrize("changed", [["G L1W  0.25000  01 G02"], []])
def test_join_retains_stable_corrections_by_observed_satellite(join, tmp_path, changed, caplog):
    paths = _days(
        tmp_path,
        _source(["G L1W -0.25000", "G L2W  0.00000"]),
        _source(["G L2W  0.00000", "G L1W -0.25000  02 G01 G03", *changed]),
    )
    data = join(paths, strict=True)
    assert "varies or is incomplete for G L1W" in caplog.text
    shifts = phase_shift_cycles(data, "L1W")
    np.testing.assert_equal(shifts.values, [-0.25, np.nan, -0.25, np.nan])
    np.testing.assert_equal(phase_shift_cycles(data, "L2W").values, [0, 0, 0, np.nan])
    np.testing.assert_equal(data.L1W.sel(sv="G02").values, [123.25, 123.25])
    restored = rp.load(rp.to_rinex_obs(data.compute(), tmp_path / "session.rnx"))
    xr.testing.assert_identical(phase_shift_cycles(restored, "L1W"), shifts)
    # A completely overlapped day never makes the first day's metadata ambiguous.
    paths[1].write_text(_source([]))
    first = join(paths, strict=True)
    np.testing.assert_equal(phase_shift_cycles(first, "L1W").values, [-0.25] * 3 + [np.nan])


def test_disjoint_satellites_can_keep_distinct_alignment_records(join, tmp_path):
    first = _source(["G L1W -0.25000"], satellites=["G01"])
    second = _source(["G L1W  0.25000"], satellites=["G02"])
    data = join(_days(tmp_path, first, second), strict=True)
    np.testing.assert_equal(phase_shift_cycles(data, "L1W").values, [-0.25, 0.25])


def test_renamed_beidou_alignment_survives_a_mixed_revision_join(join, tmp_path):
    from .test_beidou_observation_versions import _station

    def day(version, band):
        end = _record("", "END OF HEADER")
        payload = _record(f"C L{band}  0.25000", _LABEL) + _record("G L1X -0.25000", _LABEL)
        return _station(band, version).replace(end, payload + end)

    old = day("3.02", "1X")
    data = join(_days(tmp_path, old, day("3.05", "2X")), strict=True)
    assert phase_shift_cycles(data, "L2X").sel(sv="C01").item() == 0.25
    assert phase_shift_cycles(data, "L1X").sel(sv="G07").item() == -0.25
    assert np.isnan(phase_shift_cycles(data, "L2X").sel(sv="G07").item())
    modern = join(_days(tmp_path, old, day("4.02", "2X")), strict=True)
    assert "phase_shifts" not in modern.attrs
