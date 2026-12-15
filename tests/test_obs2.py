"""Tests for the RINEX-2 OBS reader."""

from __future__ import annotations

from datetime import datetime

import pytest
import xarray as xr
from pytest import approx

import rinexpy as rp
from rinexpy.obs2 import _iter_obs2_chunks

from .conftest import fixture


def _with_clock(truth):
    """Extend the frozen reference with the two offsets in demo.10o."""
    return truth.assign_coords(receiver_clock_offset=("time", [-0.12345, -0.12345], {"units": "s"}))


def test_obs2_fast_slow_equal():
    fn = fixture("minimal2.10o")
    fast = rp.load(fn, fast=True)
    slow = rp.load(fn, fast=False)
    assert fast.equals(slow)
    assert fast.fast_processing
    assert not slow.fast_processing


def test_obs2_meas_continuation():
    """OBS2 file with > 10 obs types."""
    obs = rp.load(fixture("ab430140.18o.zip"), verbose=True)
    expected = {
        "L1",
        "L2",
        "C1",
        "P2",
        "P1",
        "S1",
        "S2",
        "C2",
        "L5",
        "C5",
        "S5",
        "L6",
        "C6",
        "S6",
        "L7",
        "C7",
        "S7",
        "L8",
        "C8",
        "S8",
    }
    assert expected.issubset(set(obs.data_vars))
    assert rp.to_datetime(obs.time).size == 9


def test_obs2_meas_one():
    obs = rp.load(fixture("demo.10o"), meas="C1")
    assert "L1" not in obs
    assert obs.C1.shape == (2, 14)
    assert obs.C1.sel(sv="G07").values == approx([22227666.76, 25342359.37])


def test_obs2_meas_two_nonsequential():
    obs = rp.load(fixture("demo.10o"), meas=["L1", "S1"])
    assert "L2" not in obs
    L1 = obs["L1"]
    assert L1.shape == (2, 14)
    assert L1.sel(sv="G07").values == approx([118767195.32608, 133174968.81808])
    S1 = obs["S1"]
    assert (S1.sel(sv="R23") == approx([39.0, 79.0])).all()


def test_obs2_meas_some_missing_systems():
    obs = rp.load(fixture("demo.10o"), meas=["S2"])
    S2 = obs["S2"]
    assert S2.shape == (2, 10)
    assert (S2.sel(sv="G13") == approx([40.0, 80.0])).all()
    with pytest.raises(KeyError):
        S2.sel(sv="R23")


def test_obs2_meas_all_missing():
    obs = rp.load(fixture("demo.10o"), meas="nonsense")
    assert len(obs) == 0


def test_obs2_meas_wildcard():
    obs = rp.load(fixture("demo.10o"), meas="P")
    assert "L1" not in obs
    assert "P1" in obs and "P2" in obs
    assert len(obs.data_vars) == 2


def test_obs2_mangled_data():
    obs = rp.load(fixture("14601736.18o"))
    times = rp.to_datetime(obs.time)
    assert (
        times
        == (
            datetime(2018, 6, 22, 6, 17, 30),
            datetime(2018, 6, 22, 6, 17, 45),
            datetime(2018, 6, 22, 6, 18),
        )
    ).all()


def test_obs2_one_sv():
    obs = rp.load(fixture("rinex2onesat.10o"))
    assert len(obs.sv) == 1
    assert obs.sv.item() == "G13"


@pytest.mark.parametrize("use", (None, {"G", "R", "S"}))
def test_obs2_all_systems(use):
    pytest.importorskip("netCDF4")
    truth = xr.open_dataset(fixture("r2all.nc"), group="OBS")
    obs = rp.load(fixture("demo.10o"), use=use)
    assert obs.equals(_with_clock(truth))
    assert obs.position == approx([4789028.4701, 176610.0133, 4195017.031])


@pytest.mark.parametrize("use", ("G", ["G"]))
def test_obs2_one_system(use):
    pytest.importorskip("netCDF4")
    truth = xr.open_dataset(fixture("r2G.nc"), group="OBS")
    obs = rp.load(fixture("demo.10o"), use=use)
    assert obs.equals(_with_clock(truth))


def test_obs2_multi_system():
    pytest.importorskip("netCDF4")
    truth = xr.open_dataset(fixture("r2GR.nc"), group="OBS")
    obs = rp.load(fixture("demo.10o"), use=("G", "R"))
    assert obs.equals(_with_clock(truth))


def test_obs2_indicators():
    pytest.importorskip("netCDF4")
    obs = rp.load(fixture("demo.10o"), useindicators=True)
    truth = rp.rinexobs(fixture("r2all_indicators.nc"), group="OBS")
    assert obs.equals(_with_clock(truth))


def test_obs2_meas_indicators():
    pytest.importorskip("netCDF4")
    obs = rp.load(fixture("demo.10o"), meas="C1", useindicators=True)
    truth = rp.rinexobs(fixture("r2_C1_indicators.nc"), group="OBS")
    assert obs.equals(_with_clock(truth))


@pytest.mark.parametrize(
    "fn,tname",
    [("demo.10o", "GPS"), ("default_time_system2.10o", "GLO")],
)
def test_obs2_time_system(fn, tname):
    obs = rp.load(fixture(fn))
    assert obs.attrs["time_system"] == tname


def test_obs2_wrong_header_count():
    obs = rp.load(fixture("wrong_obs2_count.10o"))
    s2 = obs["S2"].dropna(dim="sv", how="all")
    assert s2.sel(sv="G31").item() == approx(63.0)


def _obs2_stream(body, *, system="M", codes="C1"):
    from io import StringIO

    fields = codes.split()
    names = f"{len(fields):6d}" + "".join(f"{name:>6s}" for name in fields)
    return StringIO(
        f"     2.11           OBSERVATION DATA    {system}                   RINEX VERSION / TYPE\n"
        f"{names:60s}# / TYPES OF OBSERV\n"
        "  2019     7    19     0     0    0.0000000     GPS         TIME OF FIRST OBS\n"
        f"{'':60s}END OF HEADER\n" + body
    )


@pytest.mark.parametrize("fast", [True, False])
def test_obs2_decimated_samples_keep_their_real_times_after_gaps(fast):
    import numpy as np

    stream = _obs2_stream(
        "".join(
            f" 19  7 19  0  0 {sec:2d}.0000003  0  1G01\n{sec:14.3f}\n"
            for sec in [0, 1, 2, 3, 15, 16, 17]
        )
    )
    ds = rp.load(stream, interval=2, fast=fast)
    assert ds.C1.values[:, 0].tolist() == [0, 2, 15, 17]
    expected = np.datetime64("2019-07-19T00:00:00.000000300") + np.array(
        [0, 2, 15, 17], dtype="timedelta64[s]"
    )
    np.testing.assert_equal(ds.time.values, expected)


def test_obs2_reads_high_prns_and_legacy_blank_gps():
    ds = rp.load(
        _obs2_stream(
            " 19  7 19  0  0  0.0000000  0  4  7C61S38I09\n"
            "         1.000\n         2.000\n         3.000\n         4.000\n"
        )
    )
    assert ds.sv.values.tolist() == ["C61", "G07", "I09", "S38"]
    assert ds.C1.values[0].tolist() == [2, 1, 4, 3]
    gps = rp.load(_obs2_stream(" 19  7 19  0  0  0.0000000  0  1  7\n         1.000\n", system=" "))
    assert gps.sv.item() == "G07"
    assert gps.attrs["time_system"] == "GPS"


def test_obs2_many_one_satellite_epochs_with_full_width_rows():
    # File-size estimates based on a minimum of six SVs undercount this case.
    stream = _obs2_stream(
        "".join(
            f" 19  7 19  0  0 {sec:2d}.0000000  0  1G01\n{sec:14.3f}{'':66s}\n" for sec in range(60)
        )
    )
    ds = rp.load(stream, fast=True)
    assert ds.C1.values[:, 0].tolist() == list(range(60))


def test_obs2_zero_measurement_epochs_removed_with_their_satellites():
    stream = _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  1G01\n         1.000\n"
        " 19  7 19  0  0  1.0000000  0  1R02\n\n"
        " 19  7 19  0  0  2.0000000  0  1G01\n         3.000\n"
    )
    ds = rp.load(stream)
    assert ds.sv.values.tolist() == ["G01"]
    assert ds.C1.values[:, 0].tolist() == [1, 3]


def test_obs2_event_and_cycle_slip_records_do_not_desynchronize_reader():
    stream = _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  1G01\n         1.000\n"
        " 19  7 19  0  0  1.0000000  5  1\nexternal event\n"
        " 19  7 19  0  0  2.0000000  6  1G01\n       999.000\n"
        " 19  7 19  0  0  3.0000000  0  1G01\n         3.000\n"
    )
    ds = rp.load(stream)
    assert ds.C1.values[:, 0].tolist() == [1, 3]
    assert rp.gettime(stream).tolist() == [datetime(2019, 7, 19, 0, 0, i) for i in (0, 3)]


def test_obs2_malformed_satellite_list():
    stream = _obs2_stream(" 19  7 19  0  0  0.0000000  0  1Gxx\n")
    with pytest.raises(ValueError, match="satellite"):
        rp.load(stream)


@pytest.mark.parametrize("backend", ["numpy", "native", "jit"])
def test_obs2_selected_measurements_across_continuation_lines(monkeypatch, backend):
    if backend == "native":
        pytest.importorskip("rinexpy_native")
    if backend == "jit":
        pytest.importorskip("numba")
    monkeypatch.setenv("RINEXPY_USE_NATIVE", str(int(backend == "native")))
    monkeypatch.setenv("RINEXPY_USE_JIT", str(int(backend == "jit")))
    stream = _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  1G01\n         1.000 2\n         4.50016\n",
        codes="C1 C2 P1 P2 D1 L1",
    )
    ds = rp.load(stream, meas=["C1", "L1"], useindicators=True)
    assert ds.C1.item() == 1
    assert ds.C1ssi.item() == 2
    assert ds.L1.item() == 4.5
    assert ds.L1lli.item() == 1
    assert ds.L1ssi.item() == 6


@pytest.mark.parametrize("meas", [["L5"], ["C6", "S6"], ["L1", "S8"]])
def test_obs2_mask_entire_continuation_records(meas):
    path = fixture("ab430140.18o.zip")
    expected = rp.load(path)[meas].dropna(dim="sv", how="all").dropna(dim="time", how="all")
    xr.testing.assert_equal(rp.load(path, meas=meas), expected)


def test_obs2_receiver_clock_offsets_and_power_flag_follow_retained_epochs():
    import numpy as np

    body = ""
    for i, (value, offset, flag) in enumerate(
        [(1, 0.000000002, 0), (None, 0.000000003, 0), (3, -0.000000004, 1), (4, None, 0)]
    ):
        line = f" 19  7 19  0  0 {i:2d}.0000000  {flag}  1G01"
        body += line.ljust(68)
        body += f"{offset:12.9f}\n" if offset is not None else "\n"
        body += f"{value:14.3f}\n" if value is not None else "\n"

    ds = rp.load(_obs2_stream(body))
    assert ds.epoch_flag.values.tolist() == [0, 1, 0]
    np.testing.assert_equal(ds.attrs["time_offset"], [2e-9, -4e-9, np.nan])
    selection = ds.isel(time=[2, 1, 0])
    np.testing.assert_equal(selection.receiver_clock_offset.values, [np.nan, -4e-9, 2e-9])
    assert selection.receiver_clock_offset.units == "s"
    assert rp.load(fixture("14601736.18o")).attrs["receiver_clock_offset_applied"] == 0


def test_obs2_receiver_clock_and_satellite_continuations():
    ds = rp.load(fixture("demo.10o"))
    assert ds.attrs["time_offset"] == [-0.12345, -0.12345]


def test_obs2_loss_of_lock_on_additional_phase_bands():
    stream = _obs2_stream(
        f" 19  7 19  0  0  0.0000000  0  1E01\n{7.0:14.3f}36{8.0:14.3f}17\n",
        codes="L7 L8",
    )
    ds = rp.load(stream, useindicators=True)
    assert ds.L7lli.item() == 3
    assert ds.L8lli.item() == 1
    assert ds.L8ssi.item() == 7


def test_obs2_real_antispoofing_flags_on_code_and_signal_strength():
    import numpy as np

    data = rp.load(fixture("york0440.15d"), useindicators=True)
    for field, count in (("C1", 27_251), ("P2", 26_868), ("S1", 27_251), ("S2", 26_868)):
        flags = data[field + "lli"].values
        assert np.count_nonzero(flags == 4) == count
        np.testing.assert_equal(np.isnan(flags), np.isnan(data[field].values))
    assert "C5lli" not in data and "S1ssi" not in data


@pytest.mark.parametrize("backend", ["numpy", "native", "jit"])
def test_obs2_late_non_phase_flags_join_across_batches_and_chunks(monkeypatch, backend):
    import numpy as np

    from rinexpy import _obs

    if backend == "native":
        pytest.importorskip("rinexpy_native")
    if backend == "jit":
        pytest.importorskip("numba")
    monkeypatch.setenv("RINEXPY_USE_NATIVE", str(int(backend == "native")))
    monkeypatch.setenv("RINEXPY_USE_JIT", str(int(backend == "jit")))
    monkeypatch.setattr(_obs, "_BATCH_BYTES", 16)
    stream = _obs2_stream(
        "".join(
            f" 19  7 19  0  0 {i:2d}.0000000  0  1G01\n{123.0:14.3f} 7\n"
            f"{44.0:14.3f}  {456.0:14.3f}{flag}9\n"
            for i, flag in enumerate(" 40 ")
        ),
        codes="C1 L1 S1 C2 L2 S2 P2",
    )
    options = {"meas": "P2", "useindicators": True}
    full = rp.load(stream, **options)
    np.testing.assert_equal(full.P2lli.values[:, 0], [np.nan, 4, 0, np.nan])
    parts = list(rp.iter_obs_chunks(stream, chunk_size=1, **options))
    assert "P2lli" not in parts[0] and "P2lli" not in parts[-1]
    assert parts[1].P2lli.item() == 4
    assert parts[2].P2lli.item() == 0
    joined = xr.concat(parts, dim="time", join="outer")
    xr.testing.assert_equal(joined.P2lli.reset_coords(drop=True), full.P2lli)
    assert set(rp.load(stream, meas="P2").data_vars) == {"P2"}


def test_obs2_keep_explicit_strength_flags_when_present():
    stream = _obs2_stream(
        f" 19  7 19  0  0  0.0000000  0  1G01\n{39.0:14.3f}47\n",
        codes="S1",
    )
    ds = rp.load(stream, useindicators=True)
    assert ds.S1lli.item() == 4
    assert ds.S1ssi.item() == 7


@pytest.mark.parametrize(
    ("filename", "kwargs"),
    [
        ("demo.10o", {}),
        ("ab430140.18o.zip", {"interval": 45, "useindicators": True}),
        ("ab430140.18o.zip", {"meas": ["C1", "L1", "S2"], "use": "R"}),
        ("14601736.18o", {"meas": "C1", "tlim": ("2018-06-22T06:17:40", "2018-06-22T06:18:00")}),
    ],
)
def test_obs2_chunks_match_single_pass(filename, kwargs):
    from rinexpy._time import normalize_tlim

    path = fixture(filename)
    full = rp.load(path, **kwargs)
    inputs = dict(kwargs)
    inputs["tlim"] = normalize_tlim(kwargs.get("tlim"))
    chunks = list(_iter_obs2_chunks(path, chunk_size=1, **inputs))
    assert all(chunk.sizes["time"] == 1 for chunk in chunks)
    joined = xr.concat(chunks, dim="time", join="outer").sortby("sv")
    xr.testing.assert_equal(joined, full)


def test_obs2_chunks_are_lazy_and_skip_empty_batches():

    stream = _obs2_stream(
        " 19  7 19  0  0  0.0000000  0  1G01\n         1.000\n"
        " 19  7 19  0  0  1.0000000  0  1R01\n         2.000\n"
        " 19  7 19  0  0  2.0000000  0  1G01\n         3.000\n"
        " 19  7 19  0  0  3.0000000  0  1Gxx\n"
    )
    chunks = _iter_obs2_chunks(stream, chunk_size=1, use="G")
    assert next(chunks).C1.item() == 1
    assert next(chunks).C1.item() == 3
    with pytest.raises(ValueError, match="satellite"):
        next(chunks)


@pytest.mark.parametrize("chunk_size", [0, -1, False, 1.5])
def test_obs2_chunks_validate_size(chunk_size):

    with pytest.raises(ValueError, match="chunk_size"):
        next(_iter_obs2_chunks(fixture("demo.10o"), chunk_size=chunk_size))


@pytest.mark.parametrize("n", [16, 20, 21])
def test_wide_legacy_records_keep_each_signal_in_its_own_slot(n):
    from io import StringIO

    fields = [
        "L1",
        "L2",
        "C1",
        "P2",
        "P1",
        "S1",
        "S2",
        "C2",
        "L5",
        "C5",
        "S5",
        "L6",
        "C6",
        "S6",
        "L7",
        "C7",
        "S7",
        "L8",
        "C8",
        "S8",
        "D1",
    ][:n]
    source = _obs2_stream("").getvalue().splitlines(keepends=True)
    header = []
    for first in range(0, n, 9):
        prefix = f"{n:6d}" if first == 0 else " " * 6
        row = prefix + "".join(f"{name:>6s}" for name in fields[first : first + 9])
        header.append(f"{row:60}# / TYPES OF OBSERV\n")
    rows = [" 19  7 19  0  0  0.0000000  0  2G01G02\n"]
    for bias in (0, 100):
        for start in range(0, n, 5):
            # Omitted trailing cells on early lines must not shift later ones.
            end = start + 1 if start < 10 else min(n, start + 5)
            rows.append("".join(f"{i + bias:14.3f} 7" for i in range(start, end)) + "\n")
    text = "".join([source[0], *header, *source[2:], *rows])
    obs = rp.load(StringIO(text), useindicators=True)
    for column in [0, 5, 10, 15, n - 1]:
        assert obs[fields[column]].values.tolist() == [[column, column + 100]]
        assert obs[fields[column] + "ssi"].values.tolist() == [[7, 7]]
    assert obs.L2.isnull().all()
