"""Tests for the RINEX-3 OBS reader."""

from __future__ import annotations

from datetime import datetime

import pytest
import xarray as xr
from pytest import approx

import rinexpy as rp

from .conftest import fixture


def _with_clock(truth):
    """Extend the frozen reference with the two offsets in obs3.01gage.10o."""
    return truth.assign_coords(
        receiver_clock_offset=("time", [-0.123456789012, -0.123456789012], {"units": "s"})
    )


def test_obs3_contents():
    obs = rp.load(fixture("obs3.01gage.10o"))
    expected = {"L1C", "L2P", "C1P", "C2P", "C1C", "S1C", "S1P", "S2P"}
    assert expected.issubset(set(obs.data_vars))


def test_obs3_meas_one():
    obs = rp.load(fixture("obs3.01gage.10o"), meas="C1C")
    assert "L1C" not in obs
    C1C = obs["C1C"]
    assert C1C.shape == (2, 14)
    assert (C1C.sel(sv="G07") == approx([22227666.76, 25342359.37])).all()


def test_obs3_meas_two_nonsequential():
    obs = rp.load(fixture("obs3.01gage.10o"), meas=["L1C", "S1C"])
    assert "L2P" not in obs
    L1C = obs["L1C"].dropna(dim="sv", how="all")
    assert L1C.shape == (2, 14)
    assert (L1C.sel(sv="G07") == approx([118767195.32608, 133174968.81808])).all()
    S1C = obs["S1C"].dropna(dim="sv", how="all")
    assert S1C.shape == (2, 4)
    assert (S1C.sel(sv="R23") == approx([39.0, 79.0])).all()


def test_obs3_meas_some_missing():
    obs = rp.load(fixture("obs3.01gage.10o"), meas=["S2P"])
    S2P = obs["S2P"].dropna(dim="sv", how="all")
    assert S2P.shape == (2, 10)
    assert (S2P.sel(sv="G13") == approx([40.0, 80.0])).all()
    assert "R23" not in S2P.sv


def test_obs3_meas_all_missing():
    obs = rp.load(fixture("obs3.01gage.10o"), meas="nonsense")
    assert len(obs.data_vars) == 0


def test_obs3_meas_wildcard():
    obs = rp.load(fixture("obs3.01gage.10o"), meas="C")
    assert "L1C" not in obs
    assert "C1P" in obs and "C2P" in obs and "C1C" in obs
    assert len(obs.data_vars) == 3


def test_obs3_junk_time():
    times = rp.gettime(fixture("junk_time_obs3.10o"))
    assert times.tolist() == [
        datetime(2010, 3, 5, 0, 0, 30),
        datetime(2010, 3, 5, 0, 1, 30),
    ]


def test_obs3_zip():
    fn = fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip")
    obs = rp.load(fn)
    expected = [
        "E04",
        "E09",
        "E12",
        "E24",
        "G02",
        "G05",
        "G06",
        "G07",
        "G09",
        "G12",
        "G13",
        "G17",
        "G19",
        "G25",
        "G30",
        "R01",
        "R02",
        "R08",
        "R22",
        "R23",
        "R24",
        "S20",
        "S31",
        "S35",
        "S38",
    ]
    assert obs.sv.values.tolist() == expected
    times = rp.gettime(fn)
    assert times.tolist() == [
        datetime(2018, 5, 13, 1, 30),
        datetime(2018, 5, 13, 1, 30, 30),
        datetime(2018, 5, 13, 1, 31),
    ]


def test_obs3_bad_system():
    with pytest.raises(KeyError):
        rp.load(fixture("obs3.01gage.10o"), use="Z")


@pytest.mark.parametrize("use", ("G", ["G"]))
def test_obs3_one_system(use):
    pytest.importorskip("netCDF4")
    truth = xr.open_dataset(fixture("r3G.nc"), group="OBS")
    obs = rp.load(fixture("obs3.01gage.10o"), use=use)
    assert obs.equals(_with_clock(truth))


def test_obs3_multi_system():
    pytest.importorskip("netCDF4")
    truth = xr.open_dataset(fixture("r3GR.nc"), group="OBS")
    obs = rp.load(fixture("obs3.01gage.10o"), use=("G", "R"))
    assert obs.equals(_with_clock(truth))


def test_obs3_all_systems():
    pytest.importorskip("netCDF4")
    truth = rp.rinexobs(fixture("r3all.nc"), group="OBS")
    obs = rp.load(fixture("obs3.01gage.10o"))
    assert obs.equals(_with_clock(truth))


def test_obs3_all_indicators():
    pytest.importorskip("netCDF4")
    truth = rp.rinexobs(fixture("r3all_indicators.nc"), group="OBS")
    obs = rp.load(fixture("obs3.01gage.10o"), useindicators=True)
    assert obs.equals(_with_clock(truth))


@pytest.mark.parametrize(
    "fn,tname",
    [("obs3.01gage.10o", "GPS"), ("default_time_system3.10o", "GAL")],
)
def test_obs3_time_system(fn, tname):
    obs = rp.load(fixture(fn))
    assert obs.attrs["time_system"] == tname


def _obs3_stream(body, *, version="3.05"):
    from io import StringIO

    return StringIO(
        f"     {version}           OBSERVATION DATA    M                   RINEX VERSION / TYPE\n"
        "  2019     7    19     0     0    0.0000000     GPS         TIME OF FIRST OBS\n"
        f"{'G    1 C1C':60s}SYS / # / OBS TYPES\n"
        f"{'R    1 C1C':60s}SYS / # / OBS TYPES\n"
        f"{'':60s}END OF HEADER\n" + body
    )


def test_obs3_event_records_never_become_measurements():
    stream = _obs3_stream(
        "> 2019 07 19 00 00 00.0000000  0  1\nG07         1.000\n"
        "> 2019 07 19 00 00 01.0000000  6  1\nG07       999.000\n"
        ">                              4  1\n"
        f"{'G01 comment':60s}COMMENT\n"
        "> 2019 07 19 00 00 02.0000000  5  1\nG01 event\n"
        "> 2019 07 19 00 00 03.0000000  1  1\nG07         2.000\n"
    )
    ds = rp.load(stream)
    assert ds.sv.values.tolist() == ["G07"]
    assert ds.C1C.values[:, 0].tolist() == [1, 2]
    assert ds.epoch_flag.values.tolist() == [0, 1]
    assert ds.isel(time=1).epoch_flag.item() == 1
    assert rp.gettime(stream).tolist() == [datetime(2019, 7, 19, 0, 0, i) for i in (0, 3)]


def test_obs3_changed_header_does_not_silently_relabel_columns():
    stream = _obs3_stream(
        f"> 2019 07 19 00 00 00.0000000  4  1\n{'G    1 L1C':60s}SYS / # / OBS TYPES\n"
    )
    with pytest.raises(ValueError, match="SYS / # / OBS TYPES"):
        rp.load(stream)


def test_obs3_after_gaps_decimation_and_clock_offsets_stay_aligned():
    import numpy as np

    stream = _obs3_stream(
        "> 2019 07 19 00 00 00.0000000  0  1       0.000000000001\nG01         1.000\n"
        "> 2019 07 19 00 00 01.0000000  0  1       0.000000000002\nG01         2.000\n"
        "> 2019 07 19 00 00 20.0000000  0  1\nG01         3.000\n"
        "> 2019 07 19 00 00 21.0000000  0  1       0.000000000004\nG01         4.000\n"
        "> 2019 07 19 00 00 25.0000000  0  1      -0.000000000005\nG01         5.000\n"
        "> 2019 07 19 00 00 30.0000000  0  1       0.000000000006\nG01         6.000\n"
    )
    ds = rp.load(stream, interval=5, tlim=("2019-07-19T00:00:01", "2019-07-19T00:00:25"))
    assert ds.C1C.values[:, 0].tolist() == [2, 3, 5]
    np.testing.assert_equal(ds.attrs["time_offset"], [2e-12, np.nan, -5e-12])
    selection = ds.sel(time=ds.time.values[[2, 0]])
    np.testing.assert_equal(selection.receiver_clock_offset.values, [-5e-12, 2e-12])
    assert selection.receiver_clock_offset.units == "s"


def test_obs3_short_count_preserves_negative_clock_offset():
    ds = rp.load(fixture("obs3.01gage.10o"))
    assert ds.attrs["time_offset"] == [-0.123456789012] * 2


def test_obs3_three_digit_satellite_count():
    rows = "".join(f"{system}{i:02} {i:13.3f}\n" for system in "GR" for i in range(1, 51))
    stream = _obs3_stream(
        "> 2019 07 19 00 00 00.0000000  0100\n"
        + rows
        + "> 2019 07 19 00 00 01.0000000  0  1\nR50        51.000\n"
    )
    ds = rp.load(stream)
    assert ds.sizes == {"time": 2, "sv": 100}
    assert ds.C1C.sel(sv="R50").values.tolist() == [50, 51]


def test_obs3_resynchronize_when_record_is_truncated():
    stream = _obs3_stream(
        "> 2019 07 19 00 00 00.0000000  0  2\nG01         1.000\n"
        "> 2019 07 19 00 00 05.0000000  0  1\nG01         2.000\n"
        "\n"
        "> 2019 07 19 00 00 10.0000000  0  2\nG01         3.000\n"
    )
    assert rp.load(stream).C1C.values[:, 0].tolist() == [1, 2, 3]


def test_obs4_picosecond_resolution_and_clock_offsets():
    import numpy as np

    stream = _obs3_stream(
        "> 2019 07 19 00 00 01.1234567  0  1      -0.000000000001 89012\nG07         1.000\n"
        "> 2019 07 19 00 00 02.0000000  0  1\nG07         2.000\n",
        version="4.02",
    )
    assert rp.rinexheader(stream)["version"] == 4.02
    ds = rp.rinexobs3(stream)
    assert ds.time.values[0] == np.datetime64("2019-07-19T00:00:01.123456789")
    assert ds.time_residual_ps.values.tolist() == [12, 0]
    assert ds.receiver_clock_offset.dims == ("time",)
    np.testing.assert_equal(ds.receiver_clock_offset.values, [-1e-12, np.nan])
    assert ds.isel(time=0).time_residual_ps.item() == 12


def test_obs4_picoseconds_participate_in_filters():
    stream = _obs3_stream(
        "> 2019 07 19 00 00 01.0000000  0  1                      00001\nG07         1.000\n"
        "> 2019 07 19 00 00 02.0000000  0  1\nG07         2.000\n"
        "> 2019 07 19 00 00 03.0000000  0  1                      00001\nG07         3.000\n",
        version="4.02",
    )
    assert rp.rinexobs3(stream, interval=1).C1C.values[:, 0].tolist() == [1, 3]
    bounds = (datetime(2019, 7, 19), datetime(2019, 7, 19, 0, 0, 3))
    assert rp.rinexobs3(stream, tlim=bounds).C1C.values[:, 0].tolist() == [1, 2]


def test_obs4_reject_invalid_picosecond_field():
    stream = _obs3_stream(
        "> 2019 07 19 00 00 01.1234567  0  1      -0.000000000001 89xx2\nG07         1.000\n",
        version="4.02",
    )
    with pytest.raises(ValueError, match="picosecond"):
        rp.rinexobs3(stream)


def test_obs3_skip_invalid_civil_date_without_rolling_to_march():
    stream = _obs3_stream(
        "> 2019 02 30 00 00 00.0000000  0  1\nG01         1.000\n"
        "> 2019 03 01 00 00 00.0000000  0  1\nG01         2.000\n"
    )
    assert rp.load(stream).C1C.item() == 2
    assert rp.gettime(stream).tolist() == [datetime(2019, 3, 1)]


def test_obs3_preserves_system_declarations_for_shared_and_missing_signals():
    stream = _obs3_stream("> 2019 07 19 00 00 00.0000000  0  1\nG01         1.000\n")
    ds = rp.load(stream, useindicators=True)
    # No GLONASS row is present, yet the header declares R C1C.
    assert ds.sv.item() == "G01"
    assert ds.C1C.attrs["systems"] == "GR"
    assert ds.C1Cssi.attrs["systems"] == "GR"
    assert rp.load(stream, use="G").C1C.attrs["systems"] == "G"

    ds = rp.load(fixture("obs3.01gage.10o"), useindicators=True)
    assert ds.L1C.attrs["systems"] == ds.L1Clli.attrs["systems"] == "GRS"
    assert ds.L2P.attrs["systems"] == "G"
    assert ds.S1C.attrs["systems"] == "RS"


def test_obs3_system_declarations_survive_netcdf(tmp_path):
    pytest.importorskip("netCDF4")
    path = tmp_path / "systems.nc"
    rp.load(fixture("obs3.01gage.10o"), out=path)
    with rp.load(path) as ds:
        assert ds.C1C.attrs["systems"] == "GRS"
        assert ds.C2P.attrs["systems"] == "G"


def test_obs3_loss_of_lock_on_every_carrier_band():
    from io import StringIO

    stream = StringIO(
        "     3.05           OBSERVATION DATA    E                   RINEX VERSION / TYPE\n"
        f"{'E    4 L5Q C5Q L7Q L8Q':60s}SYS / # / OBS TYPES\n"
        f"{'':60s}END OF HEADER\n"
        "> 2019 07 19 00 00 00.0000000  0  1\n"
        f"E01{50.0:14.3f}16{5.0:14.3f} 6{70.0:14.3f}07{80.0:14.3f}37\n"
    )
    ds = rp.load(stream, useindicators=True)
    assert ds.L5Qlli.item() == 1
    assert ds.L7Qlli.item() == 0
    assert ds.L8Qlli.item() == 3
    assert "C5Qlli" not in ds
    assert "L8Qlli" not in rp.load(stream)
