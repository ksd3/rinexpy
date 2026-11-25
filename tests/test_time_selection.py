"""Inclusive time filtering across the low-level, bulk and streaming readers."""

from datetime import UTC, datetime, timedelta, timezone
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy._time import normalize_tlim

from .conftest import fixture
from .test_clk import _SAMPLE
from .test_obs2 import _obs2_stream
from .test_obs3 import _obs3_stream


def test_offset_bounds_are_utc_clock_readings():
    t0 = datetime(2019, 7, 19)
    assert normalize_tlim(("2019-07-18T20:00:00-04:00", "2019-07-19T00:00:00Z")) == (t0, t0)
    local = timezone(timedelta(hours=5, minutes=30))
    assert normalize_tlim((t0, datetime(2019, 7, 19, 5, 30, tzinfo=local))) == (t0, t0)
    with pytest.raises(ValueError, match="stop time"):
        normalize_tlim((t0, "2019-07-19T00:00:00+01:00"))
    with pytest.raises(TypeError, match="time bounds"):
        normalize_tlim((t0, 0))  # type: ignore[arg-type]


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_observation_offset_boundaries(version):
    if version == "2.11":
        stream = _obs2_stream(" 19  7 19  0  0  0.0000000  0  1G01\n         1.000\n")
        reader = rp.rinexobs2
    else:
        stream = _obs3_stream(
            "> 2019 07 19 00 00 00.0000000  0  1\nG01         1.000\n", version=version
        )
        reader = rp.rinexobs3
    bounds = ("2019-07-19T05:30:00+05:30", datetime(2019, 7, 19, tzinfo=UTC))
    (chunk,) = rp.iter_obs_chunks(stream, tlim=bounds)
    for obs in (reader(stream, tlim=bounds), rp.load(stream, tlim=bounds), chunk):
        np.testing.assert_equal(obs.time.values, np.array(["2019-07-19"], dtype="datetime64[ns]"))


def test_clock_and_nav_offset_boundaries():
    clk = rp.load_clk(StringIO(_SAMPLE), tlim=("2024-03-13T20:00:00-04:00", "2024-03-14T00:00:00Z"))
    np.testing.assert_equal(clk.time.values, np.array(["2024-03-14"], dtype="datetime64[ns]"))
    nav = rp.load(fixture("demo.10n"))
    stamp = nav.time.values[0].astype("datetime64[us]").item().replace(tzinfo=UTC)
    bounds = (stamp.astimezone(timezone(-timedelta(hours=8))).isoformat(), stamp)
    reload = rp.load(fixture("demo.10n"), tlim=bounds)
    np.testing.assert_equal(reload.time.values, nav.time.values[:1])


@pytest.mark.parametrize("version", ["2.11", "3.05"])
@pytest.mark.parametrize(
    "instant",
    [
        "2019-07-19T00:00:01.0000002",
        "2019-07-18T19:00:01.0000002-05:00",
        "20190719T000001.000000200Z",
        np.datetime64("2019-07-19T00:00:01.000000200"),
    ],
)
def test_exact_100ns_limits_survive_dispatch(version, instant):
    if version == "2.11":
        stream = _obs2_stream(
            "".join(f" 19  7 19  0  0  1.000000{i}  0  1G01\n{i:14.3f}\n" for i in [0, 2, 5, 9])
        )
        reader = rp.rinexobs2
    else:
        stream = _obs3_stream(
            "".join(f"> 2019 07 19 00 00 01.000000{i}  0  1\nG01{i:14.3f}\n" for i in [0, 2, 5, 9])
        )
        reader = rp.rinexobs3
    bounds = (instant, instant)
    (chunk,) = rp.iter_obs_chunks(stream, chunk_size=1, tlim=bounds)
    for obs in (reader(stream, tlim=bounds), rp.load(stream, tlim=bounds), chunk):
        assert obs.time.size == 1
        assert obs.time.values[0] == np.datetime64("2019-07-19T00:00:01.000000200")
    # No epoch lies strictly between 200 ns and 500 ns.
    between = ("2019-07-19T00:00:01.000000200001", "2019-07-19T00:00:01.000000499999")
    assert rp.load(stream, tlim=between).time.size == 0


def test_exact_picosecond_selection_and_rollover():
    stream = _obs3_stream(
        "".join(
            f"> 2019 07 19 00 00 01.9999999  0  1                      {i:05}\nG07{i:14.3f}\n"
            for i in [0, 99997, 99998, 99999]
        )
        + "> 2019 07 19 00 00 02.0000000  0  1\nG07         2.000\n",
        version="4.02",
    )
    instant = "2019-07-19T00:00:01.999999999998Z"
    bounds = (instant, instant)
    (chunk,) = rp.iter_obs_chunks(stream, tlim=bounds)
    for obs in (rp.load(stream, tlim=bounds), rp.rinexobs3(stream, tlim=bounds), chunk):
        assert obs.C1C.item() == 99998
        assert obs.time_residual_ps.item() == 998
    end = datetime(2019, 7, 19, 0, 0, 2)
    window = rp.load(stream, tlim=(instant, end))
    assert window.C1C.values[:, 0].tolist() == [99998, 99999, 2]
    assert window.time_residual_ps.values.tolist() == [998, 999, 0]
    with pytest.raises(ValueError, match="stop time"):
        rp.load(stream, tlim=("2019-07-19T00:00:01.999999999999", instant))


def test_clock_and_nav_exclude_samples_before_precise_lower_limit():
    # A closed sub-microsecond window can have no whole-microsecond samples.
    bounds = ("2024-03-14T00:00:00.000000000001", "2024-03-14T00:00:00.000000999999")
    assert rp.load_clk(StringIO(_SAMPLE), tlim=bounds).time.size == 0
    stamp = str(rp.load(fixture("demo.10n")).time.values[0]) + "001"
    assert rp.load(fixture("demo.10n"), tlim=(stamp, stamp)).time.size == 0


def test_high_precision_limits_validation_and_process_transfer():
    import pickle

    from rinexpy._time import observation_bounds

    instant = "1969-12-31T23:59:59.999999999999"
    norm = normalize_tlim((instant, instant))
    sent = pickle.loads(pickle.dumps(norm))
    assert observation_bounds(normalize_tlim(sent), resolution_ps=1) == (-1, -1)
    assert observation_bounds(normalize_tlim(sent), resolution_ps=1000) == (0, -1)
    with pytest.raises(ValueError, match="fractional"):
        normalize_tlim((instant, instant + "1"))
    with pytest.raises(ValueError, match="NaT"):
        normalize_tlim((np.datetime64("NaT", "ns"), instant))


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_precise_timestamp_only_reads_match_observation_axis(version, caplog):
    if version == "2.11":
        stream = _obs2_stream(
            " 19  7 19  0  0  1.0000002  0  1G01\n         2.000\n"
            " 19  7 19  0  0  1.0000005  0  1G01\n         5.000\n"
        )
        reader = rp.obstime2
    else:
        stream = _obs3_stream(
            "> 2019 07 19 00 00 01.0000002  0  1                      12345\nG01         2.000\n"
            "> 2019 07 19 00 00 01.0000003  6  1\nG01         3.000\n"
            "> 2019 07 19 00 00 01.0000005  0  1\nG01         5.000\n",
            version=version,
        )
        reader = rp.obstime3
    raw = reader(stream)
    precise = reader(stream, precise=True)
    xr.testing.assert_identical(rp.gettime(stream, precise=True), precise)
    assert "timestamps are unique" not in caplog.text
    assert raw.dtype == np.dtype("datetime64[us]")
    assert raw[0] == raw[1]
    assert precise.dtype == np.dtype("datetime64[ns]")
    assert precise.values[0] != precise.values[1]
    assert precise.name == "time"
    xr.testing.assert_identical(precise, rp.load(stream).time)
    if version == "4.02":
        assert precise.time_residual_ps.values.tolist() == [345, 0]
        assert precise.time_residual_ps.units == "ps"
    else:
        assert "time_residual_ps" not in precise.coords


def test_precise_times_keep_picoseconds_on_coincident_nanoseconds():
    stream = _obs3_stream(
        "> 2019 07 19 00 00 00.0000000  0  1                      00001\nG01         1.000\n"
        "> 2019 07 19 00 00 00.0000000  0  1                      00002\nG01         2.000\n",
        version="4.02",
    )
    times = rp.obstime3(stream, precise=True)
    assert times.values[0] == times.values[1]
    assert times.time_residual_ps.values.tolist() == [1, 2]
    stream = _obs3_stream(
        "> 2019 07 19 00 00 00.0000000  0  1                      0000x\nG01         1.000\n",
        version="4.02",
    )
    with pytest.raises(ValueError, match="picosecond"):
        rp.obstime3(stream, precise=True)
