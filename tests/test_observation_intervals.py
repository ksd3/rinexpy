"""Sub-microsecond spacing across text, streaming, deferred and NetCDF reads."""

from datetime import timedelta
from io import StringIO

import numpy as np
import pytest

import rinexpy as rp
from rinexpy._time import _interval_ticks, normalize_interval

from .test_met import _fields, _header
from .test_obs2 import _obs2_stream
from .test_obs3 import _obs3_stream


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("interval", "values"),
    [
        (0.1, [1, 2, 4]),
        (np.float32(0.1), [1, 2, 4]),
        (0.1000001, [1, 3, 5]),
        (0.0000002, [1, 2, 4]),
        (0, [1, 2, 3, 4, 5]),
    ],
)
def test_interval_at_a_seventh_fractional_digit(legacy, interval, values):
    stamps = [0, 1000000, 1000001, 2000001, 2000002]
    if legacy:
        text = _obs2_stream(
            "".join(
                f" 19  7 19  0  0  0.{tick:07}  0  1G01\n{i:14.3f}\n"
                for i, tick in enumerate(stamps, 1)
            )
        )
        code = "C1"
    else:
        text = _obs3_stream(
            "".join(
                f"> 2019 07 19 00 00 00.{tick:07}  0  1\nG01{i:14.3f}\n"
                for i, tick in enumerate(stamps, 1)
            )
        )
        code = "C1C"
    np.testing.assert_equal(rp.load(text, interval=interval)[code].values[:, 0], values)
    parts = rp.iter_obs_chunks(text, interval=interval, chunk_size=1)
    assert [block[code].item() for block in parts] == values


def _picoseconds():
    return _obs3_stream(
        "".join(
            f"> 2019 07 19 00 00 00.0000000  0  1                      {tick:05}\nG01{tick:14.3f}\n"
            for tick in [998, 999, 1000, 1001, 1003]
        ),
        version="4.02",
    )


def _check_steps(data):
    np.testing.assert_equal(data.C1C.values[:, 0], [998, 1000, 1003])
    np.testing.assert_equal(data.time_residual_ps.values, [998, 0, 3])


def test_interval_and_inferred_cadence_at_a_nanosecond_boundary():
    source = _picoseconds()
    assert rp.rinexobs3(source).attrs["interval"] == 1e-12
    _check_steps(rp.load(source, interval=2e-12))
    parts = rp.iter_obs_chunks(source, chunk_size=1, interval=2e-12)
    assert [part.C1C.item() for part in parts] == [998, 1000, 1003]


def test_picosecond_intervals_in_deferred_reads(tmp_path):
    pytest.importorskip("dask.array")
    path = tmp_path / "fast.rnx"
    path.write_text(_picoseconds().getvalue())
    ds = rp.load_lazy([path], strict=True, interval=2e-12, chunk_size=1)
    _check_steps(ds.compute())


def test_picosecond_intervals_in_netcdf(tmp_path):
    pytest.importorskip("netCDF4")
    path = tmp_path / "fast.nc"
    rp.load(_picoseconds(), out=path)
    with rp.load(path, interval=2e-12) as data:
        _check_steps(data)


def test_met_minimum_separation_applies_at_the_actual_record_times():
    text = _header() + "".join(
        f" 2018 07 19 00 01 {second:02}" + _fields(900 + second, 15, 55) + "\n"
        for second in (1, 2, 3)
    )
    data = rp.load_met(StringIO(text), interval=1.0000001)
    np.testing.assert_equal(data.PR.values, [901, 903])


@pytest.mark.parametrize("invalid", [timedelta(microseconds=-1), -1e-14, np.nan, np.inf, -np.inf])
def test_invalid_intervals_are_rejected_before_decimation(invalid):
    with pytest.raises(ValueError, match="interval"):
        normalize_interval(invalid)
    with pytest.raises(ValueError, match="interval"):
        rp.load(_picoseconds(), interval=invalid)
    with pytest.raises(ValueError, match="interval"):
        next(rp.iter_obs_chunks(_picoseconds(), interval=invalid))


def test_minimum_separation_rounds_up_once_to_the_observation_resolution():
    import pandas as pd

    assert _interval_ticks(1.000000000001, resolution_ps=1) == 1_000_000_000_001
    assert _interval_ticks(1.000000000001, resolution_ps=1000) == 1_000_000_001
    assert _interval_ticks(pd.Timedelta("1001ns"), resolution_ps=1) == 1_001_000
    assert _interval_ticks(timedelta.max, resolution_ps=1000) == 86_399_999_999_999_999_999_000
    assert _interval_ticks(np.int64(3), resolution_ps=1) == 3_000_000_000_000
    for invalid in (True, np.timedelta64(1, "s"), "10"):
        with pytest.raises(TypeError, match="interval"):
            _interval_ticks(invalid, resolution_ps=1)
