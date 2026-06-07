"""Inclusive time filtering across the low-level, bulk and streaming readers."""

from datetime import UTC, datetime, timedelta, timezone
from io import StringIO

import numpy as np
import pytest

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
