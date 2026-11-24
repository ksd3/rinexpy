"""Precise and wide epoch ranges in SP3 orbit interpolation."""

from datetime import datetime

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native


def _orbit(times):
    values = np.broadcast_to(np.arange(len(times))[:, None, None], (len(times), 1, 3))
    return xr.Dataset(
        {"position": (("time", "sv", "ECEF"), values)},
        coords={"time": times, "sv": ["G01"], "ECEF": ["x", "y", "z"]},
    )


@pytest.mark.parametrize("numpy_only", [False, True])
def test_irregular_archive_preserves_nanoseconds(monkeypatch, numpy_only):
    if numpy_only:
        monkeypatch.setattr(_native, "have_interpolate_sp3", lambda: False)
    start = np.datetime64("2020-01-01", "ns")
    last = start + np.timedelta64(500, "D")
    orbit = _orbit([start, last, last + 2])
    query = [last + 1, last, np.datetime64("NaT"), last + 1]
    values = rp.interpolate_sp3(orbit, query, order=1).position.values
    np.testing.assert_array_equal(values[:, 0, 0], [1.5, 1.0, np.nan, 1.5])


def test_timezone_and_nanoseconds_are_normalized_together():
    start = np.datetime64("2024-01-01", "ns")
    orbit = _orbit([start, start + 2])
    query = ["2023-12-31T20:00:00.000000001-04:00", "2024-01-01T00:00:00.000000002Z"]
    actual = rp.interpolate_sp3(orbit, query)
    np.testing.assert_array_equal(actual.time.values, [start + 1, start + 2])
    np.testing.assert_array_equal(actual.position.values[:, 0, 0], [0.5, 1.0])


@pytest.mark.parametrize(
    "query",
    [np.datetime64("2601-01-01"), datetime(1400, 1, 1), "2024-01-01T00:00:00.000000000001"],
)
def test_orbit_queries_do_not_wrap_or_truncate(query):
    start = np.datetime64("2024-01-01", "ns")
    orbit = _orbit([start, start + 2])
    with pytest.raises(ValueError, match=r"datetime64\[ns\]"):
        rp.interpolate_sp3(orbit, query)


def test_orbit_source_must_fit_nanoseconds():
    orbit = _orbit(["2300-01-01", "2300-01-02"])
    with pytest.raises(ValueError, match=r"datetime64\[ns\]"):
        rp.interpolate_sp3(orbit, "2300-01-01T00:15:00")


def test_orbit_interval_larger_than_signed_ns():
    low = np.datetime64(-8_000_000_000_000_000_000, "ns")
    high = np.datetime64(8_000_000_000_000_000_000, "ns")
    orbit = _orbit([low, high])
    q = np.datetime64("1970-01-01", "ns")
    np.testing.assert_array_equal(rp.interpolate_sp3(orbit, q).position.values, 0.5)
    assert np.isnan(rp.interpolate_sp3(orbit, q, max_gap=1e10).position.values).all()
