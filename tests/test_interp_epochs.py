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
    orbit = _orbit([start, last, last + np.timedelta64(2, "ns")])
    query = [
        last + np.timedelta64(1, "ns"),
        last,
        np.datetime64("NaT", "ns"),
        last + np.timedelta64(1, "ns"),
    ]
    values = rp.interpolate_sp3(orbit, query, order=1).position.values
    np.testing.assert_array_equal(values[:, 0, 0], [1.5, 1.0, np.nan, 1.5])


def test_timezone_and_nanoseconds_are_normalized_together():
    start = np.datetime64("2024-01-01", "ns")
    orbit = _orbit([start, start + np.timedelta64(2, "ns")])
    query = ["2023-12-31T20:00:00.000000001-04:00", "2024-01-01T00:00:00.000000002Z"]
    actual = rp.interpolate_sp3(orbit, query)
    np.testing.assert_array_equal(
        actual.time.values, [start + np.timedelta64(1, "ns"), start + np.timedelta64(2, "ns")]
    )
    np.testing.assert_array_equal(actual.position.values[:, 0, 0], [0.5, 1.0])


@pytest.mark.parametrize(
    "query",
    [np.datetime64("2601-01-01"), datetime(1400, 1, 1), "2024-01-01T00:00:00.000000000001"],
)
def test_orbit_queries_do_not_wrap_or_truncate(query):
    start = np.datetime64("2024-01-01", "ns")
    orbit = _orbit([start, start + np.timedelta64(2, "ns")])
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


@pytest.mark.parametrize("order", [0, 1, 2, 5, 10, 15, 16, 19])
@pytest.mark.parametrize("nsv", [1, 2, 5])
def test_irregular_windows_reproduce_polynomials(monkeypatch, order, nsv):
    # Keep the queries interior to avoid conditioning the oracle on
    # high-order extrapolation. Distinct neighbours alone define each window.
    seconds = np.arange(39, dtype=np.int64) * 300 + (np.arange(39) * 13) % 37
    start = np.datetime64("2026-07-12", "ns")
    times = start + seconds * np.timedelta64(1, "s")
    offsets = np.arange(nsv)[:, None] + np.array([0.0, 1000.0, -1000.0])

    def coordinates(t):
        x = (t - 5400.0) / 300
        return 20_000.0 + offsets + (x ** min(order, 3))[:, None, None]

    ds = xr.Dataset(
        {"position": (("time", "sv", "ECEF"), coordinates(seconds))},
        coords={"time": times, "sv": np.arange(nsv), "ECEF": ["x", "y", "z"]},
    )
    # Changing windows in both directions exercises denominator reuse.
    nodes = np.array([14, 14, 11, 25, 13, 13, 14, 11])
    ns = np.array([1, 251_000_000_000, -1, 221_000_000_111, 0, 599, -13, 0])
    query = times[nodes] + ns.astype("timedelta64[ns]")
    expected = coordinates(seconds[nodes] + ns * 1e-9)
    actual = rp.interpolate_sp3(ds, query, order=order).position.values
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=0)
    monkeypatch.setattr(_native, "have_interpolate_sp3", lambda: False)
    numpy_result = rp.interpolate_sp3(ds, query, order=order).position.values
    np.testing.assert_allclose(actual, numpy_result, atol=2e-10, rtol=0)
