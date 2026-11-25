"""Tests for SP3 Lagrange interpolation."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

import rinexpy as rp
from rinexpy.interp import interpolate_sp3

from .conftest import fixture


def test_interp_at_source_epoch_recovers_input():
    """Interpolating at an existing epoch returns the original values."""
    sp3 = rp.load_sp3(fixture("igs19362.sp3c"))
    t0 = sp3.time.values[5]
    result = interpolate_sp3(sp3, t0.astype("datetime64[us]").astype(datetime))
    truth = sp3.position.isel(time=5)
    np.testing.assert_allclose(result.position.values, truth.values, rtol=1e-6, atol=1e-3)


def test_interp_midpoint_on_orbit():
    """Interpolated position halfway between two source epochs lies on the
    orbit shell — i.e. its radius is similar to the source radii.

    (Lagrange-10 can overshoot a per-component bounding box; the
    physically meaningful invariant is that the satellite stays on its
    ~26000 km orbit.)
    """
    sp3 = rp.load_sp3(fixture("igs19362.sp3c"))
    t0 = sp3.time.values[10].astype("datetime64[us]").astype(datetime)
    t1 = sp3.time.values[11].astype("datetime64[us]").astype(datetime)
    midpoint_dt = t0 + (t1 - t0) / 2

    result = interpolate_sp3(sp3, midpoint_dt)
    p_mid = result.position.values
    p0 = sp3.position.isel(time=10).values
    # GPS positions are stored in km in SP3; orbit radius ~26600 km.
    finite = np.isfinite(p_mid).all(axis=-1) & np.isfinite(p0).all(axis=-1)
    r_mid = np.sqrt((p_mid[finite] ** 2).sum(axis=-1))
    r_src = np.sqrt((p0[finite] ** 2).sum(axis=-1))
    # Tolerance: 0.5% — Lagrange-10 between adjacent SP3 epochs is good
    # to a few hundred meters out of ~26000 km.
    assert np.allclose(r_mid, r_src, rtol=5e-3)


def test_interp_batch():
    """Interpolating an array of times returns a Dataset with that time axis."""
    sp3 = rp.load_sp3(fixture("igs19362.sp3c"))
    t0 = sp3.time.values[5].astype("datetime64[us]").astype(datetime)
    queries = [t0 + timedelta(seconds=s) for s in (0, 60, 120, 180)]
    result = interpolate_sp3(sp3, np.array(queries, dtype="datetime64[ns]"))
    assert result.time.size == 4


def test_exact_match_survives_missing_neighbors_and_keeps_units():
    sp3 = rp.load_sp3(fixture("igs19362.sp3c"))
    sp3.position.values[4, 1] = np.nan
    q = sp3.time.isel(time=5)
    result = rp.interpolate_sp3(sp3, q)
    assert result.position.dims == ("sv", "ECEF")
    np.testing.assert_array_equal(result.position.values, sp3.position.values[5])
    assert result.position.attrs["units"] == "km"


def test_interp_handles_fine_epochs_and_irregular_grid(monkeypatch):
    import xarray as xr

    from rinexpy import _native

    start = np.datetime64("2024-01-02", "ns")
    grid = np.array([0, 10, 18, 21, 40, 91])
    xyz = np.arange(3.0) + grid[:, None, None] ** 2
    ds = xr.Dataset(
        {"position": (("time", "sv", "ECEF"), xyz)},
        coords={"time": start + grid, "sv": ["G01"], "ECEF": ["x", "y", "z"]},
    )
    queries = start + np.array([11, 6, 90, 18, 11])
    for force_numpy in (False, True):
        if force_numpy:
            monkeypatch.setattr(_native, "have_interpolate_sp3", lambda: False)
        p = rp.interpolate_sp3(ds, queries, order=2)
        np.testing.assert_allclose(p.position.values[:, 0, 0], [121, 36, 8100, 324, 121])
        gap = rp.interpolate_sp3(ds, queries, order=2, max_gap=1.1e-8)
        np.testing.assert_allclose(gap.position.values[:, 0, 0], [121, 36, np.nan, 324, 121])


def test_interp_outside_coverage_empty_and_invalid_inputs():
    import pytest

    sp3 = rp.load_sp3(fixture("igs19362.sp3c"))
    q = sp3.time.values[0] - np.timedelta64(1, "s")
    assert np.isfinite(rp.interpolate_sp3(sp3, q).position.values).any()
    missing = rp.interpolate_sp3(sp3, [q, np.datetime64("NaT", "ns")], extrapolate=False)
    assert np.isnan(missing.position.values).all()
    assert rp.interpolate_sp3(sp3, []).sizes["time"] == 0
    with pytest.raises(ValueError, match="order"):
        rp.interpolate_sp3(sp3, q, order=-1)
    with pytest.raises(ValueError, match="strictly increasing"):
        rp.interpolate_sp3(sp3.isel(time=[0, 0]), q)
    with pytest.raises(ValueError, match="nonempty"):
        rp.interpolate_sp3(sp3.isel(time=[]), q)
