"""Formal satellite-product range error at known receiver positions."""

import numpy as np
import pytest
import xarray as xr

from rinexpy.sp3 import load_sp3, sp3_range_sigma

from .conftest import fixture

_RX = np.array([4789028.4701, 176610.0133, 4195017.0310])
_C = 299_792_458.0


def _orbit():
    ds = load_sp3(fixture("igs19362.sp3c"), include_accuracy=True).isel(time=slice(3), sv=slice(2))
    ds.position_clock_correlation.values[:] = 0
    return ds


def test_published_uncertainties_require_an_explicit_missing_correlation_policy():
    ds = load_sp3(fixture("igs19362.sp3c"), include_accuracy=True)
    assert sp3_range_sigma(ds, _RX).isnull().all()
    sigma = sp3_range_sigma(ds, _RX, assume_independent=True)
    assert sigma.name == "range_sigma" and sigma.units == "m"
    assert sigma.count().item() == 2879
    assert sigma.sel(sv="G04").isnull().all()
    assert sigma.sel(sv="G01").values[0] == pytest.approx(0.00780880, abs=5e-9)
    assert sigma.clock_term == "included" and sigma.missing_correlations == "zero"
    assert sigma.time_system == ds.time_system
    assert sigma.coord_sys == ds.coord_sys


def test_projected_covariance_matches_independent_finite_difference():
    rng = np.random.default_rng(292)
    ds = _orbit()
    target = np.zeros_like(ds.clock.values)
    before = ds.copy(deep=True)
    for i, j in np.ndindex(target.shape):
        # Build a positive definite correlation from random unit vectors.
        a = rng.normal(size=(4, 6))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        corr = a @ a.T
        ds.position_clock_correlation.values[i, j] = corr[np.triu_indices(4, 1)]
        std = np.r_[ds.position_sigma.values[i, j], ds.clock_sigma.values[i, j]]
        covariance = np.diag(std) @ corr @ np.diag(std)
        x = np.r_[1000 * ds.position.values[i, j], 1e-6 * ds.clock.values[i, j]]

        def model(z):
            return np.linalg.norm(z[:3] - _RX) - _C * z[3]

        steps = np.diag([10, 10, 10, 1e-6])
        gradient = np.array(
            [
                (model(x + delta) - model(x - delta)) / (2 * delta[k])
                for k, delta in enumerate(steps)
            ]
        )
        target[i, j] = np.sqrt(gradient @ covariance @ gradient)
    out = sp3_range_sigma(ds, _RX)
    np.testing.assert_allclose(out, target, rtol=2e-9)
    xr.testing.assert_identical(ds.position, before.position)
    xr.testing.assert_identical(ds.clock_sigma, before.clock_sigma)


def test_clock_sign_and_partial_coefficients():
    ds = _orbit().isel(time=[0], sv=[0])
    ds.position.values[:] = (_RX + [20_000_000, 0, 0]) * 1e-3
    ds.position_sigma.values[:] = 0.02
    ds.clock_sigma.values[:] = 0.03 / _C
    ds.position_clock_correlation.values[:] = [0, 0, 0.75, 0, np.nan, np.nan]
    assert sp3_range_sigma(ds, _RX).isnull()
    expected = np.sqrt(0.02**2 + 0.03**2 - 2 * 0.75 * 0.02 * 0.03)
    # Filling missing coefficients must retain the reported x-clock term.
    actual = sp3_range_sigma(ds, _RX, assume_independent=True)
    assert actual.item() == pytest.approx(expected)
    assert sp3_range_sigma(ds, _RX, include_clock=False).item() == pytest.approx(0.02)
    subset = ds.sel(correlation_pair=["xc", "yz"])
    assert sp3_range_sigma(subset, _RX).isnull()
    xr.testing.assert_identical(sp3_range_sigma(subset, _RX, assume_independent=True), actual)
    ds.position_clock_correlation.values[:] = [0, 0, -0.75, 0, 0, 0]
    assert sp3_range_sigma(ds, _RX).item() > np.hypot(0.02, 0.03)


def test_position_only_does_not_require_clock_terms_or_guess_correlations():
    ds = _orbit()
    expected = sp3_range_sigma(ds, _RX, include_clock=False)
    no_clock = ds.drop_vars(["clock", "clock_sigma"]).sel(correlation_pair=["yz", "xy", "xz"])
    xr.testing.assert_identical(sp3_range_sigma(no_clock, _RX, include_clock=False), expected)
    with pytest.raises(ValueError, match="include_accuracy"):
        sp3_range_sigma(no_clock, _RX)
    no_ep = no_clock.drop_vars("position_clock_correlation")
    assert sp3_range_sigma(no_ep, _RX, include_clock=False).isnull().all()
    independent = sp3_range_sigma(no_ep, _RX, include_clock=False, assume_independent=True)
    np.testing.assert_array_equal(expected, independent)


def test_invalid_or_indefinite_coefficients_are_masked_per_cell():
    ds = _orbit()
    ds.position_clock_correlation.values[0, 0] = [0.9, 0.9, 0, -0.9, 0, 0]
    ds.position_clock_correlation.values[1, 0, 4] = 1.01
    ds.position_clock_correlation.values[2, 0, 5] = np.inf
    ds.position_clock_correlation.values[0, 1, 4] = 1.0
    sigma = sp3_range_sigma(ds, _RX, assume_independent=True)
    assert sigma.isel(sv=0).isnull().all()
    assert sigma.isel(sv=1).notnull().all()  # Include semidefinite matrices.
    assert sp3_range_sigma(ds, _RX, include_clock=False).count().item() == 5


def test_missing_product_values_and_geometry_are_never_valid_measurements():
    ds = _orbit()
    ds.position.values[0, 0] = 0
    ds.position_sigma.values[0, 1, 1] = -0.05
    ds.clock.values[1, 0] = 999999.999999
    ds.clock_sigma.values[1, 1] = np.nan
    ds.position.values[2, 0] = _RX / 1000
    out = sp3_range_sigma(ds, _RX)
    assert out.count().item() == 1
    assert out[2, 1].notnull()
    assert sp3_range_sigma(ds, _RX, include_clock=False).count().item() == 3
    ds["position"] = ds.position * 1000
    ds["clock"] = ds.clock * 1e-6
    ds.position.attrs["units"] = "m"
    ds.clock.attrs["units"] = "s"
    xr.testing.assert_allclose(sp3_range_sigma(ds, _RX), out)


def test_aligned_trajectory_and_reordered_xyz_and_pair_axes():
    ds = _orbit()
    ds.position_clock_correlation.values[:] = [0.25, 0.2, 0, -0.1, 0.125, -0.16]
    trajectory = _RX + np.arange(9).reshape(3, 3) * 50_000
    expected = sp3_range_sigma(ds, trajectory)
    for i, receiver in enumerate(trajectory):
        np.testing.assert_allclose(expected[i], sp3_range_sigma(ds, receiver)[i])
    xyz = xr.DataArray(
        trajectory,
        dims=("time", "ECEF"),
        coords={"time": ds.time, "ECEF": ["X", "Y", "Z"]},
        attrs={"units": "m", "time_system": "GPST"},
    )
    moved = xyz.isel(time=[2, 0, 1], ECEF=[2, 0, 1]).transpose()
    reordered = ds.isel(ECEF=[1, 2, 0], correlation_pair=[5, 2, 4, 1, 0, 3]).transpose()
    xr.testing.assert_identical(sp3_range_sigma(reordered, moved), expected)
    trajectory[1] = np.nan
    trajectory[2] = 0
    assert sp3_range_sigma(ds, trajectory).isel(time=slice(1, None)).isnull().all()
    with pytest.raises(ValueError, match="cover"):
        sp3_range_sigma(ds, xyz.isel(time=slice(1)))
    with pytest.raises(ValueError, match="time_system"):
        sp3_range_sigma(ds, xyz.assign_attrs(time_system="UTC"))
    with pytest.raises(ValueError, match="coord_sys"):
        sp3_range_sigma(ds, xyz.assign_attrs(coord_sys="unknown"))
    with pytest.raises(ValueError, match="sub-nanosecond"):
        sp3_range_sigma(ds, xyz.assign_coords(time_residual_ps=("time", [0, 10, 0])))


def test_invalid_input_shapes_units_and_empty_selection():
    ds = _orbit()
    with pytest.raises(ValueError, match="include_accuracy"):
        sp3_range_sigma(load_sp3(fixture("minimal.sp3c")), _RX)
    for xyz in ([0, 0, 0], [np.nan, 1, 2], [1, 2], [_RX, _RX]):
        with pytest.raises(ValueError, match="receiver_ecef_m"):
            sp3_range_sigma(ds, xyz)
    assert sp3_range_sigma(ds.isel(time=[]), _RX).shape == (0, 2)
    assert sp3_range_sigma(ds.isel(sv=[]), _RX).shape == (3, 0)
    ds.clock_sigma.attrs["units"] = "ns"
    with pytest.raises(ValueError, match="clock_sigma"):
        sp3_range_sigma(ds, _RX)


def test_correlated_blocks_keep_each_sample_and_skip_nonfinite_entries():
    ds = _orbit().isel(time=[0], sv=[0])
    ds.position_clock_correlation.values[:] = [0.05, 0.2, 0, 0.25, 0.1, -0.1]
    one = sp3_range_sigma(ds, _RX).item()
    extended = ds.isel(time=np.zeros(16_389, dtype=int))
    extended.position_clock_correlation.values[2, 0, 0] = -2
    extended.clock_sigma.values[-2, 0] = np.nan
    result = sp3_range_sigma(extended, _RX)
    expected = np.full(result.shape, one)
    expected[[2, -2], :] = np.nan
    np.testing.assert_allclose(result, expected)
