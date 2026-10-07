"""Verify phase statistics with literal overlapping-window sums."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp


def _series(data, steps=None, ends=()):
    if steps is None:
        steps = np.full(len(data) - 1, 250)
    times = np.datetime64("2024-01-01", "ns") + np.cumsum([0, *steps]).astype("timedelta64[ms]")
    starts = np.zeros(len(data), bool)
    starts[list(ends)] = True
    return xr.DataArray(
        data,
        dims="time",
        coords={"time": times, "clock_break": ("time", starts)},
        attrs={"units": "s"},
    )


def _reference(series, m, dt):
    x = series.values
    t = series.time.values
    steps = np.diff(t) / np.timedelta64(1, "s")
    breaks = series.clock_break.values

    def windows(width):
        for i in range(len(x) - width + 1):
            j = i + width
            if (
                np.isfinite(x[i:j]).all()
                and not breaks[i + 1 : j].any()
                and (steps[i : j - 1] == dt).all()
            ):
                yield x[i:j]

    def dev(differences, scale):
        n = len(differences)
        if not n:
            return np.nan, n
        return math.sqrt(sum(value**2 for value in differences) / (scale * n)) / (m * dt), n

    allan = [z[0] - 2 * z[m] + z[2 * m] for z in windows(2 * m + 1)]
    modified = [
        sum(z[i] - 2 * z[i + m] + z[i + 2 * m] for i in range(m)) / m for z in windows(3 * m)
    ]
    hadamard = [z[3 * m] - 3 * z[2 * m] + 3 * z[m] - z[0] for z in windows(3 * m + 1)]
    return {"oadev": dev(allan, 2), "mdev": dev(modified, 2), "ohdev": dev(hadamard, 6)}


@pytest.mark.parametrize("broken", [False, True])
def test_all_windows_agree_with_scalar_phase_differences(broken):
    x = np.random.default_rng(416).normal(size=160) * 1e-9
    steps = np.full(159, 250)
    if broken:
        steps[23] = 500
        x[[6, 69, 84]] = [np.nan, np.inf, -np.inf]
    series = _series(x, steps, [54, 113] if broken else [])
    dt = 0.25
    tau = np.array([1, 2, 3, 7, 12, 17, 24, 48, 79, 80, 100]) * dt
    result = rp.clock_stability(series, [*tau[::-1], *tau])
    np.testing.assert_array_equal(result.tau, tau)
    assert result.attrs["sample_interval_s"] == dt
    for row in result.tau.values:
        m = int(row / dt)
        reference = _reference(series, m, dt)
        for key, (value, count) in reference.items():
            assert result[f"n_{key}"].sel(tau=row) == count
            np.testing.assert_allclose(result[key].sel(tau=row), value, rtol=2e-13)
        tdev = reference["mdev"][0] * row / math.sqrt(3)
        np.testing.assert_allclose(result.tdev.sel(tau=row), tdev, rtol=2e-13)


def test_linear_phase_quadratic_drift_and_smallest_windows():
    linear = np.arange(21.0)
    actual = rp.clock_stability(linear, sample_interval_s=2)
    np.testing.assert_array_equal(actual.tau, [2, 4, 8, 16])
    np.testing.assert_array_equal(actual.oadev, 0)
    np.testing.assert_array_equal(actual.mdev.dropna("tau"), 0)
    assert np.isnan(actual.mdev[-1])
    quadratic = rp.clock_stability((linear + 1) ** 2, sample_interval_s=1)
    np.testing.assert_allclose(quadratic.oadev, np.sqrt(2) * quadratic.tau)
    np.testing.assert_array_equal(quadratic.ohdev.dropna("tau"), 0)
    single = rp.clock_stability(_series([0, 0, 1]))
    assert single.n_oadev.item() == single.n_mdev.item() == 1
    assert single.mdev.item() == single.oadev.item()
    assert single.n_ohdev.item() == 0 and np.isnan(single.ohdev.item())


def test_no_bridging_interior_gaps_or_jumps_with_perfect_endpoints():
    x = np.arange(5.0)
    for series in [_series(x, ends=[1]), _series([0, np.nan, 2, 3, 4])]:
        ds = rp.clock_stability(series, taus=0.5)
        assert ds.n_oadev.item() == 0
        assert np.isnan(ds.oadev.item())
    ds = rp.clock_stability(_series([0, 0, 1, 1, 1, 1], ends=[2]))
    assert ds.n_oadev[0] == 2
    assert ds.oadev[0] == 0


def test_fractional_intervals_and_ambiguous_cadence():
    series = _series(np.arange(12.0), steps=[300] * 11)
    assert rp.clock_stability(series, [0.9, 0.3]).n_mdev.sel(tau=0.9) == 4
    irregular = _series(np.arange(5.0), steps=[250, 500] * 2)
    with pytest.raises(ValueError, match="ambiguous"):
        rp.clock_stability(irregular)
    assert rp.clock_stability(irregular, sample_interval_s=0.25).n_oadev.sum() == 0


@pytest.mark.parametrize("spacing", [0, -0.5, np.nan, np.inf, 1e-12])
def test_reject_invalid_spacing(spacing):
    with pytest.raises(ValueError, match="sample_interval_s"):
        rp.clock_stability([1, 2, 3], sample_interval_s=spacing)


def test_reject_insufficient_samples_wrong_units_or_invalid_epochs():
    with pytest.raises(ValueError, match="sample_interval_s"):
        rp.clock_stability([0, 1, 2])
    with pytest.raises(ValueError, match="at least three"):
        rp.clock_stability([1, 2], sample_interval_s=1)
    with pytest.raises(ValueError, match="seconds"):
        rp.clock_stability(_series([1, 2, 3]).assign_attrs(units="m"))
    with pytest.raises(ValueError, match="increasing"):
        rp.clock_stability(_series([1, 2, 3], [0, 100]))
    with pytest.raises(ValueError, match="integer multiples"):
        rp.clock_stability(_series([0, 1, 2]), taus=0.3)
    with pytest.raises(ValueError, match="averaging time"):
        rp.clock_stability(_series([0, 1, 2]), taus=[])
    with pytest.raises(ValueError, match="nanosecond-aligned"):
        rp.clock_stability(_series([0, 1, 2]).assign_coords(time_residual_ps=("time", [0, 2, 0])))
