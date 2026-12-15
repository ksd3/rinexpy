"""Independent phase-delay and rolling-window checks for the TEC rate index."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.ionosphere import _window_std


def _phase(tec, freq):
    # Common geometric range rate plus a frequency-dependent phase advance.
    metres = (2.1e7 + np.arange(len(tec)) * 4300.0) - 40.3e16 * tec / freq**2
    return metres * freq / 299792458.0 + 15000.0


def _gps(rates, times=None):
    rates = np.asarray(rates, float)
    if times is None:
        times = np.arange(len(rates) + 1, dtype=float) * 30
    tec = 40 + np.r_[0, np.cumsum(rates * np.diff(times) / 60.0)]
    return xr.Dataset(
        {
            "L1C": (("time", "sv"), _phase(tec, 1575.42e6)[:, None]),
            "L2W": (("time", "sv"), _phase(tec, 1227.6e6)[:, None]),
        },
        coords={"time": times, "sv": ["G10"]},
        attrs={"marker_name": "TEST"},
    )


def test_roti_uses_signed_rates_ten_complete_intervals_and_exact_boundary():
    rates = np.array([1.0, 2.5, -3.5, 27, 1, -1, 2, 3, 0, 5, 4, 5, 2, 5])
    obs = _gps(rates)
    original = obs.copy(deep=True)
    data = rp.roti(obs)
    xr.testing.assert_identical(obs, original)
    assert data.rot.attrs["units"] == data.roti.attrs["units"] == "TECU/min"
    assert data.attrs["marker_name"] == "TEST"
    assert data.attrs["min_samples"] == 10
    assert data.l1.item() == "L1C"
    assert data.l2.item() == "L2W"
    np.testing.assert_allclose(data.rot[:, 0], np.r_[np.nan, rates], atol=3e-7)
    np.testing.assert_array_equal(data.n_samples[:, 0], np.minimum(np.arange(15), 10))
    assert np.isnan(data.roti[:10]).all()
    expected = [np.std(rates[i - 10 : i]) for i in range(10, len(rates) + 1)]
    np.testing.assert_allclose(data.roti[10:, 0], expected, atol=2e-7)
    reversed_bands = rp.roti(obs.sel(sv="G10"), bands=(2, 1))
    assert reversed_bands.l1.item() == "L2W"
    np.testing.assert_allclose(reversed_bands.rot, data.rot)


def test_roti_restarts_on_lock_power_gap_and_supplied_cycle_slips():
    times = np.arange(31, dtype=float) * 30
    times[23:] += 90
    obs = _gps(np.arange(30), times)
    obs.L1C.values[3, 0] = np.nan
    obs.L2W.values[7, 0] = 0
    lli = np.zeros((31, 1))
    lli[11, 0] = 1
    lli[14, 0] = 2
    obs["L1Clli"] = (("time", "sv"), lli)
    obs.coords["epoch_flag"] = ("time", (np.arange(31) == 19).astype(int))
    obs.L1C.values[26:] += 7.0
    result = rp.roti(obs, slip_masks={"G10": np.arange(31) == 26}, min_samples=2)
    starts = [0, 4, 8, 11, 15, 19, 23, 26]
    np.testing.assert_array_equal(np.flatnonzero(result.arc_start), starts)
    invalid = sorted([*starts, 3, 7, 14])
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(result.rot)), invalid)
    assert (result.n_samples.values[invalid] == 0).all()
    assert result.n_samples[27, 0] == 1
    assert result.n_samples[-1, 0] == 4
    assert result.roti[-1, 0].item() == pytest.approx(np.std([26, 27, 28, 29]), abs=3e-7)
    included = rp.roti(obs, reject_half_cycle=False, max_gap_s=200)
    assert included.arc_start[14, 0] and included.arc_start[15, 0]
    assert included.rot[23, 0].item() == pytest.approx(22.0)
    assert included.rot[26, 0].item() > 40.0


@pytest.mark.parametrize("ddof", [0, 1])
def test_roti_irregular_time_against_scalar_oracle(ddof):
    rng = np.random.default_rng(9361)
    times = np.r_[0, rng.choice([1, 2, 3, 4], 1000).cumsum()]
    rates = rng.normal(0, 0.8, size=1000)
    obs = _gps(rates, times)
    obs["time"] = np.datetime64("2024-05-10T23:01", "ns") + times.astype("timedelta64[s]")
    obs.L1C.values[::117, 0] = np.nan
    result = rp.roti(obs, window_s=121, min_samples=5, max_gap_s=5, ddof=ddof)
    track = []
    for i, time in enumerate(times):
        if i % 117 in (0, 1):
            track = []
        else:
            track.append((time, rates[i - 1]))
        sample = [v for stamp, v in track if stamp > time - 121]
        assert result.n_samples.values[i, 0] == len(sample)
        if len(sample) >= 5:
            assert result.roti.values[i, 0] == pytest.approx(np.std(sample, ddof=ddof), abs=4e-6)
        else:
            assert np.isnan(result.roti.values[i, 0])


def test_large_outlier_outside_window_cannot_pollute_subsequent_results():
    rates = np.arange(1024, dtype=float) * 1e-4 + 1e6
    rates[250] = 1e16
    counts = np.minimum(300, np.arange(len(rates)) + 1)
    result = _window_std(rates, counts, 2, 0)
    np.testing.assert_allclose(result[550:], np.std(rates[251:551]), rtol=1e-8)
    assert result[549] > 1e13


def test_roti_frequency_channels_and_missing_pairs():
    rates = np.arange(14) * 0.3
    tec = 20 + np.r_[0, np.cumsum(rates / 2)]
    freq1 = [1575.42e6, 1602.0e6 - 5 * 0.5625e6, 1575.42e6, 1575.42e6]
    freq2 = [1227.60e6, 1246.0e6 - 5 * 0.4375e6, 1176.45e6, 1227.6e6]
    phases = np.column_stack([_phase(tec, f) for f in freq2])
    l2, l5 = phases.copy(), phases.copy()
    l2[:, 2:] = np.nan
    l5[:, [0, 1, 3]] = np.nan
    ds = xr.Dataset(
        {
            "L1C": (("time", "sv"), np.column_stack([_phase(tec, f) for f in freq1])),
            "L2C": (("time", "sv"), l2),
            "L5X": (("time", "sv"), l5),
        },
        coords={"time": np.arange(15) * 30, "sv": ["G01", "R05", "E12", "G02"]},
        attrs={"glonass_slot_freq": "  1 R05 -5"},
    )
    result = rp.roti(ds.transpose())
    np.testing.assert_allclose(result.f2_hz, [*freq2[:3], np.nan])
    np.testing.assert_allclose(result.rot.values[1:, :3], np.tile(rates[:, None], 3), atol=3e-7)
    assert np.isnan(result.rot.values[:, -1]).all()
    assert not result.arc_start.values[:, -1].any()
    assert not result.n_samples.values[:, -1].any()
    ds.attrs.clear()
    assert np.isnan(rp.roti(ds).rot.sel(sv="R05")).all()


def test_subnanosecond_time_residual_kept_and_used_for_window_membership():
    ds = _gps(np.arange(5))
    ds["time"] = np.datetime64("2025-01-01", "ns") + np.arange(6) * np.timedelta64(30, "s")
    ds.coords["time_residual_ps"] = ("time", [0, 1, 0, 0, 1, 0])
    result = rp.roti(ds, window_s=60)
    assert result.n_samples.values[:, 0].tolist() == [0, 1, 2, 3, 2, 2]
    np.testing.assert_array_equal(result.time_residual_ps, ds.time_residual_ps)
    with pytest.raises(ValueError, match="time_residual_ps"):
        rp.roti(
            ds, slip_masks={"G10": xr.DataArray([False] * 6, coords={"time": ds.time.variable})}
        )


@pytest.mark.parametrize("length", [0, 1, 2])
def test_short_inputs_return_no_index(length):
    obs = _gps(np.arange(4)).isel(time=slice(length))
    result = rp.roti(obs)
    assert result.roti.shape == (length, 1)
    assert np.isnan(result.roti).all()
    assert rp.roti(obs.isel(sv=slice(0))).roti.shape == (length, 0)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("window_s", 0),
        ("window_s", np.inf),
        ("window_s", False),
        ("min_samples", 1),
        ("min_samples", 2.1),
        ("ddof", 2),
        ("ddof", True),
        ("max_gap_s", np.nan),
    ],
)
def test_bad_options(name, value):
    with pytest.raises(ValueError, match=name):
        rp.roti(_gps(np.arange(4)), **{name: value})


def test_decimal_sampling_interval_needs_no_extra_epoch():
    ds = _gps(np.arange(1000), np.arange(1001) / 10)
    result = rp.roti(ds, window_s=3.0)
    assert result.attrs["min_samples"] == 30
    assert result.roti.count().item() == 971
    assert result.n_samples[-1, 0] == 30
