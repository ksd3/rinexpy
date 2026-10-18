"""Keep F14.3 phase discontinuities explicit when importing receiver logs."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp


def observation(values, code="L5A", flags=None):
    times = np.datetime64("2025-10-28", "ns") + np.arange(len(values)) * np.timedelta64(1, "s")
    ds = xr.Dataset(
        {code: (("time", "sv"), np.array(values)[:, None])}, coords={"time": times, "sv": ["I05"]}
    )
    if flags is not None:
        ds[code + "lli"] = (("time", "sv"), np.array(flags)[:, None])
    return ds


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("suffix", [".rnx", ".crx.gz"])
def test_large_phase_offsets_are_constant_until_next_overflow(tmp_path, version, suffix):
    if suffix.startswith(".crx"):
        pytest.importorskip("hatanaka")
    raw = [
        -1_447_627_302.125,
        -1_447_628_221.25,
        np.nan,
        -1_447_629_141.75,
        10_000_000_123.25,
        10_000_000_126.5,
    ]
    ds = observation(raw, flags=[6, 2, np.nan, np.nan, np.nan, 0])
    snapshot = ds.copy(deep=True)
    path = tmp_path / ("station" + suffix)
    with pytest.raises(ValueError, match="field width"):
        rp.to_rinex_obs(ds, path, version=version)
    rp.to_rinex_obs(ds, path, version=version, wrap_phase=True)
    reloaded = rp.load(path, useindicators=True)
    xr.testing.assert_identical(ds, snapshot)
    np.testing.assert_array_equal(
        reloaded.L5A.values[:, 0], [-447627302.125, -447628221.25, -447629141.75, 123.25, 126.5]
    )
    np.testing.assert_array_equal(reloaded.L5Alli.values[:, 0], [7, 2, np.nan, 1, 0])


@pytest.mark.parametrize(
    "value,expected,flag",
    [
        (-999999999.999, -999999999.999, np.nan),
        (9999999999.999, 9999999999.999, np.nan),
        (-999999999.9999, 1e9, 1),
        (9999999999.9999, 1e9, 1),
    ],
)
def test_export_handles_rounding_carry(tmp_path, value, expected, flag):
    ds = observation([value])
    path = rp.to_rinex_obs(ds, tmp_path / "rounding.rnx", wrap_phase=True)
    data = rp.load(path, useindicators=True)
    np.testing.assert_equal(data.L5A.item(), expected)
    np.testing.assert_equal(data.L5Alli.item(), flag)


def test_unrepresentable_inputs_still_fail(tmp_path):
    for code, value in (("C5A", 1e10), ("L5A", 1e100)):
        with pytest.raises(ValueError):
            rp.to_rinex_obs(observation([value], code), tmp_path / "large.rnx", wrap_phase=True)


def test_phase_shift_is_applied_in_physical_cycles(tmp_path):
    ds = observation([-100_000_000.125, -100_000_000.25, 100_000_000.25])
    ds.L5A.attrs["scale_factors"] = "I=10"
    path = rp.to_rinex_obs(ds, tmp_path / "scaled.rnx", wrap_phase=True)
    data = rp.load(path, useindicators=True)
    np.testing.assert_array_equal(data.L5A.values[:, 0], [-0.125, -0.25, 200_000_000.25])
    np.testing.assert_array_equal(data.L5Alli.values[:, 0], [1, np.nan, np.nan])
