"""Clock offsets and receiver power interruptions on the observation time axis."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .test_obs2 import _obs2_stream
from .test_obs3 import _obs3_stream


def _clock_stream(version):
    body = ""
    for i, (flag, offset) in enumerate([(0, "0"), (1, ""), (0, "bad"), (0, "-0.000000004")]):
        if version == "2.11":
            line = f" 19  7 19  0  0 {i:2d}.0000000  {flag}  1G01"
            body += line.ljust(68) + f"{offset:>12}\n{i:14.3f}\n"
        else:
            line = f"> 2019 07 19 00 00 {i:02d}.0000000  {flag}  1"
            body += line.ljust(41) + f"{offset:>15}\nG01{i:14.3f}\n"
    return _obs2_stream(body) if version == "2.11" else _obs3_stream(body, version=version)


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_precise_times_include_receiver_metadata(version):
    stream = _clock_stream(version)
    ds = rp.load(stream)
    xr.testing.assert_identical(rp.gettime(stream, precise=True), ds.time)
    np.testing.assert_equal(ds.receiver_clock_offset.values, [0, np.nan, np.nan, -4e-9])
    assert ds.epoch_flag.values.tolist() == [0, 1, 0, 0]
    assert ds.isel(time=slice(3, 0, -1)).receiver_clock_offset[0].item() == -4e-9


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_receiver_metadata_netcdf_roundtrip(version, tmp_path):
    pytest.importorskip("netCDF4")
    ds = rp.load(_clock_stream(version))
    path = tmp_path / "observations.nc"
    ds.to_netcdf(path)
    reopened = xr.load_dataset(path)
    xr.testing.assert_identical(reopened.time, ds.time)
    np.testing.assert_equal(reopened.attrs["time_offset"], ds.receiver_clock_offset.values)
