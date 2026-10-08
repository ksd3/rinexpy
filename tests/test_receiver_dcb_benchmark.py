"""Check the signed satellite transfer in the withheld-DCB experiment."""

import numpy as np
import xarray as xr
from benchmarks.check_receiver_dcb import satellite_bias

from rinexpy.dcb import BiasIndex


def test_daily_minus_monthly_for_c1c_ignores_station_and_missing_transfer():
    obs = xr.Dataset(
        {"C1C": (("time", "sv"), np.ones((1, 2))), "C1W": (("time", "sv"), np.ones((1, 2)))},
        coords={"time": [np.datetime64("2018-07-19T04:00:00", "ns")], "sv": ["G01", "G02"]},
    )
    row = {"prn": "G01", "obs1": "C1W", "obs2": "C2W", "value": 2.5, "unit": "m"}
    daily = BiasIndex(
        [row, {**row, "prn": "G02", "value": -3}, {**row, "station": "TEST", "value": 170}]
    )
    monthly = BiasIndex([{**row, "obs2": "C1C", "value": 0.7}])
    np.testing.assert_allclose(satellite_bias(obs, daily, monthly, "C1W"), [[2.5, -3]])
    np.testing.assert_allclose(satellite_bias(obs, daily, monthly, "C1C"), [[1.8, np.nan]])
