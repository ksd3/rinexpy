"""Benchmark ratios require every finite value at its own satellite and time."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from benchmarks.bench_readers import _compare_table


def test_sparse_comparison_accounts_for_all_finite_cells():
    times = pd.date_range("2024-04-30", periods=2, freq="30s")
    grid = xr.Dataset(
        {"L1": (("time", "sv"), [[13.0, 0.0], [np.nan, 11.0]])},
        coords={"time": times, "sv": ["G01", "G02"], "epoch_flag": ("time", [0, 1])},
    )
    table = pd.DataFrame(
        {
            "prn": ["G02", "G01", "G02"],
            "time": times[[1, 0, 0]],
            "L1": [11, 13, 0],
            "epoch_flag": [1, 0, 0],
        }
    )
    assert _compare_table(grid, table) == ""
    with pytest.raises(AssertionError, match="missing"):
        _compare_table(grid, table.iloc[:2])
    with pytest.raises(AssertionError, match="duplicate"):
        _compare_table(grid, pd.concat((table, table)))
    with pytest.raises(AssertionError, match="unknown time"):
        _compare_table(grid, table.assign(prn="G09"))
    with pytest.raises(AssertionError, match="populated"):
        _compare_table(grid, table.drop(columns="L1"))
    with pytest.raises(AssertionError):
        _compare_table(grid, table.assign(L1=[11, 0, 13]))
    with pytest.raises(AssertionError):
        _compare_table(grid, table.assign(epoch_flag=0))
    empty = grid.assign(L2=xr.full_like(grid.L1, np.nan))
    assert "omitted empty" in _compare_table(empty, table)
