"""Validate parity and exclusion checks for the optional SP3 comparison."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from benchmarks.compare_sp3_gnssanalysis import check_sp3


def _pair():
    index = pd.MultiIndex.from_product(([0, 300], ["G01", "E02"]), names=["J2000", "PRN"])
    fields = ["X", "Y", "Z", "CLK"]
    estimated = pd.DataFrame(
        [[1, 2, 3, -1.5], [4, 5, 6, 0], [7, 8, 9, np.nan], [np.nan] * 4],
        columns=fields,
        index=index,
    )
    uncertainty = pd.DataFrame(
        [[1, 2, 3, 4], [0, 0, 0, 0], [4, 5, 6, 999], [99, np.nan, 99, np.nan]],
        columns=fields,
        index=index,
    )
    flags = pd.DataFrame(
        [list("E   "), list(" PM "), list("   P"), list("    ")],
        columns=["Clock_Event", "Clock_Pred", "Maneuver", "Orbit_Pred"],
        index=index,
    )
    frame = pd.concat({"EST": estimated, "STD": uncertainty, "FLAGS": flags}, axis=1)
    times = np.datetime64("2000-01-01T12:00:00", "ns") + np.array([0, 300], "timedelta64[s]")
    dims = ("time", "sv", "ECEF")
    ds = xr.Dataset(
        {
            "position": (dims, estimated.values[:, :3].reshape(2, 2, 3)),
            "velocity": (dims, np.full((2, 2, 3), np.nan)),
            "clock": (dims[:2], estimated.CLK.values.reshape(2, 2)),
            "position_sigma": (
                dims,
                1.25 ** np.array([[[1, 2, 3], [0, 0, 0]], [[4, 5, 6], [np.nan] * 3]]) * 1e-3,
                {"sp3_exponent_base": 1.25},
            ),
            "clock_sigma": (
                dims[:2],
                1.025 ** np.array([[4, 0], [np.nan, np.nan]]) * 1e-12,
                {"sp3_exponent_base": 1.025},
            ),
            "clock_event": (dims[:2], [[True, False], [False, False]]),
            "clock_predicted": (dims[:2], [[False, True], [False, False]]),
            "orbit_maneuver": (dims[:2], [[False, True], [False, False]]),
            "orbit_predicted": (dims[:2], [[False, False], [True, False]]),
        },
        coords={"time": times, "sv": ["G01", "E02"], "ECEF": ["x", "y", "z"]},
        attrs={"position_velocity_flag": "P"},
    )
    return frame, ds


def test_sp3_comparison_matches_labels_after_reordering_and_handles_missing_values():
    frame, product = _pair()
    assert check_sp3(frame.iloc[[2, 1, 3, 0]], product) == (0, 0)


@pytest.mark.parametrize(
    "key",
    ["position", "clock", "position_sigma", "clock_sigma", "clock_event", "orbit_predicted"],
)
def test_sp3_comparison_rejects_inconsistent_values(key):
    frame, product = _pair()
    product[key] = product[key].copy(deep=True)
    values = product[key].values
    values.flat[0] = not values.flat[0] if values.dtype.kind == "b" else np.nan
    with pytest.raises(AssertionError):
        check_sp3(frame, product)


def test_sp3_comparison_rejects_duplicate_and_unmatched_data():
    frame, product = _pair()
    with pytest.raises(ValueError, match="unique"):
        check_sp3(pd.concat([frame, frame.iloc[[0]]]), product)
    with pytest.raises(ValueError, match="unmatched"):
        check_sp3(frame.iloc[:-1], product)
    with pytest.raises(ValueError, match="whole-second"):
        check_sp3(frame, product.assign_coords(time=product.time + np.timedelta64(1, "ns")))
    product.velocity.values[0, 0, 1] = 1
    with pytest.raises(ValueError, match="position-only"):
        check_sp3(frame, product)
