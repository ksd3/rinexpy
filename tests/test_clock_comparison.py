"""Ensure reader benchmarks time equivalent clock products only."""

from io import StringIO

import numpy as np
import pandas as pd
import pytest
from benchmarks.compare_clk_gnssanalysis import check_clocks

from rinexpy.clk import load_clk, load_receiver_clocks


@pytest.fixture
def clock_pair():
    source = """\
                                                            END OF HEADER
AR SITE 2000 01 01 12 00 00.000000 2 1e-9 3e-13
AS G01  2000 01 01 12 00 00.000000 2 1e-4 3e-11
AR SITE 2000 01 01 12 00 00.000000 1 -3e-9
AS E11  2000 01 01 12 00 30.000000 1 -5e-4
DR MARK 2000 01 01 12 00 30.000000 1 0.0
"""
    index = pd.MultiIndex.from_tuples(
        [
            ("AR", 0, "SITE"),
            ("AS", 0, "G01"),
            ("AR", 0, "SITE"),
            ("AS", 30, "E11"),
            ("DR", 30, "MARK"),
        ],
        names=["A", "J2000", "CODE"],
    )
    frame = pd.DataFrame(
        {
            "EST": [1e-9, 1e-4, -3e-9, -5e-4, 0.0],
            "STD": [3e-13, 3e-11, np.nan, np.nan, np.nan],
        },
        index=index,
    )
    sat = load_clk(StringIO(source), include_auxiliary=True)
    sites = load_receiver_clocks(StringIO(source))
    return frame, sat, sites


def test_match_satellites_by_label_but_preserve_station_order(clock_pair):
    frame, sat, sites = clock_pair
    assert check_clocks(frame, sat, sites) == 0
    switched = frame.iloc[[0, 3, 2, 1, 4]]
    assert check_clocks(switched, sat, sites) == 0
    with pytest.raises(AssertionError):
        check_clocks(frame.iloc[[2, 1, 0, 3, 4]], sat, sites)


@pytest.mark.parametrize("field", ["EST", "STD"])
@pytest.mark.parametrize("row", [0, 1])
def test_reject_changed_bias_or_uncertainty(clock_pair, row, field):
    frame, sat, sites = clock_pair
    frame.iloc[row, frame.columns.get_loc(field)] *= -1
    with pytest.raises(AssertionError):
        check_clocks(frame, sat, sites)


def test_reject_extra_or_unrepresented_records(clock_pair):
    frame, sat, sites = clock_pair
    with pytest.raises(ValueError, match="duplicate AS"):
        check_clocks(pd.concat([frame, frame.iloc[[1]]]), sat, sites)
    with pytest.raises(AssertionError):
        check_clocks(frame.drop(columns="STD"), sat, sites)
    changed = frame.rename(index={"G01": "G02"}, level="CODE")
    with pytest.raises(ValueError, match="absent"):
        check_clocks(changed, sat, sites)
    shifted = frame.rename(index={30: 30.5}, level="J2000")
    with pytest.raises(ValueError, match="whole-second"):
        check_clocks(shifted, sat, sites)
    sat.rate.values[0, 0] = 1e-12
    with pytest.raises(ValueError, match="derivative"):
        check_clocks(frame, sat, sites)
