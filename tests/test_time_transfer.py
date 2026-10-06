"""Reference cancellation and receiver discontinuity handling in real CLK layouts."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp


def _clocks(*rows):
    header = f"{'3.04                 C                    M':65}RINEX VERSION / TYPE\n"
    header += f"{'   GPS':65}TIME SYSTEM ID\n{'':65}END OF HEADER\n"
    body = "".join(
        f"{kind} {site} 2024 04 09 00 00 {stamp:09.6f} 1 {value:.12E}\n"
        for site, stamp, value, kind in rows
    )
    return rp.load_receiver_clocks(StringIO(header + body))


def test_align_exact_ids_ignore_unpaired_and_calibration():
    data = _clocks(
        ("ABCD", 30, 5e-6, "AR"),
        ("ABCD00USA", 0, 7e-5, "AR"),
        ("EFGH", 0, 2e-6, "AR"),
        ("EFGH", 1, 2e-6, "AR"),
        ("ABCD", 0, 4e-6, "AR"),
        ("EFGH", 30, 4e-6, "AR"),
        ("EFGH", 30, 5e-4, "CR"),
    )
    series = rp.receiver_clock_difference(data, "ABCD", "EFGH")
    np.testing.assert_allclose(series, [2e-6, 1e-6])
    assert not series.clock_break.any()
    assert series.attrs["units"] == "s" and series.attrs["time_system"] == "GPS"
    np.testing.assert_allclose(rp.receiver_clock_difference(data, "EFGH", "ABCD"), -series)
    assert rp.receiver_clock_difference(data, "ABCD00USA", "EFGH").size == 1


@pytest.mark.parametrize("kind", ["AR", "DR"])
def test_jump_on_or_between_shared_epochs(kind):
    pairs = [(name, t, val, "AR") for t in range(0, 40, 10) for name, val in [("A", 2), ("B", 1)]]
    clocks = _clocks(*pairs, ("A", 10, 0.25, kind), ("A", 23, 1, "AR"), ("A", 23, -1, kind))
    series = rp.receiver_clock_difference(clocks, "A", "B")
    np.testing.assert_equal(series.values, [1, np.nan, 1, 1])
    np.testing.assert_array_equal(series.clock_break, [False, True, False, True])
    if kind == "AR":
        trimmed = clocks.isel(record=slice(0, len(pairs)))
        assert np.isnan(rp.receiver_clock_difference(trimmed, "A", "B")[1])


def test_unreported_jump_and_no_overlap():
    pairs = [(name, t, val, "AR") for t in range(3) for name, val in [("A", t // 2), ("B", 0)]]
    clocks = _clocks(*pairs, ("C", 3, 9, "AR"))
    series = rp.receiver_clock_difference(clocks, "A", "B", max_step_s=0.5)
    np.testing.assert_array_equal(series.clock_break, [False, False, True])
    np.testing.assert_array_equal(series, [0, 0, 1])
    assert rp.receiver_clock_difference(clocks, "A", "C").size == 0
    for limit in (0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="max_step_s"):
            rp.receiver_clock_difference(clocks, "A", "B", max_step_s=limit)
    with pytest.raises(ValueError, match="distinct"):
        rp.receiver_clock_difference(clocks, "A", "A")
    with pytest.raises(ValueError, match="missing AR"):
        rp.receiver_clock_difference(clocks, "A", "absent")
    with pytest.raises(ValueError, match="records"):
        rp.receiver_clock_difference(xr.Dataset(), "A", "B")
    clocks.bias.attrs["units"] = "ms"
    with pytest.raises(ValueError, match="seconds"):
        rp.receiver_clock_difference(clocks, "A", "B")
