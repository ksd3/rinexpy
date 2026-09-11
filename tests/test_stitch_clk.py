"""Clock products from two days can share one valid record per satellite."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import load_clk, stitch_clk


def _file(records, system="GPS", center="COD"):
    text = f"{system:<60}TIME SYSTEM ID\n{center:<60}ANALYSIS CENTER\n{'':60}END OF HEADER\n"
    for sv, minute, value in records:
        kind = "AS" if len(sv) == 3 else "AR"
        text += f"{kind} {sv} 2020 02 03 00 {minute:02} 00.0000 1 {value:e}\n"
    return StringIO(text)


_LATE = [("G02", 5, 0.0), ("G02", 10, -1e-6), ("G01", 10, 2e-7), ("ABCD", 10, 0)]
_EARLY = [("G02", 5, 6e-7), ("G01", 5, 1e-6), ("E03", 0, 4e-6), ("WKLY", 0, 0)]


def test_sort_times_and_coalesce_overlaps_without_dropping_missing_satellites():
    ds = stitch_clk(_file(_LATE), _file(_EARLY))
    assert ds.bias.units == "s"
    assert ds.time_system == "GPS"
    assert ds.attrs["stations"] == ["ABCD", "WKLY"]
    assert ds.sv.values.tolist() == ["E03", "G01", "G02"]
    assert np.all(np.diff(ds.time.values) == np.timedelta64(5, "m"))
    np.testing.assert_array_equal(
        ds.bias.values,
        [[4e-6, np.nan, np.nan], [np.nan, 1e-6, 0], [np.nan, 2e-7, -1e-6]],
    )
    reverse = stitch_clk(_file(_EARLY), _file(_LATE))
    assert reverse.bias.values[1, 2] == 6e-7


def test_filter_one_or_both_files():
    xr.testing.assert_identical(stitch_clk(_file(_EARLY)), load_clk(_file(_EARLY)))
    only_e = stitch_clk(_file(_LATE), _file(_EARLY), use="E")
    assert only_e.bias.item() == 4e-6
    empty = stitch_clk(_file(_LATE), _file(_EARLY), use="J")
    assert empty.bias.size == 0
    with pytest.raises(ValueError, match="one path"):
        stitch_clk()


@pytest.mark.parametrize("setting", [{"system": "GLO"}, {"center": "IGS"}])
def test_incompatible_headers(setting):
    with pytest.raises(ValueError, match="incompatible"):
        stitch_clk(_file(_LATE), _file(_EARLY, **setting))


def test_overlapping_fields_remain_attached_to_their_own_bias():
    header = f"{'GPS':60}TIME SYSTEM ID\n{'':60}END OF HEADER\n"
    early = StringIO(
        header
        + "AS G01 2020 02 03 00 00 0.000000 1 1.0e-6\n"
        + "AS G02 2020 02 03 00 05 0.000000 3 2.0e-6 0\n   3.0e-12\n"
    )
    late = StringIO(
        header
        + "AS G01 2020 02 03 00 00 0.000000 3 4.0e-6 5.0e-12\n   6.0e-12\n"
        + "AS G02 2020 02 03 00 00 0.000000 2 5.0e-6 7.0e-12\n"
        + "AS G02 2020 02 03 00 05 0.000000 1 8.0e-6\n"
    )
    first = stitch_clk(early, late, include_auxiliary=True)
    xr.testing.assert_identical(first[["bias"]], stitch_clk(early, late))
    np.testing.assert_array_equal(first.bias, [[1e-6, 5e-6], [np.nan, 2e-6]])
    np.testing.assert_array_equal(first.bias_sigma, [[np.nan, 7e-12], [np.nan, 0]])
    np.testing.assert_array_equal(first.rate, [[np.nan, np.nan], [np.nan, 3e-12]])

    reverse = stitch_clk(late, early, include_auxiliary=True)
    np.testing.assert_array_equal(reverse.bias_sigma, [[5e-12, 7e-12], [np.nan, np.nan]])
    np.testing.assert_array_equal(reverse.rate, [[6e-12, np.nan], [np.nan, np.nan]])
    assert reverse.rate.units == "s/s"
