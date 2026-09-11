"""Clock product record validation and exact epochs."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import clk
from rinexpy.clk import load_clk


def _product(body: str) -> StringIO:
    header = f"{'3.04                 C                    M':65}RINEX VERSION / TYPE\n"
    header += f"{'The next END OF HEADER terminates the header':65}COMMENT\n"
    header += f"{'   GPS':65}TIME SYSTEM ID\n{'':65}END OF HEADER\n"
    return StringIO(header + body)


def test_nonfinite_and_unrepresentable_records_do_not_replace_valid_bias():
    product = _product("""\
AS G01 2024 03 14 00 00 00.000000 1 1.0d-04
AS G01 2024 03 14 00 00 00.000000 1 nan
AS G01 2024 03 14 00 00 00.000000 1 -Inf
AS G01 2024 03 14 00 00 00.000000 1 1.0E+999
AS G02 2024 03 14 00 00 00.000000 1 inf
AS G02 2024 03 14 00 00 01.00000000x 1 2
AS G02 2500 03 14 00 00 00.000000 1 3
AS G02 1000000000000000 03 14 00 00 00.000000 1 4
AS E03 2024 03 14 00 00 00.000000 1 0
""")
    ds = load_clk(product)
    assert ds.attrs["time_system"] == "GPS"
    np.testing.assert_array_equal(ds.sv, ["E03", "G01"])
    np.testing.assert_array_equal(ds.bias, [[0.0, 1e-4]])


def test_fractional_seconds_are_never_reinterpreted_as_microseconds():
    product = _product("""\
AS G01 2024 03 14 00 00 00.000000001 1 1
AS G01 2024 03 14 00 00 00.0000001 1 2
AS G01 2024 03 14 00 00 00.000001 1 3
""")
    times = np.datetime64("2024-03-14") + np.array([1, 100, 1000], "timedelta64[ns]")
    ds = load_clk(product)
    np.testing.assert_array_equal(ds.time, times)
    exact = load_clk(product, tlim=("2024-03-14T00:00:00.000000001001", times[1]))
    assert exact.bias.item() == 2.0


def _row(name, second, value, *, kind="AS", legacy=False, exponent="E", sigma=None):
    stamp = f"2024 04 09 00 00 {second:02}.000000"
    count = 1 if sigma is None else 2
    data = f"{value:19.12E}"
    if sigma is not None:
        data += f"  {sigma:19.12E}"
    data = data.replace("E", exponent)
    return f"{kind} {name:{4 if legacy else 9}} {stamp} {count:2}   {data:50}\n"


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("exponent", ["E", "D", "d"])
def test_uniform_blocks_across_epoch_and_duplicate_boundaries(monkeypatch, legacy, exponent):
    from functools import partial

    row = partial(_row, legacy=legacy, exponent=exponent)
    first = "WAB2" if legacy else "WAB200CHE"
    last = "BRUX" if legacy else "BRUX00BEL"
    body = "".join(
        [
            row(first, 0, 1e-8, kind="AR", sigma=3e-13),
            row("E02", 0, -2.3e-4, sigma=2e-11),
            row("G01", 0, 1e-4),
            row("G01", 0, -5e-5),
            row("G02", 5, 4e-4),
            row("G01", 5, 2e-4),
            row("E02", 0, 2e-4),
            row(last, 10, -1e-5, kind="CR"),
            row("R01", 10, 7e-4),
        ]
    )
    expected = load_clk(_product(body))
    np.testing.assert_array_equal(expected.sv, ["E02", "G01", "G02", "R01"])
    np.testing.assert_array_equal(
        expected.bias,
        [
            [2e-4, -5e-5, np.nan, np.nan],
            [np.nan, 2e-4, 4e-4, np.nan],
            [np.nan, np.nan, np.nan, 7e-4],
        ],
    )
    for size in [13, len(body) // 3, len(body) // 3 - 1]:
        monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", size)
        xr.testing.assert_identical(load_clk(_product(body)), expected)
        epoch = ("2024-04-09T00:00:05",) * 2
        selected = load_clk(_product(body), use="GE", tlim=epoch)
        np.testing.assert_array_equal(selected.sv, ["G01", "G02"])
        np.testing.assert_array_equal(selected.bias, [[2e-4, 4e-4]])
        assert selected.attrs["stations"] == [last, first]
        empty = load_clk(_product(body), use="I")
        assert empty.bias.shape == (0, 0)
        assert empty.attrs["stations"] == [last, first]


def test_mixed_and_damaged_blocks_keep_the_correct_satellite(monkeypatch):
    first = _row("G02", 0, 1e-4)
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", len(first) - 2)
    body = first
    body += "AS E12 2024 04 09 00 00 05.125000 1 -1.2e-4\n"
    body += _row("G02", 0, np.nan)
    body += _row("G02", 0, np.inf)
    body += _row("G02", 0, 8e-4).replace("2024", "2500")
    body += _row("C09", 5, -3.2e-4, legacy=True)
    body += _row("E12", 10, 1e-5).rstrip()
    ds = load_clk(_product(body))
    np.testing.assert_array_equal(ds.sv, ["C09", "E12", "G02"])
    np.testing.assert_array_equal(
        ds.bias,
        [
            [np.nan, np.nan, 1e-4],
            [-3.2e-4, np.nan, np.nan],
            [np.nan, -1.2e-4, np.nan],
            [np.nan, 1e-5, np.nan],
        ],
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_orphan_sigma_never_supplies_a_clock_correction(legacy):
    entry = _row("G08", 5, 0.0025, legacy=legacy, sigma=1e-11)
    start = 40 if legacy else 45
    damaged = entry[:start] + " " * 19 + entry[start + 19 :]
    ds = load_clk(_product(entry + damaged + damaged.replace("G08", "G09")))
    np.testing.assert_array_equal(ds.sv, ["G08"])
    assert ds.bias.item() == 0.0025
