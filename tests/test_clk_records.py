"""Clock product record validation and exact epochs."""

from io import StringIO

import numpy as np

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
