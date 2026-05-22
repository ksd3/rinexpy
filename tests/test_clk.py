"""Tests for the RINEX clock (.clk) reader."""

from __future__ import annotations

import pytest
from pytest import approx

from rinexpy.clk import load_clk

# Minimal valid .clk file: header + one AR + two AS records for two SVs.
_SAMPLE = """\
     3.00           CLOCK              GPS                 RINEX VERSION / TYPE
COD                                                         ANALYSIS CENTER
                                                            END OF HEADER
AR ALGO        2024 03 14 00 00  0.000000  2    1.234D-09  3.0D-12
AS G01         2024 03 14 00 00  0.000000  2   -1.000D-04  1.0D-12
AS G02         2024 03 14 00 00  0.000000  2   -2.500D-04  2.0D-12
AS G01         2024 03 14 00 05  0.000000  2   -1.001D-04  1.0D-12
AS G02         2024 03 14 00 05  0.000000  2   -2.501D-04  2.0D-12
"""


@pytest.fixture
def sample_clk(tmp_path):
    p = tmp_path / "sample.clk"
    p.write_text(_SAMPLE)
    return p


def test_clk_basic(sample_clk):
    ds = load_clk(sample_clk)
    assert sorted(ds.sv.values) == ["G01", "G02"]
    assert ds.time.size == 2


def test_clk_values(sample_clk):
    ds = load_clk(sample_clk)
    assert ds.bias.sel(sv="G01").values == approx([-1e-4, -1.001e-4])
    assert ds.bias.sel(sv="G02").values == approx([-2.5e-4, -2.501e-4])


def test_clk_times(sample_clk):
    import numpy as np

    ds = load_clk(sample_clk)
    assert ds.time.values[0] == np.datetime64("2024-03-14T00:00:00")
    assert ds.time.values[1] == np.datetime64("2024-03-14T00:05:00")


def test_clk_stations_attr(sample_clk):
    ds = load_clk(sample_clk)
    assert ds.attrs["stations"] == ["ALGO"]


def test_clk_fractional_reordered_and_filtered():
    import io

    import numpy as np

    text = f"{'3.04                 C                    M':65}RINEX VERSION / TYPE\n"
    text += f"{'GPS':65}TIME SYSTEM ID\n{'':65}END OF HEADER\n"
    text += """AR SITE00USA 2024 03 14 00 00 00.000000 1 0.1
AS G01 2024 03 14 00 00 00.500000 1 1.0D-04
AS R02 2024 03 14 00 00 00.500000 1 2.0D-04
AS G01 2024 03 14 00 00 00.000000 1 3.0D-04
AS G01 2024 03 14 00 00 00.500000 1 4.0D-04
AS G01 2024 03 14 00 00 00.500001 1 5.0D-04
"""
    stream = io.StringIO(text)
    ds = load_clk(stream)
    np.testing.assert_array_equal(
        ds.time.values,
        np.datetime64("2024-03-14") + np.array([0, 500000, 500001], dtype="timedelta64[us]"),
    )
    np.testing.assert_allclose(ds.bias.values, [[3e-4, np.nan], [4e-4, 2e-4], [5e-4, np.nan]])
    assert ds.attrs["stations"] == ["SITE00USA"]
    assert ds.attrs["TIME SYSTEM ID"].strip() == "GPS"
    assert ds.bias.attrs["units"] == "s"
    window = load_clk(stream, use="G", tlim=("2024-03-14T00:00:00.5",) * 2)
    assert window.sizes == {"time": 1, "sv": 1}
    assert window.bias.item() == 4e-4


def test_clk_empty_selection_and_reversed_bounds(sample_clk):
    import numpy as np

    empty = load_clk(sample_clk, use={"E"})
    assert empty.bias.shape == (0, 0)
    assert empty.time.dtype == np.dtype("datetime64[ns]")
    with pytest.raises(ValueError):
        load_clk(sample_clk, tlim=("2024-04-01", "2024-03-01"))
