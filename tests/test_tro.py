"""Column order, independently scaled uncertainties and sparse SINEX_TRO products."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import load, load_tro
from rinexpy.netcdf import write_dataset

_OLD = """%=TRO 0.01 TST 18:205:08298 IGS 18:200:00000 18:201:00000 P MIX
+TROP/DESCRIPTION
 SOLUTION_FIELDS_1             TROTOT STDDEV TGNTOT STDDEV TGETOT STDDEV
-TROP/DESCRIPTION
+TROP/SOLUTION
*SITE ____EPOCH___ TROTOT STDDEV  TGNTOT STDDEV  TGETOT STDDEV
 YELL 18:200:10800 2218.3    0.4  -0.533  0.044  -0.455  0.050
 ABCD 18:200:03600 2610.4    0.5  -0.588  0.049  -0.440  0.055
-TROP/SOLUTION
%=ENDTRO
"""

_NEW = """%=TRO 2.00 XYZ 2024:065:12345 XYZ 2024:064:00000 2024:065:00000 P MIX
+TROP/DESCRIPTION
 TIME SYSTEM                    G
 TROPO PARAMETER NAMES          TROWET STDDEV TROTOT STDDEV NSAT TRODRY IWV STDDEV
 TROPO PARAMETER UNITS          1e3 1e4 1D+03 1e+03 1 1 1 10
 TROPO PARAMETER WIDTH          6 7 8 8 3 6 6 4
-TROP/DESCRIPTION
+TROP/SOLUTION
*STATION__ ____EPOCH_____ TROWET STDDEV TROTOT STDDEV NSAT TRODRY IWV STDDEV
 ABCD01USA 2024:060:07200 108.3 12 2398.3 1.8 22 2.290 16.4 0.9
 ABCD00USA 2024:060:07200 -999.000 -999 2399.3 0.8 24 2.290 16.2 0.8
 TEST00USA 2024:060:00000 230 27 2490 3 12 2.260 30.1 1.1
-TROP/SOLUTION
+SLANT/SOLUTION
"""


def test_legacy_millimetres_and_sparse_coordinates(tmp_path):
    ds = load_tro(StringIO(_OLD))
    assert ds.sizes == {"time": 2, "station": 2}
    assert ds.station.values.tolist() == ["ABCD", "YELL"]
    assert ds.time.values[0] == np.datetime64("2018-07-19T01")
    assert ds.ztd.units == "m"
    np.testing.assert_allclose(ds.ztd.values, [[2.6104, np.nan], [np.nan, 2.2183]])
    assert ds.ztd_sigma[0, 0] == pytest.approx(0.0005)
    assert ds.gradient_north[0, 0] == pytest.approx(-0.000588)
    assert ds.gradient_east_sigma[0, 0] == pytest.approx(0.000055)
    pytest.importorskip("netCDF4")
    with load(write_dataset(ds, tmp_path / "trop.nc", group="TRO")) as roundtrip:
        xr.testing.assert_identical(roundtrip, ds)


def test_legacy_column_comment_fallback():
    source = "\n".join(line for line in _OLD.splitlines() if "SOLUTION_FIELDS_1" not in line)
    xr.testing.assert_identical(load_tro(StringIO(source)), load_tro(StringIO(_OLD)))


def test_modern_units_station_filter_and_missing_values():
    stream = StringIO(_NEW)
    ds = load_tro(stream, stations="abcd")
    assert stream.readline().strip() == "+SLANT/SOLUTION"
    assert ds.station.values.tolist() == ["ABCD00USA", "ABCD01USA"]
    assert ds.attrs["agency"] == "XYZ"
    assert ds.time_system == "G"
    assert ds.time.values[0] == np.datetime64("2024-02-29T02")
    assert ds.iwv.units == "kg m-2"
    assert ds.iwv_sigma.units == "kg m-2"
    np.testing.assert_allclose(ds.zwd, [[np.nan, 0.1083]])
    np.testing.assert_allclose(ds.zwd_sigma, [[np.nan, 0.0012]])
    np.testing.assert_allclose(ds.zhd, [[2.29, 2.29]])
    np.testing.assert_allclose(ds.iwv_sigma, [[0.08, 0.09]])
    np.testing.assert_allclose(ds.ztd_sigma, [[0.0008, 0.0018]])
    assert "NSAT" not in ds
    assert load_tro(StringIO(_NEW), stations=[]).ztd.shape == (0, 0)
    selected = load_tro(StringIO(_NEW), stations=["ABCD01USA"])
    assert selected.station.values.tolist() == ["ABCD01USA"]


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (_NEW.replace("1e4", "0"), "scale"),
        (_NEW.replace("1e4", ""), "UNITS"),
        (_NEW.replace("ABCD01USA", "ABCD00USA"), "duplicate"),
        (_NEW.replace("2024:060", "2024:367"), "time"),
        (_NEW.replace("2398.3", ""), "inconsistent"),
        (_NEW.replace("TROTOT", "TROWET"), "duplicate"),
        (_OLD.replace("-TROP/SOLUTION", ""), "incomplete"),
        (_OLD.replace("%=TRO", "%=SNX"), "expected"),
    ],
)
def test_invalid_tro(source, error):
    with pytest.raises(ValueError, match=error):
        load_tro(StringIO(source))
