"""Station coordinates from realistic fixed-width SINEX records."""

import gzip
from datetime import datetime
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.netcdf import write_dataset

_START = """%=SNX 2.02 XYZ 18:213:47871 XYZ 18:199:75600 18:201:43200 C     3 2 S E
+SITE/ID
 ABCD  A 12345M001 P Example site
-SITE/ID
+SOLUTION/EPOCHS
 ABCD  A    2 P 18:199:86382 00:000:00000 18:200:43182
-SOLUTION/EPOCHS
+SOLUTION/ESTIMATE
*INDEX TYPE__ CODE PT SOLN _REF_EPOCH__ UNIT S __ESTIMATED_VALUE____ _STD_DEV___
"""
_XYZ = """   208 STAZ   ABCD  A    2 18:200:43200 m    2  4.11692961949208D+06 2.75498D-03
   209 STAY   ABCD  A    2 18:200:43200 m    2 -3.70195032793889e+05
   210 STAX   ABCD  A    2 18:200:43200 m    2  4.84666483533472e+06 3.11567e-03
   211 XPO    ---- -- ---- 18:200:43200 mas  2  3.20000000000000e+01 1.00000e-04
"""
_RATE = """   212 VELX   ABCD  A    2 18:200:43200 m/y  2 -1.00000000000000e-02 1.00000e-04
   213 VELY   ABCD  A    2 18:200:43200 m/y  2  2.00000000000000e-02 2.00000e-04
   214 VELZ   ABCD  A    2 18:200:43200 m/y  2  3.00000000000000e-02 3.00000e-04
"""
_END = "-SOLUTION/ESTIMATE\n"
_VALUES = np.array([4846664.83533472, -370195.032793889, 4116929.61949208])


def _read(rows=_XYZ):
    return rp.load_sinex(StringIO(_START + rows + _END))


def test_receiver_solution():
    ds = _read()
    assert ds.sizes == {"solution": 1, "ECEF": 3}
    assert ds.agency == "XYZ"
    assert ds.domes.item() == "12345M001"
    assert ds.solution_id.item() == "2"
    assert ds.start.values[0] == np.datetime64("2018-07-18T23:59:42")
    assert ds.time.values[0] == np.datetime64("2018-07-19T12:00")
    assert np.isnat(ds.end.values[0])
    np.testing.assert_array_equal(rp.sinex_position(ds, "abcd"), _VALUES)
    np.testing.assert_array_equal(ds.position_sigma[0], [0.00311567, np.nan, 0.00275498])
    assert np.isnan(ds.velocity).all()
    pos = rp.sinex_position(ds, "abcd", epoch=datetime(2018, 7, 19, 12))
    pos[0] += 1.0
    np.testing.assert_array_equal(ds.position[0], _VALUES)
    with pytest.raises(ValueError, match="incomplete velocity"):
        rp.sinex_position(ds, "ABCD", epoch="2019-01-01")
    with pytest.raises(ValueError, match="invalid SINEX"):
        rp.sinex_position(ds, "ABCD", epoch="NaT")


def test_velocity_linear_in_julian_years():
    ds = _read(_RATE + _XYZ)
    np.testing.assert_array_equal(ds.velocity_sigma[0], [0.0001, 0.0002, 0.0003])
    for years in (-4, 4):
        target = ds.time.values[0] + np.timedelta64(1461 * years // 4, "D")
        predicted = rp.sinex_position(ds, "ABCD", epoch=target)
        np.testing.assert_allclose(
            predicted, _VALUES + years * np.array([-0.01, 0.02, 0.03]), rtol=0, atol=1e-9
        )


def test_multiple_monuments_and_solution_numbers():
    rows = _XYZ + _XYZ.replace(" A ", " B ") + _XYZ.replace("   2 18:", "   1 18:")
    ds = _read(rows)
    with pytest.raises(ValueError, match="found 3"):
        rp.sinex_position(ds, "ABCD")
    with pytest.raises(ValueError, match="found 2"):
        rp.sinex_position(ds, "ABCD", solution_id="2")
    with pytest.raises(ValueError, match="found 0"):
        rp.sinex_position(ds, "WXYZ")
    np.testing.assert_array_equal(
        rp.sinex_position(ds, "ABCD", point="B", solution_id="2"), _VALUES
    )


def test_filter_and_skip_matrices(tmp_path):
    before = _START + _XYZ + _XYZ.replace("ABCD", "WXYZ") + _END
    source = StringIO(before + "+SOLUTION/MATRIX_ESTIMATE L COVA\n")
    ds = rp.load_sinex(source, stations="abcd")
    assert source.readline().startswith("+SOLUTION/MATRIX_ESTIMATE")
    assert ds.station.item() == "ABCD"
    none = rp.load_sinex(StringIO(before), stations=[])
    assert none.position.shape == (0, 3)
    p = tmp_path / "abc.ssc.gz"
    p.write_bytes(gzip.compress(before.encode("ascii")))
    other = rp.load_sinex(p, stations=["wxyZ"])
    assert other.station.item() == "WXYZ"
    assert other.domes.item() == ""
    assert np.isnat(other.start.values[0])
    assert other.attrs["filename"] == p.name
    pytest.importorskip("netCDF4")
    with rp.load(write_dataset(other, tmp_path / "out.nc", group="SINEX")) as roundtrip:
        xr.testing.assert_identical(roundtrip, other)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (_START + _XYZ, "incomplete"),
        (_START.replace("2.02", "1.00") + _END, "2.x"),
        (_START + _XYZ * 2 + _END, "duplicate"),
        (_START + _XYZ.replace("m    2", "km   2") + _END, "unit"),
        (_START + _XYZ.replace("18:200", "18:366") + _END, "time"),
        (_START + _XYZ.replace("18:200", "18:201", 1) + _END, "epoch"),
        (_START + _XYZ.replace("18:200:43200", "00:000:00000") + _END, "epoch"),
    ],
)
def test_invalid_estimates(source, message):
    with pytest.raises(ValueError, match=message):
        rp.load_sinex(StringIO(source))


def test_incomplete_positions_are_never_assumed_zero():
    ds = _read(_XYZ.replace("STAX", "TEST"))
    assert np.isnan(ds.position[0, 0])
    with pytest.raises(ValueError, match="incomplete position"):
        rp.sinex_position(ds, "ABCD")
