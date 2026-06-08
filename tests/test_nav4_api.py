"""Public navigation entry points on a mixed RINEX 4 file."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture
from .test_nav4_standard import _eph, _file


def test_dispatch_nav4():
    source = _file(_eph("E09", "FNAV", 8), _eph("E09", "INAV", 8), _eph("G01", "LNAV", 8))
    assert rp.rinexheader(source)["version"] == 4.02
    xr.testing.assert_identical(rp.load(source), rp.rinexnav4(source))
    np.testing.assert_array_equal(rp.gettime(source), rp.navtime4(source))
    assert rp.rinexnav(source, use="E", records=True).sv.values.tolist() == ["E09", "E09"]
    assert rp.load(source, message_types="INAV").message_type.item() == "INAV"
    assert rp.load(source, message_types=["INAV", "LNAV"], records=True).sizes["record"] == 2


@pytest.mark.parametrize("source", ["demo_nav3.17n", "demo.10o"])
def test_message_types_only_for_nav4(source):
    with pytest.raises(ValueError, match="RINEX 4 navigation"):
        rp.load(fixture(source), message_types="INAV")


def test_precise_gettime_nav4():
    source = _file(_eph("E09", "FNAV", 8), _eph("E09", "INAV", 8))
    times = rp.gettime(source, precise=True)
    assert times.dims == ("time",)
    assert times.dtype == np.dtype("datetime64[ns]")
    np.testing.assert_array_equal(times.values, rp.gettime(source))
