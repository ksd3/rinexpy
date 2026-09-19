"""C04 files have different ordering and sample times across generations."""

from io import StringIO

import numpy as np
import pytest

import rinexpy as rp

LEGACY = "2017 1 1 57754 0.1 0.2 0.3 0.004 -0.005 0.006 1 2 3 4 5 6\n"
MODERN = "2017 1 1 12 57754.50 0.1 0.2 0.3 -0.005 0.006 0.07 -0.08 0.004 1 2 3 5 6 7 8 4\n"


def test_c04_20_rates_and_offsets():
    modern = rp.load_eop(StringIO("# EOP 20 C04\n# YR MM DD HH MJD\n" + MODERN))
    old = rp.load_eop(StringIO("Date MJD x y UT1-UTC LOD dX dY\n" + LEGACY))
    assert modern.time.values[0] == np.datetime64("2017-01-01T12")
    assert old.time.values[0] == np.datetime64("2017-01-01T00")
    assert len(modern.data_vars) == 16 and len(old.data_vars) == 12
    for field in old.data_vars:
        np.testing.assert_array_equal(modern[field], old[field])
    assert modern.lod.item() == 0.004
    assert modern.lod_err.item() == 4
    assert modern.x_rate.item() == 0.07
    assert modern.y_rate.item() == -0.08
    assert modern.x_rate_err.item() == 7
    assert modern.y_rate_err.item() == 8
    assert modern.x_rate.attrs["units"] == "arcsec/day"
    assert modern.attrs["time_system"] == "UTC"


def test_equinox_offsets_keep_their_own_names():
    data = rp.load_eop(StringIO("# dPsi dEps\n" + MODERN))
    assert "dx" not in data and "dy" not in data
    assert data.dpsi.item() == -0.005
    assert data.deps_err.item() == 6


@pytest.mark.parametrize(
    "case",
    [
        "",
        "# no samples",
        LEGACY + LEGACY,
        LEGACY + MODERN,
        LEGACY.replace("0.2", "nan"),
        MODERN.replace("57754", "57753"),
        MODERN.replace("12 ", "24 "),
        MODERN.replace("2017 1 1", "2017 2 29"),
        MODERN.replace(" 0.07", ""),
    ],
)
def test_malformed_c04(case):
    with pytest.raises(ValueError):
        rp.load_eop(StringIO(case))
