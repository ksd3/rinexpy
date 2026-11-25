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


def _two_days(noon=False):
    time = "12 57753.50" if noon else "0 57753.00"
    data = MODERN.replace("12 57754.50", time).replace("2017 1 1", "2016 12 31")
    other = MODERN if noon else MODERN.replace("12 57754.50", "0 57754.00")
    return rp.load_eop(
        StringIO(data.replace(" 0.3 ", " -0.4 ") + other.replace(" 0.3 ", " 0.598 "))
    )


@pytest.mark.parametrize("unit", ["D", "s", "ms", "us", "ns"])
def test_interpolation_respects_datetime_unit_and_utc_step(unit):
    ds = _two_days()
    ts = np.datetime64("2017-01-01", unit)
    assert rp.interp_eop(ds, ts)["ut1_utc"] == 0.598
    midpoint = ts - np.timedelta64(12, "h")
    expected = -0.4 - 0.002 * 43200 / 86401
    assert rp.interp_eop(ds, midpoint)["ut1_utc"] == pytest.approx(expected, abs=1e-15)
    just_before = ts - np.timedelta64(1, "ns")
    assert rp.interp_eop(ds, just_before)["ut1_utc"] < -0.40199


def test_noon_utc_step_with_shuffled_and_repeated_dates():
    data = _two_days(noon=True)
    utc = np.datetime64("2017-01-01") + np.array([[0, 12], [-12, 0]], "timedelta64[h]")
    result = rp.interp_eop(data, utc)
    mid = 0.6 - 0.002 * 43201 / 86401
    np.testing.assert_allclose(result["ut1_utc"], [[mid, 0.598], [-0.4, mid]], atol=1e-14, rtol=0)
    assert result["x"].shape == utc.shape


def test_exact_knot_beside_missing_value_and_gap():
    data = _two_days()
    data["x"].values[0] = np.nan
    assert rp.interp_eop(data, np.datetime64("2017-01-01"), max_gap=1)["x"] == 0.1
    utc = np.datetime64("2016-12-31T12")
    assert np.isnan(rp.interp_eop(data, utc)["x"])
    with pytest.raises(ValueError, match="max_gap"):
        rp.interp_eop(data, utc, max_gap=3600)
    with pytest.raises(ValueError, match="max_gap"):
        rp.interp_eop(data, utc, max_gap=np.nan)


def test_single_and_empty_eop_queries():
    data = rp.load_eop(StringIO(LEGACY))
    assert rp.interp_eop(data, np.datetime64("2017-01-01"))["ut1_utc"] == 0.3
    assert rp.interp_eop(data, np.array([], "datetime64[ns]"))["x"].shape == (0,)
    with pytest.raises(ValueError, match="outside"):
        rp.interp_eop(data, np.datetime64("NaT", "ns"))
    with pytest.raises(ValueError, match="increasing"):
        rp.interp_eop(_two_days().isel(time=[1, 0]), np.datetime64("2017-01-01"))
