"""SP3 header estimates and per-epoch measurement standard deviations."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy.sp3 import load_sp3, stitch_sp3

from .conftest import fixture


def _header(ids, exponents, *, mode="V", bases=(1.25, 1.025)):
    text = (
        f"#d{mode}2024  1  1  0  0  0.00000000       1 ORBIT IGS20 FIT TEST\n"
        "## 2295  86400.00000000   900.00000000 60310 0.0000000000000\n"
        f"+  {len(ids):3d}   " + "".join(ids) + "\n"
        "++       " + "".join(f"{e:3}" for e in exponents) + "\n"
        "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
    )
    if bases is not None:
        text += f"%f {bases[0]:10.7f} {bases[1]:12.9f}\n"
    return text


def _row(tag, exponents, *, value=2.5, flags=""):
    a, b, c, d = exponents
    return tag + f"{value:14.6f}" * 4 + f" {a:2} {b:2} {c:2} {d:3} {flags}\n"


_EPOCH = "*  2024  1  1  0  0  0.00000000\n"


def test_igs_reported_accuracy_is_scaled_from_the_file_bases():
    path = fixture("igs19362.sp3c")
    raw = load_sp3(path)
    assert "orbit_accuracy" not in raw
    ds = load_sp3(path, include_accuracy=True)
    xr.testing.assert_identical(ds[list(raw.data_vars)], raw)
    assert ds.orbit_accuracy.dims == ("sv",)
    assert ds.orbit_accuracy.units == "m"
    assert ds.orbit_accuracy.sel(sv="G01").item() == 0.004
    g01 = ds.sel(sv="G01").isel(time=0)
    np.testing.assert_allclose(g01.position_sigma, 1.25 ** np.array([7, 6, 8]) * 1e-3)
    assert g01.clock_sigma.item() == pytest.approx(1.025**122 * 1e-12, abs=1e-25)
    assert ds.clock_sigma.sel(sv="G04").isnull().all()
    assert ds.velocity_sigma.isnull().all()
    assert ds.dclock_sigma.isnull().all()
    assert ds.position_sigma.units == "m"
    assert ds.clock_sigma.units == "s"


def test_empty_saturated_and_bad_exponents_do_not_replace_zero():
    source = _header(["G03", "E04", "C05"], [0, 13, 7], bases=(1.5, 1.1)) + _EPOCH
    source += _row("PE04", (0, "  ", 99, 999), flags="EP  MP")
    source += _row("VE04", (4, "xx", 0, 2))
    source += _row("PG03", ("", 2, 1, 0))
    ds = load_sp3(StringIO(source), include_flags=True, include_accuracy=True)
    np.testing.assert_array_equal(ds.orbit_accuracy, [np.nan, 8.192, 0.128])
    np.testing.assert_array_equal(ds.position_sigma[0, 1], [0.001, np.nan, np.nan])
    np.testing.assert_allclose(ds.velocity_sigma[0, 1], [1.5**4 * 1e-7, np.nan, 1e-7])
    assert ds.velocity_sigma.units == "m/s"
    assert ds.dclock_sigma.units == "s/s"
    assert ds.dclock_sigma[0, 1].item() == pytest.approx(1.1**2 * 1e-16, abs=1e-28)
    assert ds.clock_sigma[0, 0].item() == 1e-12
    assert ds.clock_sigma[0, 1].isnull()
    assert ds.position_sigma[0, 2].isnull().all()
    assert ds.clock_event[0, 1] and ds.orbit_maneuver[0, 1]
    restricted = load_sp3(StringIO(source), include_accuracy=True, use="EC", include_flags=True)
    xr.testing.assert_identical(restricted, ds.isel(sv=[1, 2]))


@pytest.mark.parametrize("base", [None, (0, -3), (np.nan, np.nan)])
def test_header_accuracy_cannot_replace_unavailable_components(base):
    text = _header(["G02"], [5], bases=base) + _EPOCH + _row("PG02", (1, 2, 3, 4))
    ds = load_sp3(StringIO(text), include_accuracy=True)
    assert ds.orbit_accuracy.item() == 0.032
    assert ds.position_sigma.isnull().all()
    assert ds.clock_sigma.isnull().all()


def test_mask_missing_and_netcdf_keep_sigmas_with_valid_measurements(tmp_path):
    pytest.importorskip("netCDF4")
    source = _header(["R01"], [3]) + _EPOCH
    source += _row("PR01", (0, 0, 0, 0), value=0)
    source += _row("VR01", (1, 1, 1, 1))
    path = tmp_path / "accuracy.nc"
    ds = load_sp3(StringIO(source), path, include_accuracy=True, mask_missing=True)
    assert ds.position_sigma.isnull().all()
    assert ds.clock_sigma.item() == 1e-12
    assert ds.velocity_sigma.notnull().all()
    with xr.open_dataset(path) as stored:
        xr.testing.assert_identical(ds, stored)


def test_joined_header_accuracy_tracks_each_record_source():
    day1 = _header(["G01"], [4], mode="P") + _EPOCH
    day1 += _row("PG01", (1, 2, 3, 4))
    day2 = _header(["G01", "G02"], [6, 8], mode="P")
    block = _row("PG01", (2, 3, 4, 5)) + _row("PG02", (6, 7, 8, 9))
    day2 += _EPOCH + block + _EPOCH.replace("  1  1", "  1  2") + block
    both = stitch_sp3(StringIO(day1), StringIO(day2), include_accuracy=True)
    assert both.orbit_accuracy.dims == ("time", "sv")
    np.testing.assert_array_equal(both.orbit_accuracy, [[0.016, 0.256], [0.064, 0.256]])
    np.testing.assert_allclose(both.position_sigma[:, 0, 0], [1.25e-3, 1.25**2 * 1e-3])
    assert both.orbit_accuracy.units == "m"
