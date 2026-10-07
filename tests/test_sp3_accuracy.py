"""SP3 header estimates and per-epoch measurement standard deviations."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy.sp3 import load_sp3, stitch_sp3, write_sp3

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


def _detail(kind, xyzc, coefficients):
    x, y, z, c = xyzc
    text = f"{kind}  {x:4} {y:4} {z:4} {c:7}"
    return text + "".join(f" {coef:8}" for coef in coefficients) + "\n"


@pytest.mark.parametrize("size", [32, 512 * 1024])
def test_detailed_sigmas_and_correlations_follow_the_previous_satellite(monkeypatch, size):
    from rinexpy import sp3

    monkeypatch.setattr(sp3, "_SP3_CHUNK_SIZE", size)
    source = _header(["G01", "E02"], [4, 4]) + _EPOCH
    source += _row("PE02", (1, 1, 1, 1), flags="EP  MP")
    source += _detail("EP", (8, "", 22, 451), [2500000, -123756, 700, -51, 0, -9999999])
    source += _row("VE02", (2, 2, 2, 2))
    source += _detail("EV", (14, 16, 19, 21), [0, "", -100])
    source += _row("PG01", (3, 3, 3, 3))
    source += _EPOCH.replace("  1  1", "  1  2") + _row("PG01", (4, 4, 4, 4))
    ds = load_sp3(StringIO(source), include_accuracy=True, include_flags=True)
    sat = ds.sel(sv="E02").isel(time=0)
    np.testing.assert_allclose(sat.position_sigma, [8e-3, 1.25e-3, 22e-3])
    np.testing.assert_allclose(sat.velocity_sigma, [14e-7, 16e-7, 19e-7])
    assert sat.clock_sigma.item() == pytest.approx(451e-12, abs=1e-25)
    assert sat.dclock_sigma.item() == pytest.approx(21e-16, abs=1e-27)
    assert sat.clock_event.item() and sat.orbit_predicted.item()
    assert sat.position_clock_correlation.units == "1"
    np.testing.assert_array_equal(sat.correlation_pair, ["xy", "xz", "xc", "yz", "yc", "zc"])
    np.testing.assert_allclose(
        sat.position_clock_correlation, [0.25, -0.0123756, 0.00007, -0.0000051, 0, -0.9999999]
    )
    np.testing.assert_allclose(
        sat.velocity_dclock_correlation, [0, np.nan, -1e-5, np.nan, np.nan, np.nan]
    )
    assert ds.sel(sv="G01").position_clock_correlation.isnull().all()
    assert ds.isel(time=1).position_clock_correlation.isnull().all()
    xr.testing.assert_identical(
        load_sp3(StringIO(source), use="E", include_flags=True, include_accuracy=True),
        ds.sel(sv=["E02"]),
    )


def test_detailed_saturation_and_missing_clock_pair_masks():
    source = _header(["G01"], [1]) + _EPOCH
    source += _row("PG01", (0, 0, 0, 0))
    source += _detail("EP", (9999, 7, "", 9999999), [99999999, 0, 17])
    source += _row("VG01", (2, 2, 2, 2))[:46] + " 999999.999999\n"
    source += _detail("EV", (14, 16, 19, 21), [1, 2, 3, 4, 5, 6])
    ds = load_sp3(StringIO(source), include_accuracy=True, mask_missing=True)
    np.testing.assert_allclose(ds.position_sigma[0, 0], [np.nan, 0.007, 0.001])
    assert np.isnan(ds.clock_sigma.item())
    assert np.isnan(ds.dclock_sigma.item())
    np.testing.assert_allclose(
        ds.position_clock_correlation[0, 0], [np.nan, 0, 17e-7, np.nan, np.nan, np.nan]
    )
    np.testing.assert_allclose(
        ds.velocity_dclock_correlation[0, 0], [1e-7, 2e-7, np.nan, 4e-7, np.nan, np.nan]
    )


@pytest.mark.parametrize("tail", ["EV\n", "EP\nEP\n", _EPOCH + "EP\n"])
def test_orphan_detailed_record_cannot_be_attached_to_another_epoch_or_type(tail):
    source = _header(["R02"], [4]) + _EPOCH + _row("PR02", (2, 3, 4, 5)) + tail
    assert "position_clock_correlation" not in load_sp3(StringIO(source))
    with pytest.raises(ValueError, match="orphan SP3"):
        load_sp3(StringIO(source), include_accuracy=True)


def test_write_preserves_igs_sigmas_and_flags(tmp_path):
    kwargs = {"include_accuracy": True, "include_flags": True, "mask_missing": True}
    ds = load_sp3(fixture("igs19362.sp3c"), **kwargs)
    path = write_sp3(ds, tmp_path / "igs.sp3")
    assert "\nEP" not in path.read_text()
    actual = load_sp3(path, **kwargs)
    for key in ds.data_vars:
        xr.testing.assert_identical(ds[key], actual[key])


def test_write_nonstandard_bases_and_extreme_exponents(tmp_path):
    text = _header(["E01"], [4], bases=(1.1, 1.006)) + _EPOCH
    text += _row("PE01", (-9, 98, 0, 998), flags="EP  MP")
    text += _row("VE01", (2, "", 3, -99))
    opts = {"include_accuracy": True, "include_flags": True}
    source = load_sp3(StringIO(text), **opts)
    assert source.velocity_sigma.sp3_exponent_base == 1.1
    assert source.clock_sigma.sp3_exponent_base == 1.006
    path = write_sp3(source, tmp_path / "other.sp3")
    rows = path.read_text().splitlines()
    assert rows[14][:26] == "%f  1.1000000  1.006000000"
    assert rows[23][60:] == " -9 98  0 998 EP  MP"
    assert rows[24][60:] == "  2     3 -99"
    actual = load_sp3(path, **opts)
    for key in source.data_vars:
        xr.testing.assert_identical(source[key], actual[key])


def test_write_detailed_records_in_satellite_order_and_keep_flags(tmp_path):
    source = _header(["G01", "C01"], [3, 4]) + _EPOCH
    source += _row("PC01", (4, 5, 6, 7), flags="EP  MP")
    source += _detail("EP", (55, 55, 55, 222), [1234567, -1234567, 5999999, -30, 21, -1230000])
    source += _row("VC01", (14, 14, 14, 191))
    source += _detail("EV", (22, 22, 22, 111), [0, -9999999, 9999999, 2, -5, ""])
    source += _row("PG01", ("", 1, 2, 3))
    source += _detail("EP", ("", "", 9998, 9999998), [])
    source += _row("VG01", (1, 2, 3, 4))
    kwargs = {"include_accuracy": True, "include_flags": True}
    ds = load_sp3(StringIO(source), **kwargs)
    original = ds.copy(deep=True)
    changed = ds.sel(ECEF=["z", "x", "y"]).isel(correlation_pair=[5, 0, 1, 2, 3, 4]).transpose()
    path = write_sp3(changed, tmp_path / "detail.sp3", version="d")
    lines = path.read_text().splitlines()
    assert [s[:2] for s in lines[23:-1]] == ["PG", "EP", "VG", "PC", "EP", "VC", "EV"]
    assert lines[26][60:] == " 18 18 18 219 EP  MP"
    assert (
        lines[27]
        == "EP    55   55   55     222  1234567 -1234567  5999999      -30       21 -1230000"
    )
    assert lines[28][60:] == " 14 14 14 191"
    assert lines[29][4:26] == "  22   22   22     111"
    actual = load_sp3(path, **kwargs)
    for key in ds.data_vars:
        xr.testing.assert_identical(actual[key], original[key])
    xr.testing.assert_identical(ds, original)


def test_write_correlation_subset_without_per_axis_sigmas(tmp_path):
    ds = load_sp3(fixture("minimal.sp3c")).isel(sv=[0])
    ds.coords["correlation_pair"] = ["zc", "xy"]
    ds["position_clock_correlation"] = (("time", "sv", "correlation_pair"), [[[-0.75, 0.0]]])
    path = write_sp3(ds, tmp_path / "correlation.sp3")
    actual = load_sp3(path, include_accuracy=True)
    np.testing.assert_array_equal(
        actual.position_clock_correlation[0, 0], [0.0, np.nan, np.nan, np.nan, np.nan, -0.75]
    )
    assert actual.position_sigma.isnull().all()
    assert actual.clock_sigma.isnull().all()
    with pytest.raises(ValueError, match="correlation_pair"):
        write_sp3(ds.assign_coords(correlation_pair=["xy", "xy"]), path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("position_sigma", -0.004),
        ("position_sigma", np.inf),
        ("position_sigma", 0.0034567),
        ("position_sigma", 9.999),
        ("clock_sigma", 9_999_999e-12),
        ("position_clock_correlation", 1.0),
        ("position_clock_correlation", -0.12345678),
        ("dclock_sigma", 1e-16),
        ("velocity_dclock_correlation", 0.1),
    ],
)
def test_write_rejects_invalid_uncertainties_before_replacing_file(tmp_path, field, value):
    ds = load_sp3(fixture("minimal.sp3c"), include_accuracy=True)
    ds[field].values.flat[0] = value
    path = tmp_path / "old.sp3"
    path.write_text("keep me")
    with pytest.raises(ValueError, match=field):
        write_sp3(ds, path)
    assert path.read_text() == "keep me"


@pytest.mark.parametrize("base", [0, np.inf, 100, 1.23456789])
def test_invalid_header_bases_and_units(tmp_path, base):
    ds = load_sp3(fixture("minimal.sp3c"), include_accuracy=True)
    path = tmp_path / "bad.sp3"
    ds.position_sigma.attrs["sp3_exponent_base"] = base
    with pytest.raises(ValueError, match="exponent base"):
        write_sp3(ds, path)
    ds.position_sigma.attrs = {"units": "km"}
    with pytest.raises(ValueError, match="position_sigma"):
        write_sp3(ds, path)
    assert not path.exists()
