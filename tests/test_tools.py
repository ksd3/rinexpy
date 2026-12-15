"""Tests for validate_file, concat_files, diff_datasets."""

from __future__ import annotations

import pytest

import rinexpy as rp
from rinexpy.tools import concat_files, diff_datasets, validate_file

from .conftest import fixture


def test_validate_obs():
    rep = validate_file(fixture("demo.10o"))
    assert rep["ok"] is True
    assert rep["n_epochs"] == 2
    assert rep["info"]["rinextype"] == "obs"


def test_validate_missing_file():
    rep = validate_file("/no/such/file.10o")
    assert rep["ok"] is False
    assert any("failed" in w for w in rep["warnings"])


def test_validate_reports_interval():
    rep = validate_file(fixture("demo.10o"))
    assert rep["interval_seconds"] == 30.0


def test_diff_equal():
    a = rp.load(fixture("demo.10o"))
    b = rp.load(fixture("demo.10o"))
    out = diff_datasets(a, b)
    assert out["equal"] is True
    assert out["differences"] == []


def test_diff_finds_mismatch():
    a = rp.load(fixture("demo.10o"))
    b = a.copy(deep=True)
    # Re-assign the whole C1 array to make sure the mutation sticks.
    new_vals = b["C1"].values.copy()
    # Pick the first non-NaN cell to bump.
    import numpy as np

    nonnan = np.argwhere(np.isfinite(new_vals))
    assert nonnan.size, "fixture has no finite C1 cells"
    i, j = nonnan[0]
    new_vals[i, j] += 100.0
    b = b.assign({"C1": (b["C1"].dims, new_vals)})
    out = diff_datasets(a, b)
    assert out["equal"] is False
    assert any(d["var"] == "C1" for d in out["differences"])


def test_concat_two_copies(tmp_path):
    """Concatenating a file with itself dedupes back to the original."""
    a = rp.load(fixture("demo.10o"))
    combined = concat_files([fixture("demo.10o"), fixture("demo.10o")])
    assert combined.time.size == a.time.size  # dedup


def test_concat_no_files_raises():
    with pytest.raises(ValueError):
        concat_files([])


def test_concat_orders_epochs_across_reversed_files_and_keeps_first_duplicate(tmp_path):
    import numpy as np

    pytest.importorskip("netCDF4")
    ds = rp.load(fixture("demo.10o"))
    late = ds.isel(time=[1]).copy(deep=True)
    late["L1"][:] = 1.5
    late.coords["epoch_flag"] = ("time", [1])
    late.coords["receiver_clock_offset"] = ("time", [0.25])
    path = tmp_path / "late.nc"
    late.to_netcdf(path)
    joined = concat_files([path, fixture("demo.10o")])
    np.testing.assert_array_equal(joined.time, ds.time)
    np.testing.assert_array_equal(joined.epoch_flag, [0, 1])
    np.testing.assert_array_equal(joined.receiver_clock_offset, [-0.12345, 0.25])
    np.testing.assert_array_equal(joined.L1.isel(time=1), 1.5)
    assert joined.attrs["time_offset"] == [-0.12345, 0.25]


def test_concat_retains_distinct_picoseconds(tmp_path):
    import numpy as np

    pytest.importorskip("netCDF4")
    ds = rp.load(fixture("demo.10o")).isel(time=[0])
    paths = []
    for i, ps in enumerate([500, None, 7, 500]):
        paths.append(tmp_path / f"{i}.nc")
        part = ds.copy(deep=True)
        if ps is not None:
            part.coords["time_residual_ps"] = ("time", [ps])
        part["C1"][:] = i
        part.to_netcdf(paths[-1])
    joined = concat_files(paths)
    np.testing.assert_array_equal(joined.time_residual_ps, [0, 7, 500])
    np.testing.assert_array_equal(joined.C1.isel(sv=0), [1, 2, 0])


def test_concat_rejects_mixed_file_types_and_conflicting_station(tmp_path):
    with pytest.raises(ValueError, match="rinextype"):
        concat_files([fixture("demo.10o"), fixture("demo.10n")])
    pytest.importorskip("netCDF4")
    path = tmp_path / "unrelated.nc"
    rp.load(fixture("demo.10o")).assign_attrs(marker_name="ELSE").to_netcdf(path)
    with pytest.raises(ValueError, match="marker_name"):
        concat_files([path, fixture("demo.10o")], strict=True)


def test_diff_coordinates_dimensions_and_absolute_tolerance():
    import numpy as np
    import xarray as xr

    ds = xr.Dataset(
        {"C1C": (("time", "sv"), [[25e6, np.nan], [25e6, 25e6]])},
        coords={"time": [1, 2], "sv": ["G01", "G02"], "offset": ("time", [1.0, np.nan])},
    )
    perturbed = ds.assign(C1C=ds.C1C + 0.001)
    delta = diff_datasets(ds, perturbed)["differences"]
    assert delta[0]["var"] == "C1C"
    assert delta[0]["first_at"] == (0, 0) and delta[0]["n_mismatch"] == 3
    assert diff_datasets(ds, perturbed, atol=0.002)["equal"]
    shifted = ds.assign_coords(sv=["G02", "G01"], offset=ds.offset + 0.001)
    delta = diff_datasets(ds, shifted, atol=1)["differences"]
    assert {entry["var"] for entry in delta} == {"sv", "offset"}
    assert diff_datasets(ds, ds.transpose())["differences"][0]["reason"] == "dims"
    assert not diff_datasets(ds, ds.drop_vars("offset"))["equal"]


def test_diff_scalars_nat_and_complex_values():
    import numpy as np
    import xarray as xr

    ds = xr.Dataset({"frequency": 4 + 2j, "stamp": np.datetime64("NaT", "ns")})
    assert diff_datasets(ds, ds)["equal"]
    delta = diff_datasets(ds, ds.assign(frequency=4 + 1j))["differences"]
    assert delta[0]["first_at"] == ()
    assert delta[0]["a_value"] == 4 + 2j
    with pytest.raises(ValueError, match="tolerance"):
        diff_datasets(ds, ds, atol=np.inf)


def test_validate_uses_file_cadence_and_detects_nonadjacent_duplicate_epochs(tmp_path):
    import numpy as np
    import xarray as xr

    pytest.importorskip("netCDF4")
    path = tmp_path / "obs.nc"
    times = np.datetime64("2025-01-01", "ns") + np.array([0, 0, 120, 0], dtype="timedelta64[s]")
    xr.Dataset(
        {"C1C": ("time", [0.0, 1.0, 2.0, 3.0])},
        coords={"time": times, "time_residual_ps": ("time", [1, 2, 1, 2])},
        attrs={"rinextype": "obs", "interval": 30.0},
    ).to_netcdf(path)
    report = validate_file(path)
    assert report["ok"]
    assert report["gap_threshold_seconds"] == 45
    assert report["gap_count"] == 1
    assert report["out_of_order_count"] == 1
    assert report["duplicate_count"] == 1


def test_validate_multi_product_prefers_obs(tmp_path):
    pytest.importorskip("netCDF4")
    path = tmp_path / "archive.nc"
    rp.load(fixture("demo.10n"), path)
    rp.load(fixture("demo.10o"), path)
    report = validate_file(path)
    assert report["product"] == "obs" and report["n_epochs"] == 2


def test_validate_nav_groups_satellites_and_epochs_separately():
    report = validate_file(fixture("demo.10n"))
    assert report["ok"]
    assert report["n_epochs"] == 1 and report["n_sv"] == 2
    assert report["duplicate_count"] == 0


def test_validate_sp3_accepts_letter_version():
    report = validate_file(fixture("example1.sp3a"))
    assert report["ok"] and report["n_epochs"] == 3


@pytest.mark.parametrize("fn", ["demo.10o", "minimal3.10o"])
def test_concat_filters_each_input_before_alignment(fn):
    path = fixture(fn)
    original = rp.load(path)
    window = (original.time.values[0], original.time.values[-1])
    options = {"use": "G", "meas": "L1", "interval": 60, "useindicators": True, "tlim": window}
    expected = rp.load(path, **options)
    joined = concat_files([path, path], **options)
    assert joined.identical(expected)
    assert joined.sizes["time"] > 0
    assert all(str(sv).startswith("G") for sv in joined.sv.values)
    assert all(name.startswith("L1") for name in joined.data_vars)
