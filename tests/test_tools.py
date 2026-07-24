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
