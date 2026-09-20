"""Tests for stitch_sp3 (multi-day SP3 concatenation with dedup)."""

from __future__ import annotations

import numpy as np
import pytest

import rinexpy as rp
from rinexpy.sp3 import stitch_sp3, write_sp3


def test_stitch_single_file_returns_unchanged():
    """One file in -> identical-shape dataset out."""
    one = stitch_sp3("tests/data/igs19362.sp3c")
    direct = rp.load_sp3("tests/data/igs19362.sp3c")
    assert one.time.size == direct.time.size
    assert one.sv.size == direct.sv.size
    np.testing.assert_array_equal(one.time.values, direct.time.values)


def test_stitch_same_file_twice_dedups():
    """Passing the same SP3 file twice should still produce one timeline."""
    a = rp.load_sp3("tests/data/igs19362.sp3c")
    stitched = stitch_sp3("tests/data/igs19362.sp3c", "tests/data/igs19362.sp3c")
    # Duplicate epochs collapse to one each.
    assert stitched.time.size == a.time.size
    # No duplicate timestamps remain.
    times = stitched.time.values
    assert len(np.unique(times)) == len(times)


def test_stitch_orders_time_axis_chronologically():
    """The output time axis is sorted regardless of input order."""
    stitched = stitch_sp3("tests/data/igs19362.sp3c", "tests/data/igs19362.sp3c")
    times = stitched.time.values
    assert np.all(times[1:] >= times[:-1])


def test_stitch_preserves_position_values():
    """Values at common epochs survive the concat + dedup."""
    one = rp.load_sp3("tests/data/igs19362.sp3c")
    stitched = stitch_sp3("tests/data/igs19362.sp3c")
    t = one.time.values[5]
    sv = "G07"
    a = one.position.sel(time=t, sv=sv).values
    b = stitched.position.sel(time=t, sv=sv).values
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_stitch_rejects_empty():
    with pytest.raises(ValueError, match="at least one"):
        stitch_sp3()


def test_stitch_overlapping_epochs_with_changed_satellites(tmp_path):
    ds = rp.load_sp3("tests/data/igs19362.sp3c", include_flags=True)
    early = ds.isel(time=slice(2), sv=slice(2))
    late = ds.isel(time=slice(1, 3), sv=slice(1, 3)).copy(deep=True)
    late["clock"].values[0, 0] += 1.0
    late["orbit_predicted"].values[0, 1] = True
    early_path = write_sp3(early, tmp_path / "early.sp3")
    late_path = write_sp3(late, tmp_path / "late.sp3")
    for files, preferred in [([early_path, late_path], early), ([late_path, early_path], late)]:
        result = stitch_sp3(*files, include_flags=True)
        assert result["t0"].ndim == 0
        assert result["t0"].values == early.time.values[0]
        assert result.attrs["Nepoch"] == 3
        np.testing.assert_array_equal(result.time, ds.time[:3])
        np.testing.assert_array_equal(result.sv, ds.sv[:3])
        np.testing.assert_array_equal(result.position[1], ds.position[1, :3])
        assert result.clock[1, 1] == preferred.clock.sel(sv="G02", time=ds.time.values[1])
        assert result.position[0, 2].isnull().all()
        assert result.position[2, 0].isnull().all()
        assert result.orbit_predicted.dtype == bool
        assert result.orbit_predicted[1, 2]
        assert not result.orbit_predicted[0, 2]


@pytest.mark.parametrize(("key", "value"), [("time_system", "UTC"), ("coord_sys", "WGS84")])
def test_stitch_rejects_incompatible_products(tmp_path, key, value):
    path = "tests/data/igs19362.sp3c"
    other = rp.load_sp3(path).isel(time=slice(1))
    other.attrs[key] = value
    other_path = write_sp3(other, tmp_path / "other.sp3")
    with pytest.raises(ValueError, match=key):
        stitch_sp3(path, other_path)


def test_stitch_selected_and_empty_windows():
    path = "tests/data/igs19362.sp3c"
    all_epochs = rp.load_sp3(path)
    day = all_epochs.time.values
    ds = stitch_sp3(path, path, tlim=(day[8], day[9]), use="G")
    assert ds.attrs["Nepoch"] == 2
    np.testing.assert_array_equal(ds.position, all_epochs.position[8:10])
    assert ds.t0.values == day[8]
    empty = stitch_sp3(path, path, tlim=("2099-01-01",) * 2)
    assert empty.attrs["Nepoch"] == 0
    assert np.isnat(empty.t0.values)
    assert empty.position.shape == (0, all_epochs.sv.size, 3)
