"""SP3 export, including wide multi-constellation headers."""

import numpy as np
import pytest

from rinexpy.sp3 import load_sp3, write_sp3

from .conftest import fixture


@pytest.mark.parametrize(
    ("filename", "version", "system", "n_lines"),
    [("igs19362.sp3c", "c", "G", 5), ("minimal.sp3d", "d", "M", 7)],
)
def test_round_trip_orbits(tmp_path, filename, version, system, n_lines):
    ds = load_sp3(fixture(filename))
    out = write_sp3(ds, tmp_path / "orbits.sp3", version=version)
    lines = out.read_text().splitlines()
    ids = [line for line in lines if line.startswith("+ ")]
    accuracy = [line for line in lines if line.startswith("++")]
    assert len(ids) == len(accuracy) == n_lines
    assert all(len(line) == 60 for line in ids + accuracy)
    assert int(ids[0][3:6]) == ds.sv.size
    assert "".join(line[9:60] for line in ids).startswith("".join(ds.sv.values))
    assert lines[2 + 2 * n_lines][3] == system
    assert int(lines[0][32:39]) == ds.time.size
    assert lines[0].startswith(f"#{version}P")
    assert lines[-1] == "EOF"
    actual = load_sp3(out)
    for key in ("time", "sv", "position", "clock", "velocity", "dclock"):
        np.testing.assert_array_equal(actual[key], ds[key])
    for key in ("agency", "data_used", "orbit_type", "coord_sys", "time_system", "interval"):
        assert actual.attrs[key] == ds.attrs[key]


def test_write_subset_updates_header_and_respects_dimensions(tmp_path):
    ds = load_sp3(fixture("igs19362.sp3c")).isel(time=slice(48, 52, 2), sv=slice(2))
    ds = ds.assign_coords(time=ds.time + np.timedelta64(123456780, "ns"))
    ds.attrs.update(agency="TEST", orbit_type="EXT", coord_sys="WGS84", time_system="TAI")
    reordered = ds.sel(ECEF=["z", "x", "y"]).transpose("sv", "ECEF", "time")
    out = write_sp3(reordered, tmp_path / "subset.sp3")
    lines = out.read_text().splitlines()
    assert lines[0] == "#cP2017  2 14 12  0  0.12345678       2 ORBIT WGS84 EXT TEST"
    assert lines[1][:44] == "## 1936 216000.12345678  1800.00000000 57798"
    assert float(lines[1][45:60]) == pytest.approx(0.5 + 0.12345678 / 86400, abs=1e-13)
    assert lines[12][9:12] == "TAI"
    actual = load_sp3(out)
    assert actual["t0"].values == ds.time.values[0]
    np.testing.assert_array_equal(actual.time, ds.time)
    np.testing.assert_array_equal(actual.position, ds.position)
    np.testing.assert_array_equal(actual.clock, ds.clock)


def test_write_rejects_invalid_products_before_replacing_file(tmp_path):
    ds = load_sp3(fixture("minimal.sp3d"))
    path = tmp_path / "out.sp3"
    path.write_text("previous product")
    with pytest.raises(ValueError, match="85 satellites"):
        write_sp3(ds, path, version="c")
    with pytest.raises(ValueError, match="unsupported SP3"):
        write_sp3(ds, path, version="e")
    ds = ds.isel(sv=slice(2))
    with pytest.raises(ValueError, match="satellite ID"):
        write_sp3(ds.assign_coords(sv=["G123", "R01"]), path)
    with pytest.raises(ValueError, match="duplicate"):
        write_sp3(ds.assign_coords(sv=["G01", "G01"]), path)
    with pytest.raises(ValueError, match="epochs"):
        write_sp3(ds.isel(time=[]), path)
    with pytest.raises(ValueError, match="increasing"):
        write_sp3(ds.isel(time=[0, 0]), path)
    with pytest.raises(ValueError, match=r"F14\.6"):
        write_sp3(ds.assign(position=ds.position * 1000), path)
    assert path.read_text() == "previous product"


def test_sp3d_maximum_satellite_count(tmp_path):
    ds = load_sp3(fixture("minimal.sp3c")).isel(sv=[0] * 1000)
    labels = [f"{system}{i:02d}" for system in "CERGIJSLABDF" for i in range(1, 100)]
    ds = ds.assign_coords(sv=labels[:1000])
    with pytest.raises(ValueError, match="999 satellites"):
        write_sp3(ds, tmp_path / "too_many.sp3", version="d")
    out = write_sp3(ds.isel(sv=slice(999)), tmp_path / "all.sp3", version="d")
    np.testing.assert_array_equal(load_sp3(out).sv, labels[:999])


def test_write_velocity_and_missing_measurements(tmp_path):
    ds = load_sp3(fixture("example2.sp3a"))
    out = write_sp3(ds, tmp_path / "velocity.sp3", version="d")
    lines = out.read_text().splitlines()
    assert lines[0].startswith("#dV")
    assert lines[23].startswith("PG01")
    assert lines[24].startswith("VG01")
    assert lines[25].startswith("PG02")
    actual = load_sp3(out, mask_missing=True)
    np.testing.assert_array_equal(actual.sv, [f"G{int(sv):02d}" for sv in ds.sv.values])
    for key in ("position", "clock", "velocity", "dclock"):
        np.testing.assert_array_equal(actual[key], ds[key])
    # Writing sentinels must not alter the caller's NaN-filled inputs.
    assert ds.velocity.sel(sv="5").isnull().all()
    assert ds.dclock.sel(sv="5").isnull().all()


def test_write_clock_rates_only(tmp_path):
    ds = load_sp3(fixture("minimal.sp3c")).drop_vars(["clock", "velocity"])
    ds["dclock"].values[0, 0] = -0.015
    out = write_sp3(ds, tmp_path / "clock-rate.sp3")
    actual = load_sp3(out, mask_missing=True)
    assert actual.clock.isnull().all()
    assert actual.velocity.isnull().all()
    np.testing.assert_array_equal(actual.dclock, ds.dclock)


def test_write_flags_on_position_records_only(tmp_path):
    ds = load_sp3(fixture("example2.sp3a"), include_flags=True)
    ds["clock_event"].values[0, 0] = True
    ds["orbit_predicted"].values[0, 1] = True
    ds["clock_predicted"].values[0, 1] = True
    ds["orbit_maneuver"].values[2, -1] = True
    out = write_sp3(ds, tmp_path / "flagged.sp3")
    lines = out.read_text().splitlines()
    assert lines[23][74:80] == "E     "
    assert lines[25][74:80] == " P   P"
    assert lines[-3][74:80] == "    M "
    assert all(len(line) == 60 for line in lines if line.startswith("V"))
    actual = load_sp3(out, include_flags=True)
    for key in ("clock_event", "clock_predicted", "orbit_maneuver", "orbit_predicted"):
        np.testing.assert_array_equal(actual[key], ds[key])
    with pytest.raises(ValueError, match="boolean"):
        write_sp3(ds.assign(clock_event=ds["clock"]), out)


def test_write_header_accuracy_follows_the_selected_satellites(tmp_path):
    ds = load_sp3(fixture("igs19362.sp3c"), include_accuracy=True)
    ds = ds.isel(sv=[15, 7, 3, 24, 0], time=slice(2))
    path = write_sp3(ds, tmp_path / "accuracy.sp3")
    line = next(s for s in path.read_text().splitlines() if s.startswith("++"))
    assert line == "++         3  1  0  2  2" + "  0" * 12
    actual = load_sp3(path, include_accuracy=True)
    np.testing.assert_array_equal(actual.orbit_accuracy, ds.orbit_accuracy)


def test_write_sp3d_accuracy_in_later_header_lines(tmp_path):
    ds = load_sp3(fixture("minimal.sp3d")).isel(time=[0, 0])
    ds = ds.assign_coords(time=ds.time + np.arange(2) * np.timedelta64(1, "s"))
    codes = np.arange(ds.sv.size) - 30
    codes[-3:] = [-99, 999, 0]
    values = np.where(codes == 0, np.nan, np.exp2(codes) * 1e-3)
    ds["orbit_accuracy"] = ("sv", values, {"units": "m"})
    ds["orbit_accuracy"] = (
        ds.orbit_accuracy.broadcast_like(ds.clock).transpose("sv", "time").copy(deep=True)
    )
    path = write_sp3(ds, tmp_path / "accuracy.sp3", version="d")
    actual = load_sp3(path, include_accuracy=True)
    np.testing.assert_array_equal(actual.orbit_accuracy, values)
    ds.orbit_accuracy.values[0, 0] = 0.5
    with pytest.raises(ValueError, match="one orbit_accuracy"):
        write_sp3(ds, path, version="d")
    np.testing.assert_array_equal(load_sp3(path, include_accuracy=True).orbit_accuracy, values)


@pytest.mark.parametrize("value", [0, -0.032, np.inf, 0.001, 0.003, 2**-100 * 1e-3, 2**1000 * 1e-3])
def test_write_rejects_unrepresentable_orbit_accuracy(tmp_path, value):
    ds = load_sp3(fixture("minimal.sp3c")).isel(sv=[0])
    ds["orbit_accuracy"] = ("sv", [value])
    path = tmp_path / "accuracy.sp3"
    with pytest.raises(ValueError, match="orbit_accuracy"):
        write_sp3(ds, path)
    assert not path.exists()
