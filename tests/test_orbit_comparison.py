"""Independent local-frame, clock datum and product alignment checks."""

import numpy as np
import pytest
import xarray as xr

from rinexpy.orbit_comparison import compare_orbits

_C = 299_792_458.0


def _pair(*, epochs=(0, 300, 620, 930, 1200), labels=("G01",), velocity=True):
    """Tilt an analytic circular orbit and rotate it onto terrestrial axes."""
    t = np.asarray(epochs, float)
    times = np.datetime64("2024-04-09", "ns") + t.astype("timedelta64[s]")
    nu = t * 2 * np.pi / 43_082
    tilt = np.deg2rad(57.0)
    spin = 7.2921151467e-5
    angle = t * spin
    x = np.column_stack([np.cos(angle), -np.sin(angle), np.zeros_like(t)])
    y = np.column_stack([np.sin(angle), np.cos(angle), np.zeros_like(t)])
    z = np.broadcast_to([0, 0, 1], x.shape)
    plane = np.cos(tilt) * y + np.sin(tilt) * z
    radial = np.cos(nu[:, None]) * x + np.sin(nu[:, None]) * plane
    along = -np.sin(nu[:, None]) * x + np.cos(nu[:, None]) * plane
    normal = -np.sin(tilt) * y + np.cos(tilt) * z
    position = radial * 26_560_000
    # Include a radial velocity. A normalized velocity vector is not
    # the transverse axis when radial speed is nonzero.
    inertial = along * 3870 + radial * 120
    speed = inertial - np.cross([0, 0, spin], position)
    offset = 2 * radial - 3 * along + 4 * normal
    coords = {"time": times, "sv": list(labels), "ECEF": ["x", "y", "z"]}
    attrs = {"coord_sys": "IGS20", "time_system": "GPS", "interval": 300.0}

    def xyz(array, unit):
        return (
            ("time", "sv", "ECEF"),
            np.repeat(array[:, None], len(labels), axis=1),
            {"units": unit},
        )

    ref = xr.Dataset({"position": xyz(position * 1e-3, "km")}, coords=coords, attrs=attrs)
    if velocity:
        ref["velocity"] = xyz(speed * 10, "dm/s")
    test = xr.Dataset({"position": xyz(position + offset, "m")}, coords=coords, attrs=attrs)
    return ref, test


@pytest.mark.parametrize("velocity", [False, True])
def test_reference_orbit_frame_has_expected_handedness_and_inertial_rate(velocity):
    ref, test = _pair(velocity=velocity)
    result = compare_orbits(ref, test)
    for name, expected in (
        ("radial", 2),
        ("along_track", -3),
        ("cross_track", 4),
        ("orbit_error", np.sqrt(29)),
    ):
        np.testing.assert_allclose(result[name], expected, rtol=0, atol=1e-8)
        assert result[name].attrs == {"units": "m"}
    assert result.ecef_difference.dims == ("time", "sv", "ECEF")
    expected = [1] * 5 if velocity else [3, 2, 2, 2, 3]
    np.testing.assert_array_equal(result.frame_source[:, 0], expected)
    assert result.clock_difference.isnull().all()
    assert result.attrs["difference"] == "candidate minus reference"
    assert result.attrs["max_gap_s"] == 450


def test_exact_intersection_normalization_and_full_reference_cadence():
    ref, test = _pair(labels=("R05", "G02", "G01"), velocity=False)
    ref = ref.isel(time=[4, 1, 2, 0, 3], ECEF=[2, 0, 1]).transpose("sv", "ECEF", "time")
    ref = ref.assign_coords(sv=["R05", "02", "1"])
    test = test.isel(time=[3, 1], sv=[2, 1], ECEF=[1, 2, 0])
    test.attrs.update(time_system="GPST", coord_sys="igs20 ")
    result = compare_orbits(ref, test)
    np.testing.assert_array_equal(result.sv, ["G01", "G02"])
    np.testing.assert_array_equal(result.time, test.time.values[::-1])
    np.testing.assert_array_equal(result.frame_source, [[2, 2], [2, 2]])
    np.testing.assert_allclose(result.along_track, -3, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.cross_track, 4, atol=1e-8, rtol=0)
    # An adjacent epoch one nanosecond away is never interpolated or paired.
    test = test.assign_coords(time=test.time + np.timedelta64(1, "ns"))
    with pytest.raises(ValueError, match="no common"):
        compare_orbits(ref, test)


def test_clocks_preserve_raw_differences_and_remove_each_constellation_datum():
    labels = ("G01", "G02", "E01", "E02", "E03")
    ref, test = _pair(epochs=(0, 300), labels=labels)
    reference = np.full((2, 5), 150.0)
    delta = np.array([[8, 12, -4, -6, -8], [8, 12, -4, -6, -8]], float)
    reference[1, 1] = 999999.999999
    ref["clock"] = (("time", "sv"), reference, {"units": "us"})
    seconds = 150e-6 + delta / _C
    seconds[1, 3] = np.nan
    test["clock"] = (("sv", "time"), seconds.T, {"units": "s"})
    # The clock is still observable with an unavailable candidate position.
    test.position.values[0, 0] = 0
    raw = compare_orbits(ref, test)
    aligned = compare_orbits(ref, test, align_clock="constellation")
    delta[1, [1, 3]] = np.nan
    np.testing.assert_allclose(raw.clock_difference.sel(sv=list(labels)), delta, atol=1e-9)
    xr.testing.assert_identical(aligned.clock_raw, raw.clock_raw)
    np.testing.assert_allclose(aligned.clock_raw.sel(sv=list(labels)), delta, atol=1e-9)
    np.testing.assert_array_equal(aligned.constellation, ["E", "G"])
    np.testing.assert_array_equal(aligned.clock_count, [[3, 2], [2, 1]])
    np.testing.assert_allclose(aligned.clock_mean, [[-6, 10], [-6, np.nan]], atol=1e-9)
    np.testing.assert_allclose(
        aligned.clock_difference,
        [[2, 0, -2, -2, 2], [2, np.nan, -2, np.nan, np.nan]],
        atol=1e-9,
    )
    assert np.isnan(aligned.orbit_error.sel(sv="G01").values[0])
    assert ref.clock.values[1, 1] == 999999.999999
    strict = compare_orbits(ref, test, align_clock="constellation", min_clock_satellites=3)
    assert strict.clock_difference.isel(time=1).isnull().all()


def test_gaps_maneuvers_missing_positions_and_single_epoch():
    ref, test = _pair(epochs=(0, 300, 600, 1200, 1500, 1800), velocity=False)
    ref["orbit_maneuver"] = (("time", "sv"), [[False], [True], [False], [False], [False], [False]])
    ref.position.values[4, 0, 1] = np.nan
    result = compare_orbits(ref, test)
    np.testing.assert_array_equal(result.frame_source[:, 0], [0, 3, 3, 0, 0, 0])
    assert np.isnan(result.radial[4, 0])
    assert np.isnan(result.cross_track[3, 0])
    np.testing.assert_allclose(result.radial[3, 0], 2, atol=1e-8)
    wider = compare_orbits(ref, test, max_gap_s=600)
    np.testing.assert_array_equal(wider.frame_source[:, 0], [0, 3, 2, 3, 0, 0])
    one = compare_orbits(ref.isel(time=[0]), test)
    assert one.frame_source.item() == 0
    assert np.isnan(one.along_track.item())
    assert one.radial.item() == 2


def test_stationary_ecef_geostationary_satellite_and_invalid_velocity():
    ref, test = _pair(epochs=(0, 300, 600))
    ref.position.values[:] = [42164, 0, 0]
    ref.velocity.values[:] = 0
    ref.velocity.values[1] = np.nan
    test.position.values[:] = [42164001, 2, 3]
    ds = compare_orbits(ref, test)
    np.testing.assert_array_equal(ds.frame_source[:, 0], [1, 2, 1])
    np.testing.assert_allclose(ds.radial, 1)
    np.testing.assert_allclose(ds.along_track, 2)
    np.testing.assert_allclose(ds.cross_track, 3)
    ref.attrs["rinextype"] = "sp3"  # Zero SP3 V vectors denote missing velocities.
    inferred = compare_orbits(ref, test)
    np.testing.assert_array_equal(inferred.frame_source[:, 0], [3, 2, 3])


@pytest.mark.parametrize(("key", "conflict"), [("coord_sys", "ITRF0"), ("time_system", "UTC")])
def test_frame_and_time_system_requirements(key, conflict):
    ref, test = _pair()
    del test.attrs[key]
    with pytest.raises(ValueError, match=key):
        compare_orbits(ref, test)
    compare_orbits(ref, test, assume_aligned=True)
    test.attrs[key] = conflict
    with pytest.raises(ValueError, match=key):
        compare_orbits(ref, test, assume_aligned=True)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"max_gap_s": 0}, "max_gap_s"),
        ({"max_gap_s": np.inf}, "max_gap_s"),
        ({"align_clock": "daily"}, "align_clock"),
        ({"min_clock_satellites": 1}, "min_clock_satellites"),
        ({"min_clock_satellites": 2.5}, "min_clock_satellites"),
    ],
)
def test_comparison_requires_valid_options(options, error):
    with pytest.raises(ValueError, match=error):
        compare_orbits(*_pair(), **options)


def test_invalid_axes_and_units_are_not_silently_aligned():
    ref, test = _pair(labels=("G01", "G02"))
    with pytest.raises(ValueError, match="duplicate satellite"):
        compare_orbits(ref.assign_coords(sv=["01", "G01"]), test)
    with pytest.raises(ValueError, match="unique"):
        compare_orbits(ref.isel(time=[0, 0]), test)
    with pytest.raises(ValueError, match="NaT"):
        compare_orbits(ref.isel(time=[0]).assign_coords(time=[np.datetime64("NaT", "ns")]), test)
    with pytest.raises(ValueError, match="no common"):
        compare_orbits(ref, test.assign_coords(sv=["R01", "R02"]))
    with pytest.raises(ValueError, match="x, y and z"):
        compare_orbits(ref, test.assign_coords(ECEF=["x", "z", "z"]))
    with pytest.raises(ValueError, match="position"):
        compare_orbits(ref, test.drop_vars("position"))
    test.position.attrs["units"] = "ft"
    with pytest.raises(ValueError, match="position units"):
        compare_orbits(ref, test)


def test_validation_example_undoes_velocity_projection_and_signs():
    from benchmarks.compare_orbits import _orthogonal_rtn

    # Radial speed 3 and transverse speed 4 give a non-unit cross product.
    position = np.array([[26560, 0, 0]])
    velocity = np.array([[3, 4, 0]])
    # Project an RTN difference of [2, 5, -3] on the gnssanalysis convention.
    projections = np.array([[2, -26 / 5, 12 / 5]])
    np.testing.assert_allclose(_orthogonal_rtn(projections, position, velocity), [[2, 5, -3]])
    with pytest.raises(ValueError, match="degenerate"):
        _orthogonal_rtn(projections, position, position)


def test_results_keep_units_and_provenance_through_netcdf(tmp_path):
    pytest.importorskip("netCDF4")
    ref, candidate = _pair(labels=("G01", "G02"))
    ref.attrs["agency"], candidate.attrs["agency"] = " REF", "TEST"
    result = compare_orbits(ref, candidate)
    path = tmp_path / "difference.nc"
    result.to_netcdf(path)
    restored = xr.load_dataset(path)
    xr.testing.assert_identical(result, restored)
    assert restored.attrs["reference_agency"] == "REF"
    assert restored.attrs["candidate_agency"] == "TEST"
    assert restored.clock_difference.attrs["units"] == "m"


def test_aligned_comparison_does_not_gather_other_fields_or_change_inputs(monkeypatch):
    reference, candidate = _pair(labels=("G01", "G02"))
    for i, ds in enumerate((reference, candidate)):
        ds["clock"] = (("time", "sv"), np.full((5, 2), 40.0 + i), {"units": "us"})
        ds["position_sigma"] = (("time", "sv", "ECEF"), np.ones((5, 2, 3)))
    originals = [ds.copy(deep=True) for ds in (reference, candidate)]

    def unexpected(*args, **kwargs):
        raise AssertionError("identical axes should not be gathered")

    monkeypatch.setattr(xr.Dataset, "isel", unexpected)
    result = compare_orbits(reference, candidate)
    np.testing.assert_allclose(result.clock_raw, _C * 1e-6)
    result.ecef_difference.values[:] = 0
    result.clock_raw.values[:] = 0
    xr.testing.assert_identical(reference, originals[0])
    xr.testing.assert_identical(candidate, originals[1])


def test_sparse_clock_matches_after_sorting_both_products_and_trimming_satellites():
    reference, candidate = _pair(labels=("R02", "G03", "G01"), velocity=False)
    base = np.arange(15, dtype=float).reshape(5, 3)
    reference["clock"] = (("time", "sv"), base, {"units": "us"})
    candidate["clock"] = (("time", "sv"), base + np.array([0, 2, 1]), {"units": "us"})
    ref = reference.isel(time=[1, 3, 0, 4, 2])
    test = candidate.isel(time=[4, 2], sv=[2, 1])
    result = compare_orbits(ref, test)
    np.testing.assert_array_equal(result.sv, ["G01", "G03"])
    np.testing.assert_array_equal(result.time, reference.time.values[[2, 4]])
    np.testing.assert_array_equal(result.frame_source, [[2, 2], [3, 3]])
    np.testing.assert_allclose(result.clock_raw, _C * 1e-6 * np.array([[1, 2], [1, 2]]))
    missing = compare_orbits(ref.drop_vars("clock"), test)
    assert missing.clock_raw.shape == result.clock_raw.shape
    assert missing.clock_raw.isnull().all()
