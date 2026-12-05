"""Filtering a cached observation should retain only applicable corrections."""

from datetime import timedelta
from importlib.util import find_spec
from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy._time import normalize_tlim
from rinexpy.netcdf import _time_indices, select_product, write_dataset

from .conftest import fixture
from .test_applied_corrections import _source
from .test_epoch_metadata import _clock_stream
from .test_observation_scales import _obs2, _record

_BIAS = "glonass_code_phase_bias_m"


@pytest.fixture
def archive(tmp_path):
    if find_spec("netCDF4") is None:
        pytest.importorskip("h5netcdf")
        pytest.importorskip("h5py")
    return tmp_path / "obs.nc"


def _mixed():
    end = _record("", "END OF HEADER")
    return _source().replace(
        end,
        _record("R L1C -0.25000", "SYS / PHASE SHIFT")
        + _record("G L1C  0.00000", "SYS / PHASE SHIFT")
        + _record(" C1C  -10.000", "GLONASS COD/PHS/BIS")
        + end,
    )


@pytest.mark.parametrize("reader", [rp.load, rp.rinexobs])
@pytest.mark.parametrize(
    "options",
    [
        {"use": "G", "meas": "L1C"},
        {"use": "R", "meas": "C1C"},
        {"use": {"R"}},
        {"meas": "S"},
        {"meas": ["L", "D"]},
    ],
)
def test_filtered_archive_keeps_the_same_corrections_as_text(archive, options, reader):
    rp.load(StringIO(_mixed()), out=archive, useindicators=True)
    expected = rp.load(StringIO(_mixed()), useindicators=True, **options)
    with reader(archive, **options) as subset:
        xr.testing.assert_equal(subset, expected)
        for name in expected.data_vars:
            assert subset[name].attrs == expected[name].attrs
        for key in ("dcbs_applied", "pcvs_applied", "phase_shifts"):
            assert subset.attrs.get(key) == expected.attrs.get(key)


def test_gps_subset_of_abmf_does_not_export_glonass_corrections(archive, tmp_path):
    source = fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip")
    raw = rp.load(source, out=archive)
    assert raw.L1C.attrs[_BIAS] == -71.940
    target = tmp_path / "gps.nc"
    with rp.load(archive, target, use="G", meas="L1C") as subset:
        assert subset.L1C.attrs == {"systems": "G"}
    with rp.rinexobs(target) as restored:
        assert restored.L1C.attrs == {"systems": "G"}
        exported = rp.to_rinex_obs(restored, tmp_path / "gps.rnx")
    header = rp.rinexheader(exported)
    assert header["fields"] == {"G": ["L1C"]}
    assert "GLONASS COD/PHS/BIS" not in header
    with rp.load(archive) as unfiltered:
        assert unfiltered.L1C.attrs == raw.L1C.attrs


def test_legacy_wildcard_factor_survives_system_selection(archive):
    rp.load(StringIO(_obs2()), out=archive)
    with rp.load(archive, use="G", meas="L1") as subset:
        assert subset.L1.attrs["scale_factors"] == "*=10"


def test_unobserved_declarations_and_lazy_columns_survive_filtering():
    da = pytest.importorskip("dask.array")
    from dask import delayed

    def forbidden():
        pytest.fail("signal values read during metadata selection")

    block = da.from_delayed(delayed(forbidden)(), shape=(1, 1), dtype="float64")
    meta = {"systems": "EGR", "scale_factors": "G=10 R=100", _BIAS: -2.0}
    data = xr.Dataset(
        {"L1C": (("time", "sv"), block, meta)},
        coords={"time": [0], "sv": ["G01"]},
        attrs={"phase_shifts": "G L1C  0.25000\nE\nR L1C  0.00000"},
    )
    subset = select_product(data, "obs", use={"G", "E"}, tlim=None)
    assert subset.L1C.attrs == {"systems": "EG", "scale_factors": "G=10"}
    assert subset.attrs["phase_shifts"] == "G L1C  0.25000\nE"
    assert data.L1C.attrs == meta
    assert data.attrs["phase_shifts"].endswith("R L1C  0.00000")


@pytest.mark.parametrize("version", ["2.11", "3.05", "4.02"])
def test_legacy_offset_list_tracks_the_filtered_time_axis(archive, version, tmp_path):
    original = rp.load(_clock_stream(version)).drop_vars("receiver_clock_offset")
    original.attrs["time_offset"] = [1e-6, 2e-6, 3e-6, 4e-6]
    engine = "netcdf4" if find_spec("netCDF4") is not None else "h5netcdf"
    original.to_netcdf(archive, engine=engine)
    target = tmp_path / "selected.nc"
    times = original.time.values
    with rp.load(archive, target, tlim=(times[1], times[-1]), interval=2) as subset:
        np.testing.assert_equal(subset.time.values, times[[1, 3]])
        np.testing.assert_equal(subset.attrs["time_offset"], [2e-6, 4e-6])
        assert "receiver_clock_offset" not in subset.coords
    with rp.rinexobs(target) as restored:
        shifted = rp.apply_receiver_clock(restored)
        expected = times[[1, 3]] - np.array([2, 4], dtype="timedelta64[us]")
        np.testing.assert_equal(shifted.time.values, expected)
    with rp.load(archive) as full:
        np.testing.assert_equal(full.attrs["time_offset"], original.attrs["time_offset"])


@pytest.mark.parametrize("value", [0.125, "external", [1, 2], ["a", "b", "c", "d"]])
def test_unrelated_offset_attributes_survive_selection(value):
    original = rp.load(_clock_stream("3.05")).drop_vars("receiver_clock_offset")
    original.attrs["time_offset"] = value
    subset = select_product(original, "obs", use=None, tlim=None, interval=2)
    assert subset.time.size == 2
    assert subset.attrs["time_offset"] == value


def test_modern_offset_coordinate_takes_priority_over_stale_attribute():
    original = rp.load(_clock_stream("3.05"))
    original.attrs["time_offset"] = [3, 2]
    subset = select_product(original, "obs", use=None, tlim=None, interval=3)
    np.testing.assert_equal(subset.attrs["time_offset"], [0.0, -4e-9])
    assert original.attrs["time_offset"] == [3, 2]


def _series(epochs_ps):
    ns, ps = np.divmod(np.array(epochs_ps, dtype=np.int64), 1000)
    return xr.Dataset(
        coords={
            "time": ns.view("datetime64[ns]"),
            "time_residual_ps": ("time", ps.astype("i2")),
        }
    )


def test_regular_archived_epochs_use_exact_inclusive_bounds_and_a_stride():
    data = _series([-1999, -999, 1, 1001, 2001, 3001, 4001])
    limits = normalize_tlim(
        ("1969-12-31T23:59:59.999999998002", "1970-01-01T00:00:00.000000003001")
    )
    selector = _time_indices(data, limits, 1001)
    assert selector == slice(1, 6, 2)
    result = select_product(data, "obs", use=None, tlim=limits, interval=1.001e-9)
    xr.testing.assert_equal(result, data.isel(time=[1, 3, 5]))
    huge = select_product(data, "obs", use=None, tlim=limits, interval=timedelta.max)
    xr.testing.assert_equal(huge, data.isel(time=[1]))


@pytest.mark.parametrize(
    ("epochs_ps", "spacing_ps", "expected"),
    [
        ([0, 1000, 3000, 3000, 4000], 1500, [0, 2]),
        ([0, 1000, 2001, 3000, 4000], 2000, [0, 2]),
        ([0, 1000, 2000, 10000, 11000, 12000], 2000, [0, 2, 3, 5]),
        ([1000, 2000, 2001, 2002], 2, [0, 1, 3]),
        ([2000, 1000, 0, 3000], 1, [0, 3]),
        ([2000], 1, [0]),
    ],
)
def test_irregular_axes_keep_spacing_relative_to_actual_epochs(epochs_ps, spacing_ps, expected):
    data = _series(epochs_ps)
    selector = _time_indices(data, None, spacing_ps)
    np.testing.assert_equal(np.arange(len(epochs_ps))[selector], expected)


@pytest.mark.parametrize("use", ["G", "R", {"G", "E"}, "C"])
@pytest.mark.parametrize("empty", [False, True])
def test_backend_subsets_materialize_for_contiguous_sparse_and_empty_indices(archive, use, empty):
    labels = ["E01", "G01", "G02", "R01", "E03"]
    times = np.datetime64("2019-07-19", "ns") + np.arange(100) * np.timedelta64(100, "ms")
    data = xr.Dataset(
        {"C1C": (("time", "sv"), np.arange(500).reshape(100, 5).astype(float))},
        coords={"sv": labels, "time": times},
        attrs={"rinextype": "obs"},
    )
    write_dataset(data, archive, group="OBS")
    tlim = ("2020-01-01", "2020-01-02") if empty else (times[5], times[75])
    svs = [i for i, label in enumerate(labels) if label[0] in use]
    expected = data.isel(time=[] if empty else [5, 25, 45, 65], sv=svs)
    with rp.load(archive, use=use, tlim=tlim, interval=2) as subset:
        xr.testing.assert_equal(subset.load(), expected)
