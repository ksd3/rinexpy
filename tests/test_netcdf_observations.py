"""Filtering a cached observation should retain only applicable corrections."""

from importlib.util import find_spec
from io import StringIO

import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.netcdf import select_product

from .conftest import fixture
from .test_applied_corrections import _source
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
