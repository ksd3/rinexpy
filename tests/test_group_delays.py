"""Broadcast group delays, physical satellites and compact NAV records."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import GroupDelayIndex
from rinexpy.positioning import apply_tgd_correction, spp_solve, tgd_from_nav

from .conftest import fixture
from .test_nav3 import _nav_text, _orbit

_T = np.datetime64("2026-05-29T02:00:00", "ns")


def test_apply_group_delay_to_grid_by_column():
    labels = xr.DataArray(["G03", "G01", "G02", "G04"], dims="sv")
    observations = np.arange(24).reshape(2, 3, 4) + 20_000_000
    delays = {"G01": 5e-9, "G02": np.inf, "G03": -2e-9}
    actual = apply_tgd_correction(observations, labels, delays)
    expected = observations - 299_792_458.0 * np.array([-2e-9, 5e-9, 0, 0])
    np.testing.assert_array_equal(actual, expected)
    assert not np.shares_memory(actual, observations)


@pytest.mark.parametrize("labels", [["G01"], ["G01"] * 3, [["G01", "G02"]], None])
def test_group_delay_requires_one_label_per_satellite(labels):
    with pytest.raises(ValueError, match="sv_labels"):
        apply_tgd_correction([20e6, 21e6], labels, {"G01": 1e-9})
    with pytest.raises(ValueError, match="sv_labels"):
        spp_solve(np.zeros((2, 3)), np.ones(2), sv_labels=labels, tgd_map={})


@pytest.mark.parametrize("gamma", [np.inf, np.nan, [1.0]])
def test_group_delay_invalid_scale(gamma):
    with pytest.raises(ValueError, match="gamma"):
        apply_tgd_correction([20e6], ["G01"], {}, gamma=gamma)


def test_spp_with_numpy_labels_and_individual_delays():
    rx = np.array([2e6, -4e6, 4.5e6])
    sv = 1e6 * np.array([[22, 1, 14], [1, -23, 8], [7, 2, 25], [-13, 1, 22], [18, -19, 2]])
    labels = np.array(["G01", "G05", "G06", "G02", "G03"])
    delays = np.array([0.0, -2e-9, 1e-8, 3e-9, -5e-9])
    ranges = np.linalg.norm(sv - rx, axis=1) + 299_792_458.0 * delays
    original = ranges.copy()
    mapping = dict(zip(labels, delays, strict=True))
    solution = spp_solve(sv, ranges, sv_labels=labels, tgd_map=mapping)
    np.testing.assert_allclose(solution["position"], rx, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(ranges, original)


def _mixed(version, records):
    def message(sv, kind, source, a, b):
        body = _orbit(sv, *([[1, 2, 3, 4]] * 4), [20, source, 655, 0], [2, 0, a, b], [40])
        return f"> EPH {sv} {kind}\n{body}" if version == 4.02 else body

    source = _nav_text(
        message("E01", "INAV", 513, 2e-9, 3e-9),
        message("E01", "FNAV", 258, 4e-9, 0),
        message("E01", "INAV", 516, 6e-9, 8e-9),
        message("E02", "FNAV", 258, 0, 0),
        message("E03", "INAV", 517, 5e-9, 0),
        message("C07", "D1", 0, -2e-9, 7e-9),
        message("C08", "D1", 0, None, 0),
        version=version,
    )
    return rp.rinexnav(source, records=records)


@pytest.mark.parametrize("version", [3.05, 4.02])
@pytest.mark.parametrize("records", [True, False])
def test_simultaneous_galileo_and_beidou_fields(version, records):
    nav = _mixed(version, records)
    if not records:
        nav = nav.transpose("sv", "time")
    assert tgd_from_nav(nav, _T, field="BGDe5a") == {"E01": 4e-9, "E02": 0.0, "E03": 5e-9}
    assert tgd_from_nav(nav, _T, field="BGDe5b") == {"E01": 3e-9, "E03": 0.0}
    assert tgd_from_nav(nav, _T, field="TGD1") == {"C07": -2e-9}
    assert tgd_from_nav(nav, _T, field="TGD2") == {"C07": 7e-9, "C08": 0.0}
    assert tgd_from_nav(nav, _T - np.timedelta64(1, "ns"), field="BGDe5b") == {}
    assert tgd_from_nav(nav, _T) == {}


@pytest.mark.parametrize("records", [True, False])
def test_real_galileo_bgd_same_physical_prn(records):
    nav = rp.rinexnav(fixture("BRDC00IGS_R_20201360000_01D_MN.rnx"), records=records)
    time = nav.time.values.max()
    assert tgd_from_nav(nav, time, field="BGDe5a") == {"E24": 4.54019755125e-8}
    assert tgd_from_nav(nav, time, field="BGDe5b") == {"E24": 5.09899109602e-8}


def _gps():
    time = _T + np.array([4, 3, 2, 0, 1, 2, 1, 0]) * np.timedelta64(1, "s")
    time[-1] = np.datetime64("NaT", "ns")
    return xr.Dataset(
        {"TGD": ("record", [5e-9, np.nan, -7e-9, 0.0, np.inf, 6e-9, 1e-9, 6e-9])},
        coords={
            "time": ("record", time),
            "sv": ("record", ["G01"] * 4 + ["G02", "G01", "G02", "G03"]),
        },
    )


def test_earlier_finite_values_unsorted_ties_offsets_and_age_boundaries():
    nav = _gps()
    query = "2026-05-29T03:00:03+01:00"
    assert tgd_from_nav(nav, query) == {"G01": -7e-9, "G02": 1e-9}
    assert tgd_from_nav(nav, query, max_age_s=1) == {"G01": -7e-9}
    assert tgd_from_nav(nav, query, max_age_s=0.999999999) == {}
    assert tgd_from_nav(nav, _T, max_age_s=0) == {"G01": 0.0}
    assert tgd_from_nav(nav, _T + np.timedelta64(1, "ns"), max_age_s=0) == {}
    assert tgd_from_nav(nav.isel(record=slice(0, 0)), query) == {}


def test_unknown_source_bits_and_time_do_not_create_bgd():
    nav = _mixed(3.05, True)
    for invalid in [np.nan, 0, 3, 7, 516.1, -1, np.inf]:
        nav.DataSrc.values[:] = invalid
        with np.errstate(all="raise"):
            assert tgd_from_nav(nav, _T, field="BGDe5b") == {}
    with pytest.raises(ValueError, match="epoch"):
        tgd_from_nav(nav, np.datetime64("NaT", "ns"))


@pytest.mark.parametrize("bad", [-0.1, np.inf, np.nan, True, "30"])
def test_invalid_max_age(bad):
    with pytest.raises(ValueError, match="max_age_s"):
        tgd_from_nav(_gps(), _T, max_age_s=bad)


def test_bulk_over_block_boundaries_and_reversed_time():
    nav = _gps()
    index = GroupDelayIndex(nav)
    epoch = _T + np.arange(-1, 15_001)[::-1] * np.timedelta64(1, "ms")
    with np.errstate(all="raise"):
        values = index.sample(["G02", "G01", "R01"], epoch[:, None], max_age_s=1)
    assert values.shape == (len(epoch), 3)
    assert np.isnan(values[:, 2]).all()
    for i in [0, 5, 10922, 10923, 11000, 12000, 12001, 12999, 13000, 13999, 14000, 15000, 15001]:
        expected = tgd_from_nav(nav, epoch[i], max_age_s=1)
        assert index.at(epoch[i], max_age_s=1) == expected
        row = [expected.get(sv, np.nan) for sv in ("G02", "G01", "R01")]
        np.testing.assert_array_equal(values[i], row)


@pytest.mark.parametrize("field", ["TGD1", "TGD2", "BGDe5a", "BGDe5b", "TGD"])
@pytest.mark.parametrize("records", [False, True])
def test_index_preserves_physical_label_and_snapshot(field, records):
    nav = _mixed(4.02, records)
    idx = GroupDelayIndex(nav, field=field)
    expected = tgd_from_nav(nav, _T, field=field)
    if field in nav:
        nav[field].values[:] = 1.0
    assert idx.at(_T) == expected
    assert idx.at(_T + np.timedelta64(1, "s"), max_age_s=0) == {}
    values = idx.sample(["E01_1", "E02", "C08"], _T)
    np.testing.assert_array_equal(
        values, [expected.get(sv, np.nan) for sv in ("E01", "E02", "C08")]
    )
    assert idx.sample("E01", _T).shape == ()
    assert idx.sample([], _T).shape == (0,)
    assert np.isnan(idx.sample("E01", np.datetime64("NaT", "ns")))


def test_index_age_does_not_wrap_for_long_archives():
    first = np.datetime64("1700-01-01", "ns")
    last = np.datetime64("2150-01-01", "ns")
    nav = xr.Dataset(
        {"TGD": ("record", [2e-9, -4e-9])},
        coords={"time": ("record", [first, last]), "sv": ("record", ["G02", "G02"])},
    )
    idx = GroupDelayIndex(nav)
    with np.errstate(all="raise"):
        assert idx.sample("G02", first, max_age_s=0).item() == 2e-9
        assert idx.sample("G02", last, max_age_s=0).item() == -4e-9
        assert np.isnan(idx.sample("G02", last - np.timedelta64(1, "ns"), max_age_s=7200))
    with pytest.raises(ValueError, match="max_age_s"):
        idx.sample("G02", last, max_age_s=np.nan)
