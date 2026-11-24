"""GPS range error study against controlled clocks and orbital reference points."""

from copy import deepcopy

import numpy as np
import pytest
import xarray as xr
from benchmarks.check_gps_sisre import _conflicts, _reference, _relativity, _report, evaluate

import rinexpy as rp

from .conftest import fixture

_C = 299_792_458.0


def _products():
    """Use two actual orbits on a synthetic 2024 grid, with known radial offsets."""
    nav = rp.rinexnav(fixture("demo.10n"), records=True)
    epoch = np.datetime64("2024-04-09T00:00:00", "ns")
    nav = nav.assign_coords(time=("record", [epoch, epoch]))
    nav.GPSWeek.values[:] = 2309
    nav.Toe.values[:] = 172800
    nav.TransTime.values[:] = 172700
    nav.TGD.values[:] = [1.5e-8, -0.5e-8]
    times = epoch + np.arange(16) * np.timedelta64(300, "s")
    state = rp.broadcast_state(nav, nav.sv.values, times[:, None], velocity=True)
    assert state["valid"].all()
    axes = state["position_m"]
    offsets = np.array([0.6, 1.4])
    # Positive ANTEX Z points inward. Center of mass is farther out.
    com = axes + axes / np.linalg.norm(axes, axis=-1, keepdims=True) * offsets[:, None]
    radial = np.sum(axes * state["velocity_m_per_s"], axis=-1)
    # Remove periodic relativity and add a different common clock datum at each epoch.
    clocks = state["clock_bias_s"] + 2 * radial / _C**2 + np.arange(16)[:, None] / _C
    dims = ("time", "sv")
    ref = xr.Dataset(
        {
            "position": ((*dims, "ECEF"), com / 1000, {"units": "km"}),
            "clock": (dims, clocks * 1e6, {"units": "us"}),
        },
        coords={"time": times, "sv": nav.sv.values, "ECEF": ["x", "y", "z"]},
        attrs={"coord_sys": "IGS20", "time_system": "GPS"},
    )
    for flag in ("clock_predicted", "orbit_predicted", "orbit_maneuver", "clock_event"):
        ref[flag] = dims, np.zeros(clocks.shape, bool)
    antex = []
    for prn, meters in zip(nav.sv.values, offsets, strict=True):
        values = {
            "north": 0,
            "east": 0,
            "up": meters * 1000,
            "zenith_deg": [0, 14],
            "noazi": [0, 0],
        }
        antex.append({"serial": prn, "frequencies": {"G01": values, "G02": values}})
    return nav, ref, antex


def test_correct_apc_sign_precise_relativity_and_constellation_clock():
    nav, ref, atx = _products()
    original = ref.copy(deep=True)
    result = evaluate(nav, ref.isel(sv=[1, 0]), atx, atx)
    np.testing.assert_array_equal(result.sv, nav.sv)
    np.testing.assert_allclose(result.orbit_error, 0, atol=1e-8)
    np.testing.assert_allclose(result.relativity_check, 0, atol=1e-6)
    np.testing.assert_allclose(result.clock_mean.values[:, 0], -np.arange(16), atol=1e-6)
    np.testing.assert_allclose(result.sisre, 0, atol=1e-6)
    xr.testing.assert_identical(ref, original)


def test_polynomial_radius_rate_including_shifted_stencils():
    times = np.datetime64("2024-01-08") + np.arange(15) * np.timedelta64(900, "s")
    seconds = np.arange(15) * 900.0
    x = 2.6e7 + 1e-3 * seconds**2
    y = -1.2e6 + 1e-9 * seconds**3
    xyz = np.column_stack((x, y, np.zeros_like(x)))
    expected = -2 * (x * 2e-3 * seconds + y * 3e-9 * seconds**2) / _C**2
    actual = _relativity(times, xyz[:, None, :])
    np.testing.assert_allclose(actual[:, 0], expected, rtol=0, atol=1e-16)


def test_missing_antenna_or_different_clock_references(capsys):
    nav, ref, atx = _products()
    other = deepcopy(atx)
    other[1]["frequencies"]["G01"]["up"] -= 0.1
    with pytest.raises(ValueError, match="clock reference"):
        evaluate(nav, ref, atx, other)
    result = evaluate(nav, ref, atx, atx[:1])
    assert np.isnan(result.orbit_only.sel(sv="G13")).all()
    assert result.clock_count.values.max() == 1
    assert np.isnan(result.sisre).all()
    with pytest.raises(ValueError, match="no usable"):
        _report(result)
    assert "16 skipped for missing antenna" in capsys.readouterr().out


def test_reference_flags_and_unhealthy_broadcasts(capsys):
    nav, ref, atx = _products()
    ref.orbit_maneuver.values[2, 0] = True
    ref.orbit_predicted.values[3, 0] = True
    ref.clock_event.values[11, 1] = True
    ref.clock_predicted.values[12, 0] = True
    ref.clock.values[15, 0] = np.nan
    nav.TransTime.values[0] = 172801
    result = evaluate(nav, ref, atx, atx)
    assert not result.broadcast_available.values[0, 0]
    assert np.isnan(result.orbit_only.values[2:4, 0]).all()
    assert np.isfinite(result.orbit_only.values[11:, :]).all()
    # Both tracks lose their clock datum when one of two clocks is unusable.
    valid = result.sisre.notnull().all("sv")
    np.testing.assert_array_equal(np.flatnonzero(valid), [8, 9, 10, 13, 14])
    _report(result)
    assert "2 skipped for missing or flagged SP3 orbit" in capsys.readouterr().out
    nav.health.values[0] = 63
    assert not evaluate(nav, ref, atx, atx).broadcast_available.values[:, 0].any()


@pytest.mark.parametrize(
    ("key", "value"), [("coord_sys", "IGb14"), ("time_system", "UTC"), ("coord_sys", "")]
)
def test_reference_requires_sp3_frame(key, value):
    _, ref, _ = _products()
    with pytest.raises(ValueError, match="IGS20"):
        _reference(ref.assign_attrs({key: value}))


def test_reference_time_window_and_missing_epochs():
    _, ref, _ = _products()
    with pytest.raises(ValueError, match="regularly"):
        _reference(ref.drop_isel(time=5))
    with pytest.raises(ValueError, match="nine"):
        _reference(ref.isel(time=slice(8)))
    with pytest.raises(ValueError, match="WGS84"):
        _reference(ref.assign_coords(time=ref.time - np.timedelta64(365, "D")))
    ending = ref.assign_coords(time=ref.time + np.timedelta64(1365, "m"))
    checked, _ = _reference(ending)
    assert checked.sizes["time"] == 15
    with pytest.raises(ValueError, match="single"):
        _reference(ending.assign_coords(time=ending.time + np.timedelta64(1, "m")))


def test_unmasked_sp3_placeholders_in_custom_axis_order():
    _, ref, _ = _products()
    ref.position.values[0, 1] = 0
    ref.clock.values[12, 1] = 999999.999999
    checked, _ = _reference(ref.transpose("sv", "ECEF", "time"))
    assert checked.position.dims == ("time", "sv", "ECEF")
    assert np.isnan(checked.position.values[0, 1]).all()
    assert np.isnan(checked.clock.values[12, 1])
    assert np.isfinite(checked.clock.values[12, 0])


def test_repeat_transmission_with_same_issue_identifies_changed_fields():
    nav, _, _ = _products()
    nav = nav.isel(record=[0, 0, 1])
    nav.TransTime.values[1] += 600
    assert not _conflicts(nav)
    nav.IDOT.values[1] -= 2e-10
    saved = nav.copy(deep=True)
    result = _conflicts(nav)
    assert len(result) == 1 and "G06" in result[0] and "differing IDOT" in result[0]
    xr.testing.assert_identical(nav, saved)
