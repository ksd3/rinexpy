"""Guard position, clock, wet delay and inter-system bias state against bad inputs."""

import numpy as np
import pytest

from rinexpy.kalman import StaticPPPFilter
from rinexpy.kalman_multignss import StaticPPPFilterMultiGNSS
from rinexpy.kalman_ztd import StaticPPPFilterZTD

_XYZ = (1e6, 2e6, 5e6)
_FILTERS = [StaticPPPFilter, StaticPPPFilterZTD, StaticPPPFilterMultiGNSS]


def _new(cls, position=_XYZ, **kwargs):
    if cls is StaticPPPFilterMultiGNSS:
        kwargs["constellations"] = "GEGG"
    return cls(n_sv=4, initial_position=position, **kwargs)


@pytest.mark.parametrize("cls", _FILTERS)
@pytest.mark.parametrize("index", [-1, 4, 1.5, True, np.nan])
def test_invalid_resets_never_affect_a_state(cls, index):
    state = _new(cls)
    state.x[:] = np.arange(state.x.size)
    before = state.x.copy(), state.P.copy()
    with pytest.raises(ValueError, match="sv_index"):
        state.reset_ambiguity(index)
    if hasattr(state, "reset_ambiguities"):
        with pytest.raises(ValueError, match="sv_index"):
            state.reset_ambiguities([0, index])
    np.testing.assert_array_equal(state.x, before[0])
    np.testing.assert_array_equal(state.P, before[1])
    state.reset_ambiguity(np.int32(0))
    assert state.ambiguities_m[0] == 0


@pytest.mark.parametrize("cls", _FILTERS)
def test_nonfinite_time_and_initial_conditions(cls):
    state = _new(cls)
    before = state.P.copy()
    for step in (np.nan, np.inf, -1):
        with pytest.raises(ValueError, match="dt"):
            state.predict(step)
    np.testing.assert_array_equal(state.P, before)
    for position in ((np.nan, 2.0, 3.0), [1.0], 1.0):
        with pytest.raises(ValueError, match="position"):
            _new(cls, position)
    for param in ("sigma_phase", "sigma_code", "sigma_clock_rate_m", "sigma_ambig_init_m"):
        for bad in (np.nan, np.inf, -1.0, 1e160):
            with pytest.raises(ValueError, match=param):
                _new(cls, **{param: bad})
    if cls is not StaticPPPFilter:
        with pytest.raises(ValueError, match="zwd"):
            _new(cls, initial_zwd_m=np.nan)


def _epoch():
    sv = np.array([[2.5e7, 1e6, 2e6], [5e6, -2.3e7, 8e6], [0, 2e7, 2e7], [2e7, 2e7, -3e6]])
    ranges = np.linalg.norm(sv - _XYZ, axis=1) + 20.0
    return [sv, np.zeros(4), ranges, ranges + 0.1, np.ones(4), np.ones(4)]


def _update(state, args):
    sv, clock, code, phase, wet, delay = args
    if isinstance(state, StaticPPPFilter):
        state.update(sv, clock, code, phase, tropo_m=delay)
    else:
        state.update(sv, clock, code, phase, wet, tropo_apriori_m=delay)


@pytest.mark.parametrize("cls", _FILTERS)
@pytest.mark.parametrize("field", range(6))
def test_missing_products_match_skipping_only_the_unusable_row(cls, field):
    if field == 4 and cls is StaticPPPFilter:
        return
    actual, expected = _new(cls), _new(cls)
    damaged = _epoch()
    if field == 0:
        damaged[0][0, 1] = np.nan
    else:
        damaged[field][0] = np.inf
    saved = [a.copy() for a in damaged]
    masked = _epoch()
    if field != 3:
        masked[2][0] = np.nan
    if field != 2:
        masked[3][0] = np.nan
    for a, b in [(damaged, masked), (_epoch(), _epoch())]:
        _update(actual, a)
        _update(expected, b)
        assert np.isfinite(actual.x).all() and np.isfinite(actual.P).all()
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_array_equal(actual.P, expected.P)
        np.testing.assert_array_equal(actual._ambig_initialised, expected._ambig_initialised)
    for original, after in zip(saved, damaged, strict=True):
        np.testing.assert_array_equal(original, after)


@pytest.mark.parametrize("cls", _FILTERS)
def test_no_accidental_broadcasting(cls):
    state = _new(cls)
    before = state.x.copy(), state.P.copy()
    for field in range(6):
        if field == 4 and cls is StaticPPPFilter:
            continue
        epoch = _epoch()
        epoch[field] = np.ones(4) if field == 0 else np.ones((4, 1))
        with pytest.raises(ValueError, match="shape mismatch"):
            _update(state, epoch)
        np.testing.assert_array_equal(state.x, before[0])
        np.testing.assert_array_equal(state.P, before[1])


def test_malformed_slip_epoch_and_missing_geometry_leave_tracking_history_intact():
    state = _new(StaticPPPFilter)
    sv, clock, p1, p2, *_ = _epoch()
    phase = np.full(4, 1e8)
    state.update_with_slip_check(sv, clock, p1, p2, phase, phase)
    history = state._prev_mw_wl_cycles.copy()
    with pytest.raises(ValueError, match="shape mismatch"):
        state.update_with_slip_check(sv, clock[:2], p1, p2, phase + 100, phase)
    np.testing.assert_array_equal(state._prev_mw_wl_cycles, history)
    sv[:] = np.nan
    slips = state.update_with_slip_check(sv, clock, p1, p2, phase + 100, phase)
    assert not slips.any()
    np.testing.assert_array_equal(state._prev_mw_wl_cycles, history)
