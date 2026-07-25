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
