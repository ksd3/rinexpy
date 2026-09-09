"""Adversarial starts for a stationary receiver and its atmospheric model."""

import numpy as np
import pytest

import rinexpy as rp

from .test_ppp_driver import _synth_session


def _session(n=120):
    return _synth_session(n_epochs=n, n_sv=12, sigma_code_m=0, sigma_phase_m=0)


@pytest.mark.parametrize("header", [True, False])
@pytest.mark.parametrize("kind", ["km", "dummy", "high", "distant"])
def test_bad_start_is_replaced_from_observations(header, kind):
    obs, orbit, clocks, truth = _session()
    prior = {
        "km": truth / 1000.0,
        "dummy": np.ones(3),
        "high": truth + [0, 0, 100000],
        # Still within the terrestrial height guard.
        "distant": truth + [0, 10000, 0],
    }[kind]
    if header:
        obs.attrs["position"] = prior
    result = rp.ppp_solve(obs, orbit, clocks, initial_position_ecef=None if header else prior)
    assert result["initial_position_source"] == "code"
    assert result["n_epochs"] == len(obs.time)
    assert np.linalg.norm(result["position"] - truth) < 0.01


@pytest.mark.parametrize("value", [1.0, "bad header", [np.nan, 0.0, 1.0], [0]])
def test_unreadable_header_falls_back_but_bad_user_input_fails(value):
    obs, orbit, clocks, _ = _session(10)
    obs.attrs["position"] = value
    assert rp.ppp_solve(obs, orbit, clocks)["initial_position_source"] == "code"
    with pytest.raises(ValueError):
        rp.ppp_solve(obs, orbit, clocks, initial_position_ecef=value)


def test_header_is_preserved_with_a_single_bad_code_or_incomplete_geometry():
    obs, orbit, clocks, truth = _session(8)
    obs["C1C"].values[0, 1] += 299792.458
    fix = rp.ppp_solve(obs, orbit, clocks)
    assert fix["initial_position_source"] == "header"
    assert fix["trace"][0]["code_outliers"] == ["G02"]
    reduced = obs.isel(sv=slice(1, 4))
    reduced["C1C"].values[0, 0] = np.nan
    fix = rp.ppp_solve(reduced, orbit, clocks, initial_position_ecef=truth)
    assert fix["initial_position_source"] == "provided"
    with pytest.raises(ValueError, match="station height"):
        rp.ppp_solve(reduced, orbit, clocks, initial_position_ecef=truth / 1000.0)


def test_ground_guard_is_scoped_to_ground_models():
    obs, orbit, clocks, _ = _synth_session(truth_lla=(40, -3, 26000), n_epochs=10)
    with pytest.raises(ValueError, match="station height"):
        rp.ppp_solve(obs, orbit, clocks)
    result = rp.ppp_solve(obs, orbit, clocks, apply_tropo=False)
    assert result["initial_position_source"] == "header"


@pytest.mark.parametrize("failure", [np.nan, 1e6, 30000])
def test_runaway_final_update_cannot_produce_a_station_solution(monkeypatch, failure):
    from rinexpy.kalman import StaticPPPFilter

    obs, orbit, clocks, _ = _session(1)
    original = StaticPPPFilter.update

    def divergent(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.x[0] += failure

    monkeypatch.setattr(StaticPPPFilter, "update", divergent)
    with pytest.raises(ValueError, match="diverged"):
        rp.ppp_solve(obs, orbit, clocks)
