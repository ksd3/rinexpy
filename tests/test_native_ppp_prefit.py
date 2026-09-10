"""Check the PPP epoch prefit against independent NumPy operations."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.ppp import _prefit, ppp_solve

from .test_ppp_driver import _synth_session

pytestmark = pytest.mark.skipif(_native.ppp_prefit is None, reason="native PPP prefit unavailable")


def _epoch(n, wet=True, tracking=True):
    rng = np.random.default_rng(600 + n)
    station = np.array([4578883.0, 4001303.0, 2129011.0])
    orbit = rng.normal(size=(n, 3)) * 15e6
    target = orbit + rng.normal(size=(n, 3))
    elevation = rng.uniform(-10, 90, size=n)
    clocks = rng.normal(size=n) * 0.0003
    tropo = rng.uniform(2, 16, size=n)
    mapping = rng.uniform(1, 7, size=n) if wet else np.empty(0)
    code = np.linalg.norm(target - station, axis=1) - 299792458 * clocks + tropo + 900
    ambiguities = rng.normal(size=n) * 6000
    phase = code + ambiguities + rng.normal(size=n)
    active = np.ones(n if tracking else 0, dtype=bool)
    starts = np.zeros(2 * n, dtype=bool)[::2]
    # Vary visibility, missing channels and continuity independently.
    starts[::7] = True
    active[1::13] = False
    orbit[2::19] = np.nan
    orbit[3::17] = 0.0
    elevation[4::11] = np.nan
    clocks[5::23] = np.nan
    code[6::31] = np.nan
    phase[7::15] = np.nan
    tropo[8::19] = np.inf
    mapping[8::19] = np.inf
    return [
        station,
        orbit,
        target,
        elevation,
        7.0,
        clocks,
        tropo,
        mapping,
        -0.05,
        code,
        phase,
        ambiguities,
        active,
        starts,
        899.0,
    ]


@pytest.mark.parametrize("n", [0, 1, 2, 9, 32, 59])
@pytest.mark.parametrize(("wet", "tracking"), [(True, True), (False, True), (True, False)])
def test_epoch_bounds_and_measurements(monkeypatch, n, wet, tracking):
    inputs = _epoch(n, wet, tracking)
    originals = [np.copy(v) for v in inputs]
    for v in inputs:
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
    actual = _prefit(*inputs)
    monkeypatch.setattr(_native, "ppp_prefit", None)
    expected = _prefit(*inputs)
    np.testing.assert_array_equal(actual[0][:2], expected[0][:2])
    np.testing.assert_allclose(actual[0][2:], expected[0][2:], atol=3e-8, rtol=0)
    np.testing.assert_allclose(actual[1:], expected[1:], atol=3e-8, rtol=0)
    for value, original in zip(inputs, originals, strict=True):
        np.testing.assert_array_equal(value, original)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13])
def test_requires_aligned_channels(index):
    inputs = _epoch(8)
    inputs[index] = inputs[index][:-1]
    with pytest.raises(ValueError, match="aligned"):
        _native.ppp_prefit(*inputs)


@pytest.mark.parametrize("wet", [True, False])
def test_full_session_decisions_survive_backend_change(monkeypatch, wet):
    obs, orbit, clock, _ = _synth_session(n_epochs=120, n_sv=12, dt_s=1)
    obs["C2W"].values[20, 1] += 5000.0
    obs["L1C"].values[45:, 4] += 2.0
    obs["C1C"].values[60:, :] += 299792.458
    obs["C2W"].values[60:, :] += 299792.458
    obs["L2W"].values[78, :] = np.nan
    native = ppp_solve(obs, orbit, clock, estimate_zwd=wet)
    monkeypatch.setattr(_native, "ppp_prefit", None)
    python = ppp_solve(obs, orbit, clock, estimate_zwd=wet)
    for a, b in zip(native["trace"], python["trace"], strict=True):
        for key in ("n_used", "code_outliers", "phase_outliers", "ambiguity_resets", "clock_reset"):
            assert a[key] == b[key]
        np.testing.assert_allclose(a["position"], b["position"], rtol=0, atol=1e-6)
        assert a["clock_bias_s"] == pytest.approx(b["clock_bias_s"], abs=1e-13)
