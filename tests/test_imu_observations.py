"""Align missing observation links without contaminating an INS state."""

import numpy as np
import pytest

from rinexpy.imu import LooseINS15
from rinexpy.imu_tight import TightINS16

from .test_imu_tight import _sv_set


def test_missing_links_preserve_residual_slots():
    sv = _sv_set()
    ranges = np.linalg.norm(sv, axis=1) + np.arange(5)
    sigma = np.linspace(0.5, 1.5, 5)
    sv[3, 1] = np.nan
    ranges[1] = np.nan
    sigma[2] = np.inf
    manual = TightINS16()
    expected = manual.update_pseudoranges(sv[[0, 4]], ranges[[0, 4]], sigma[[0, 4]])
    actual = TightINS16()
    result = actual.update_pseudoranges(sv, ranges, sigma, skip_missing=True)
    assert result["n_obs"] == 2
    np.testing.assert_equal(result["residuals"][[0, 4]], expected["residuals"])
    assert np.isnan(result["residuals"][1:4]).all()
    for name, value in vars(manual).items():
        np.testing.assert_equal(getattr(actual, name), value)


def test_missing_epoch_and_bad_inputs_leave_state_intact():
    ins = TightINS16()
    sv = _sv_set()
    pr = np.linalg.norm(sv, axis=1)
    missing = np.full(5, np.nan)
    with pytest.raises(ValueError, match="skip_missing"):
        ins.update_pseudoranges(sv, missing)
    out = ins.update_pseudoranges(sv, missing, skip_missing=True)
    assert out["n_obs"] == 0 and np.isnan(out["residuals"]).all()
    for sigma in (0.0, -1.0, np.nan, np.ones((5, 1))):
        with pytest.raises(ValueError):
            ins.update_pseudoranges(sv, pr, sigma)
    sv[0] = 0
    with pytest.raises(ValueError, match="positive range"):
        ins.update_pseudoranges(sv, pr)
    for name, value in vars(TightINS16()).items():
        np.testing.assert_equal(getattr(ins, name), value)


def test_scalar_array_sigma_works_after_filtering():
    sv = _sv_set()
    pr = np.linalg.norm(sv, axis=1)
    pr[1:] = np.nan
    out = TightINS16().update_pseudoranges(sv, pr, np.array(1.0), skip_missing=True)
    assert out["n_obs"] == 1 and out["residuals"][0] == 0


@pytest.mark.parametrize("count", [1, 12, 31, 32, 67, 128])
@pytest.mark.parametrize("repeated", [False, True])
def test_orthogonal_reduction_matches_full_joseph_update(count, repeated):
    # A correlated prior exercises all state blocks even though only
    # position and clock columns enter the pseudorange model directly.
    rng = np.random.default_rng(6256)
    initial = rng.normal(size=(16, 16))
    cov = initial @ initial.T * 0.03
    pos = np.array([-2306128.0, -3607977.0, 4706349.0])
    ins = TightINS16(position=pos.copy(), clock_bias_m=2.5, P=cov.copy())
    sv = rng.normal(size=(count, 3))
    sv *= 26e6 / np.linalg.norm(sv, axis=1)[:, None]
    if repeated:
        sv[:] = sv[0]
    distance = np.linalg.norm(sv - pos, axis=1)
    obs = distance + rng.normal(2.5, 1.0, count)
    noise = 1.25 if repeated else np.linspace(0.4, 3.0, count)
    design = np.zeros((count, 16))
    design[:, :3] = (pos - sv) / distance[:, None]
    design[:, -1] = 1
    variance = np.eye(count) * noise**2
    cross = cov @ design.T
    gain = np.linalg.solve(design @ cross + variance, cross.T).T
    residual = obs - (distance + 2.5)
    correction = gain @ residual
    projection = np.eye(16) - gain @ design
    reference = projection @ cov @ projection.T + gain @ variance @ gain.T
    result = ins.update_pseudoranges(sv, obs, noise)
    np.testing.assert_array_equal(result["residuals"], residual)
    np.testing.assert_allclose(ins.P, reference, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(ins.position, pos + correction[:3], rtol=0, atol=1e-9)
    np.testing.assert_allclose(ins.velocity, correction[3:6], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ins.accel_bias, correction[9:12], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ins.gyro_bias, correction[12:15], rtol=0, atol=1e-12)
    assert ins.clock_bias_m == pytest.approx(2.5 + correction[-1], abs=1e-12)
    assert np.linalg.eigvalsh(ins.P)[0] >= -1e-14


@pytest.mark.parametrize(
    "noise",
    [
        np.nan,
        -1,
        [1.0, -0.5, 1.0],
        [np.nan, 1.0, 2.0],
        np.ones((3, 1)),
        np.ones((1, 3)),
        np.triu(np.ones((3, 3))),
        np.diag([1.0, np.inf, 1.0]),
        [[2, 3, 0], [3, 2, 0], [0, 0, 1]],
    ],
)
def test_bad_fix_covariance_leaves_state_intact(noise):
    ins = LooseINS15()
    with pytest.raises(ValueError, match="R_gnss"):
        ins.update_gnss(np.ones(3), noise)
    for name, value in vars(LooseINS15()).items():
        np.testing.assert_equal(getattr(ins, name), value)


@pytest.mark.parametrize("fix", [[1], [0.0, np.nan, 3.0], np.zeros((3, 1)), [1.0, 2.0, np.inf]])
def test_bad_position_fix_leaves_state_intact(fix):
    ins = LooseINS15()
    with pytest.raises(ValueError, match="position_ecef"):
        ins.update_gnss(fix, 1.0)
    np.testing.assert_array_equal(ins.position, np.zeros(3))
    np.testing.assert_array_equal(ins.P, LooseINS15().P)


@pytest.mark.parametrize("noise", [2.5, np.array(0.5), [1, 0, 3], np.ones((3, 3)), np.eye(3)])
def test_direct_position_update_matches_full_joseph_covariance(noise):
    rng = np.random.default_rng(737)
    factor = rng.normal(size=(15, 15))
    prior = factor @ factor.T
    fix = np.array([1.0, 0.2, -0.4])
    ins = LooseINS15(P=prior.copy())
    ins.update_gnss(fix, noise)
    h = np.eye(3, 15)
    r = np.asarray(noise) if np.ndim(noise) == 2 else np.eye(3) * noise
    k = prior @ h.T @ np.linalg.inv(h @ prior @ h.T + r)
    projection = np.eye(15) - k @ h
    expected = projection @ prior @ projection.T + k @ r @ k.T
    np.testing.assert_allclose(ins.P, expected, atol=1e-13)
    np.testing.assert_allclose(ins.position, k[:3] @ fix, atol=1e-13)
    np.testing.assert_allclose(ins.velocity, k[3:6] @ fix, atol=1e-13)
