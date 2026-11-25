"""Align missing observation links without contaminating an INS state."""

import numpy as np
import pytest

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
