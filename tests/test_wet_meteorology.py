"""Zenith wet delay from surface humidity and weighted temperature."""

from __future__ import annotations

import numpy as np
import pytest

from rinexpy.gpt2w import askne_nordius_zwd


def test_askne_nordius_reference():
    # Compiled TU Wien asknewet.f, example 1 followed by four additional profiles.
    e = [10.9621, 3.5, 16.7, 30.5, 0.0]
    tm = [273.872, 230.0, 281.4, 292.0, 273.15]
    decrease = [2.8071, 0.5, 2.8, 4.5, 1.0]
    expected = [
        0.11759495752884513,
        0.11325599699569747,
        0.17473784490821093,
        0.21258441672900674,
        0.0,
    ]
    zwd = askne_nordius_zwd(e, tm, decrease)
    np.testing.assert_allclose(zwd, expected, atol=1e-16, rtol=1e-14)
    scalar = askne_nordius_zwd(e[0], tm[0], decrease[0])
    assert type(scalar) is float
    assert scalar == pytest.approx(expected[0], abs=1e-16)


def test_askne_nordius_broadcasts_and_masks_invalid_samples():
    e = np.ma.array([[10], [20], [30], [-1]], mask=[[0], [0], [1], [0]])
    tm = np.array([275, 0, np.inf, 275])
    decrease = [1, 2, 3, -1]
    zwd = askne_nordius_zwd(e, tm, decrease)
    assert zwd.shape == (4, 4)
    assert zwd[1, 0] == pytest.approx(2 * zwd[0, 0])
    assert np.isnan(zwd[:, 1:]).all()
    assert np.isnan(zwd[2:, :]).all()
    assert np.isnan(askne_nordius_zwd(np.nan, 275, 2))
    assert np.isnan(askne_nordius_zwd(10, 275, -1))
    assert np.isfinite(askne_nordius_zwd(10, 275, -0.5))
