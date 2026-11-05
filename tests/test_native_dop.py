"""Check pivoted QR, its rank guard and block shape validation for DOP."""

import numpy as np
import pytest

from rinexpy import _native
from rinexpy.geodesy import _dop_frame, dop

from .test_dop import _RX, _sky

pytestmark = pytest.mark.skipif(_native.dop_qr is None, reason="native DOP unavailable")


@pytest.mark.parametrize("satellites", [3, 4, 5, 16, 32, 67])
@pytest.mark.parametrize("fixed", [True, False])
def test_qr_matches_batched_svd_with_sparse_catalogues(monkeypatch, satellites, fixed):
    rng = np.random.default_rng(82 + satellites)
    rx = _RX if fixed else _RX + rng.normal(size=(101, 3)) * 1e4
    sv = rng.normal(size=(101, satellites * 2, 3))[:, ::2] * 2e7
    sv[::5, 0] = np.nan
    sv[::7, 1] = 0.0
    sv.flags.writeable = False
    raw = _native.dop_qr(sv, np.atleast_2d(rx), _dop_frame(rx).reshape(-1, 3, 3), -np.inf)
    assert raw is not None
    actual = dop(sv, rx, elevation_mask_deg=3.5)
    monkeypatch.setattr(_native, "dop_qr", None)
    direct = dop(sv, rx)
    masked = dop(sv, rx, elevation_mask_deg=3.5)
    np.testing.assert_allclose(raw, np.column_stack(list(direct.values())), rtol=1e-11)
    for key in actual:
        np.testing.assert_allclose(actual[key], masked[key], rtol=1e-11)


def test_qr_defers_ambiguous_rank_to_svd():
    az = np.arange(0, 360, 45)
    el = np.full(8, 30.0)
    weak = el.copy()
    weak[0] += 1e-6
    sv = np.stack((_sky(az, el), _sky(az, weak), _sky()))
    assert _native.dop_qr(sv, _RX[None], _dop_frame(_RX)[None], 0.0) is None
    dilution = dop(sv, _RX)["GDOP"]
    assert np.isnan(dilution[0]) and dilution[1] > 1e7 and 1 < dilution[2] < 2


@pytest.mark.parametrize(
    ("index", "replacement"),
    [
        (0, np.ones((5, 4, 2))),
        (1, np.ones((6, 3))),
        (1, np.ones((1, 4))),
        (2, np.ones((5, 3, 3))),
        (2, np.ones((1, 2, 3))),
        (3, np.nan),
    ],
)
def test_qr_requires_aligned_inputs(index, replacement):
    args = [np.ones((5, 4, 3)), _RX[None], _dop_frame(_RX)[None], 0.0]
    args[index] = replacement
    with pytest.raises(ValueError, match="DOP"):
        _native.dop_qr(*args)
