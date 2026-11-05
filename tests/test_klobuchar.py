"""Klobuchar L1 delays checked against an independent implementation."""

import math

import numpy as np
import pytest

from rinexpy.geodesy import klobuchar

# IGS mixed navigation, day 200 of 2018. Expected delays in metres from
# RTKLIB explorer c89aadd88, ionmodel(), week 2010. The last column uses
# a deliberately short period to exercise the 72000 s clamp.
_ALPHA = (4.6566e-9, 1.4901e-8, -5.9605e-8, -1.1921e-7)
_BETA = (7.9872e4, 8.1920e4, -6.5536e4, -4.5875e5)
_SHORT = ((1e-8, -3e-8, 2e-8, 6e-8), (51000, -19000, -25000, 80000))
_REFERENCE = [
    (45, 0, 0, 1, 50400, 4.958429013574211, 9.592579669066149),
    (-44, 123, 89, 55, 0, 1.7701295606895873, 1.7701295606895873),
    (82, -145, 0, 90, 86399.5, 1.49960984170928, 3.1692813475262644),
    (-89, 165, 0, 89, 5000, 1.5000403255844987, 7.305400523788685),
    (3, 173, 233, 5, 3600, 6.909704600705644, 13.03541405464092),
    (-5, 179, 222, 4, 12000.252, 6.603096633741545, 17.289078685687453),
    (20, -84, 112, 26, 78800, 5.119286717977163, 5.153877620601647),
    (11, 0, 199, 33, 61912.5, 4.296742348659525, 4.811790869198818),
]


@pytest.mark.parametrize(("lat", "lon", "az", "el", "sow", "expected", "short"), _REFERENCE)
def test_scalar_against_rtklib(lat, lon, az, el, sow, expected, short):
    delay = klobuchar(_ALPHA, _BETA, (lat, lon, 0), az, el, sow)
    assert isinstance(delay, float)
    assert delay == pytest.approx(expected, abs=2e-13)
    assert klobuchar(*_SHORT, (lat, lon, 0), az, el, sow) == pytest.approx(short, abs=2e-13)
    # No discontinuity crossing the dateline or wrapping GPS time.
    assert klobuchar(_ALPHA, _BETA, (lat, lon - 360, 50), az, el, sow + 604800) == pytest.approx(
        expected, abs=2e-13
    )


def test_floor_and_horizon():
    for alpha in [(0.0,) * 4, (-1.0, 0, 0, 0)]:
        delay = klobuchar(alpha, (0.0,) * 4, (20, 0, np.nan), 123, 0, 50400)
        assert delay == pytest.approx(5e-9 * 299792458.0 * (1 + 16 * 0.53**3), abs=1e-14)


@pytest.mark.parametrize(
    ("index", "value"),
    [(0, 91), (0, np.nan), (1, np.inf), (2, np.nan), (3, -19.8), (3, 90.1), (4, np.nan)],
)
def test_missing_or_unphysical_geometry(index, value):
    args = [41.0, 0.0, 15.0, 45.0, 38000]
    args[index] = value
    with np.errstate(all="raise"):
        assert math.isnan(klobuchar(_ALPHA, _BETA, (*args[:2], 100), *args[2:]))


@pytest.mark.parametrize("bad", [(), (1, 2, 3), (1, 2, 3, 4, 5), (np.nan, 0, 0, 0)])
def test_invalid_coefficients_do_not_masquerade_as_night(bad):
    for alpha, beta in ((bad, _BETA), (_ALPHA, bad)):
        with pytest.raises(ValueError, match="Klobuchar coefficients"):
            klobuchar(alpha, beta, (1, 0, 20), 2, 85, 0)
