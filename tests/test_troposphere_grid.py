"""Fixed-station atmospheric mapping from scalar and batched elevations."""

import numpy as np
import pytest

from rinexpy.geodesy import niell_mapping, saastamoinen, vmf1


@pytest.mark.parametrize(
    ("elevation", "latitude", "height", "day", "expected"),
    [
        (
            7.5,
            44.5,
            935,
            55,
            (
                7.214005967195344,
                7.427792417475594,
                7.211873363614663,
                7.424201752224744,
                15.2441910470397,
            ),
        ),
        (
            23,
            -53.5,
            -30,
            221,
            (
                2.542674850165527,
                2.5510349675927566,
                2.542279414850699,
                2.5510380298237503,
                6.115023426213399,
            ),
        ),
        (
            61,
            -82,
            1700,
            320,
            (
                1.1429447059803128,
                1.1431385071690632,
                1.142940212192227,
                1.143147614288444,
                2.195354563217456,
            ),
        ),
    ],
)
def test_compatibility_with_scalar_mapping(elevation, latitude, height, day, expected):
    # Reference values from the original independent scalar implementations.
    nm = niell_mapping(elevation, latitude, height, day)
    vm = vmf1(0.00123, 0.00059, elevation, latitude, height, day)
    delay = saastamoinen(elevation, height)
    np.testing.assert_allclose((*nm, *vm, delay), expected, rtol=0, atol=1e-12)
    assert all(type(v) is float for v in (*nm, *vm, delay))


def test_arrays_match_scalar_mapping_on_strided_views():
    rng = np.random.default_rng(6)
    el = rng.uniform(3.0, 90.0, (19, 12))[:, ::2]
    el[0, :4] = [0.0, -3, np.nan, 90.0]
    old = el.copy()
    weather = {"pressure_hpa": 943.5, "temperature_k": 301.4, "humidity_e_hpa": 15.6}
    for func in (
        lambda x: niell_mapping(x, -25.7, 87.5, 38),
        lambda x: vmf1(0.0012, 0.0005, x, -25.7, 87.5, 38),
        lambda x: (saastamoinen(x, 87.5, **weather),),
    ):
        with np.errstate(all="raise"):
            values = func(el)
        expected = np.asarray([func(float(t)) for t in el.ravel()]).T
        for col, ref in zip(values, expected, strict=True):
            assert col.shape == el.shape
            assert np.isinf(col[0, :2]).all()
            assert np.isnan(col[0, 2])
            np.testing.assert_allclose(col.ravel(), ref, atol=1e-12, rtol=0)
        assert func(el[:0])[0].shape == (0, 6)
    np.testing.assert_array_equal(old, el)
