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


@pytest.mark.parametrize(
    "day, lat, height, elevation, ah, aw, nmf, vmf",
    [
        (
            50,
            35.7,
            30,
            7.5,
            0.001235,
            0.000562,
            (7.199677906063273, 7.430997894517529),
            (7.202635915616782, 7.4351154429766835),
        ),
        (
            235.5,
            -62.5,
            1400,
            16.1,
            0.001228,
            0.000558,
            (3.558478896376034, 3.580688857676269),
            (3.5567545850270044, 3.58244690749546),
        ),
        (
            10.625,
            -85,
            0,
            5,
            0.001246,
            0.000583,
            (10.134252534302234, 10.719284104452896),
            (10.126625950157194, 10.74890933715914),
        ),
        (
            366,
            21.5,
            -300,
            70,
            0.001236,
            0.000566,
            (1.0639991864816016, 1.0640970162373165),
            (1.064003702373009, 1.0640982653528988),
        ),
        (
            182.25,
            5.0,
            800,
            23,
            0.001247,
            0.000575,
            (2.5419248938960672, 2.5511728692477105),
            (2.542335025386566, 2.551247416634239),
        ),
    ],
)
def test_mapping_against_compiled_references(day, lat, height, elevation, ah, aw, nmf, vmf):
    # RTKLIB 71db0ffa tropmapf and https://vmf.geo.tuwien.ac.at/codes/vmf1_ht.f
    # (gfortran -fdefault-real-8 -fdefault-double-8). Day 1 is MJD 44239.
    # The Fortran source rounds pi after 11 decimal places.
    for el in (elevation, np.array([elevation])):
        nm = niell_mapping(el, lat, height, day)
        vm = vmf1(ah, aw, el, lat, height, day)
        np.testing.assert_allclose(np.ravel(nm), nmf, atol=5e-13, rtol=0)
        np.testing.assert_allclose(np.ravel(vm), vmf, atol=3e-11, rtol=0)


@pytest.mark.parametrize("lat", [-84.0, -39.0, 0.0, 17.0, 50.0, 89.0])
def test_native_mapping_matches_numpy_near_horizon(monkeypatch, lat):
    from rinexpy import _native

    if _native.troposphere_mapping is None:
        pytest.skip("native mapping unavailable")
    rng = np.random.default_rng(8240)
    angles = rng.uniform(0.1, 90, (83, 7)).T
    angles[1, :6] = [-13, 0, np.nan, 0.1, 1e-6, 90]
    angles.flags.writeable = False
    for func in (
        lambda el: niell_mapping(el, lat, 1357.6, 138),
        lambda el: vmf1(0.001205, 0.000612, el, lat, 1357.6, 138),
    ):
        for el in (angles, angles[1], angles[1, :0], np.array(23.0), angles[:0]):
            actual = func(el)
            with monkeypatch.context() as patch:
                patch.setattr(_native, "troposphere_mapping", None)
                expected = func(el)
            assert all(m.shape == el.shape for m in actual)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=2e-14)


@pytest.mark.parametrize("n", [0, 1, 12, 20, 21, 33, 2000])
def test_saastamoinen_short_epochs_and_long_tracks(monkeypatch, n):
    from rinexpy import _native

    angles = np.random.default_rng(6543).uniform(3, 90, size=n)[::-1]
    if n > 6:
        angles[:6] = [-5.0, 0, np.nan, 1e-6, 90.0, np.inf]
    angles.flags.writeable = False
    for conditions in ({}, {"pressure_hpa": 928, "temperature_k": 291, "humidity_e_hpa": 6}):
        with np.errstate(all="raise"):
            actual = saastamoinen(angles, 810.5, **conditions)
            with monkeypatch.context() as patch:
                patch.setattr(_native, "saastamoinen_slant", None)
                portable = saastamoinen(angles, 810.5, **conditions)
            scalar = [saastamoinen(e, 810.5, **conditions) for e in angles]
        assert actual.shape == angles.shape
        np.testing.assert_allclose(actual, scalar, rtol=2e-14, atol=1e-12)
        np.testing.assert_allclose(portable, scalar, rtol=2e-14, atol=1e-12)


def test_unaligned_angles_and_time_varying_pressure():
    angles = np.frombuffer(bytearray(161), dtype=float, offset=1)
    angles[:] = np.linspace(5.0, 90.0, len(angles))
    np.testing.assert_allclose(
        saastamoinen(angles, 500), saastamoinen(angles.copy(), 500), rtol=2e-14, atol=1e-12
    )
    pressure = np.linspace(950, 962, len(angles))
    expected = [
        saastamoinen(e, 500, pressure_hpa=p) for e, p in zip(angles, pressure, strict=True)
    ]
    actual = saastamoinen(angles.copy(), 500, pressure_hpa=pressure)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-12)
