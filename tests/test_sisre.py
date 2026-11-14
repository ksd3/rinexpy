"""Checks for Montenbruck and Steigenberger (2025), Equation (4)."""

import numpy as np
import pytest
import xarray as xr

from rinexpy.orbit_comparison import compare_orbits, sisre, sisre_weights

from .test_orbit_comparison import _C, _pair


def test_sisre_epoch_datum_radial_cancellation_and_weight_placement():
    reference, candidate = _pair(epochs=(0, 300), labels=("G01", "G02"))
    reference["clock"] = (("time", "sv"), np.zeros((2, 2)), {"units": "us"})
    # Clock differences in metres before centering are [6,2] and [16,12].
    # After removing the datum both epochs have +2 and -2 metres.
    candidate["clock"] = (("time", "sv"), np.array([[6, 2], [16, 12]]) * 1e9 / _C, {"units": "ns"})
    raw = compare_orbits(reference, candidate)
    adjusted = compare_orbits(reference, candidate, align_clock="constellation")
    metric = sisre(raw, weights="gps_2deg")
    xr.testing.assert_identical(metric, sisre(adjusted, weights="gps_2deg"))
    assert metric.attrs["clock_alignment"] == "constellation"
    assert metric.sisre.attrs["units"] == metric.orbit_only.attrs["units"] == "m"
    # The analytic reference orbit has R=2, A=-3, C=4 m. The first
    # satellite's clock cancels the radial difference exactly.
    np.testing.assert_allclose(metric.orbit_only, np.hypot(0.980 * 2, 0.141 * 5), atol=1e-8)
    np.testing.assert_allclose(metric.sisre.sel(sv="G01"), 0.141 * 5, atol=1e-8)
    np.testing.assert_allclose(
        metric.sisre.sel(sv="G02"), np.hypot(0.980 * 4, 0.141 * 5), atol=1e-8
    )
    np.testing.assert_array_equal(metric.w1, [0.980, 0.980])
    np.testing.assert_array_equal(metric.w2, [0.141, 0.141])
    # Applying the statistic only to G01 retains the full two-clock datum.
    subset = sisre(raw.sel(sv=["G01"]), weights="gps_2deg")
    xr.testing.assert_identical(subset, metric.sel(sv=["G01"]))


def test_clock_and_orbit_gaps_remain_independent():
    reference, candidate = _pair(epochs=(0, 300), labels=("G01", "G02"))
    reference["clock"] = (("time", "sv"), [[0, 0], [0, 0]], {"units": "s"})
    candidate["clock"] = (("time", "sv"), [[0, np.nan], [0, 0]], {"units": "s"})
    candidate.position.values[1, 1, 2] = np.nan
    metric = sisre(compare_orbits(reference, candidate), weights="gps_2deg")
    np.testing.assert_array_equal(metric.sisre.isnull(), [[True, True], [False, True]])
    np.testing.assert_array_equal(metric.orbit_only.isnull(), [[False, False], [False, True]])
    single = sisre(compare_orbits(*_pair()), weights="gps_2deg")
    assert single.orbit_only.notnull().all()
    assert single.sisre.isnull().all()


def test_mixed_products_require_explicit_constellation_weights():
    differences = compare_orbits(*_pair(epochs=(0,), labels=("G01", "E02", "E01")))
    with pytest.raises(ValueError, match="GPS satellites only"):
        sisre(differences, weights="gps_2deg")
    with pytest.raises(ValueError, match="each compared constellation"):
        sisre(differences, weights={"G": (0.980, 0.141)})
    # Illustrative values to verify mapping, not constellation models.
    weights = {"G": (0.8, 0.11), "E": (0.9, 0.12)}
    metric = sisre(differences, weights=weights)
    np.testing.assert_array_equal(metric.sv, ["E01", "E02", "G01"])
    np.testing.assert_array_equal(metric.w1, [0.9, 0.9, 0.8])
    np.testing.assert_array_equal(metric.w2, [0.12, 0.12, 0.11])
    np.testing.assert_allclose(metric.orbit_only.sel(sv="E01"), np.hypot(0.9 * 2, 0.12 * 5))


@pytest.mark.parametrize("pair", [(np.nan, 0.1), (0.1, np.inf), (1.1, 0.2), (-1, 0.4), (0.5,)])
def test_sisre_rejects_invalid_weights(pair):
    with pytest.raises(ValueError, match="two finite"):
        sisre(compare_orbits(*_pair()), weights={"G": pair})


def test_sisre_rejects_unlabeled_values():
    with pytest.raises(ValueError, match="compare_orbits"):
        sisre(_pair()[0], weights="gps_2deg")
    differences = compare_orbits(*_pair())
    differences.radial.attrs["units"] = "km"
    with pytest.raises(ValueError, match="radial in metres"):
        sisre(differences, weights="gps_2deg")


def test_analytical_weights_match_independent_surface_projection_quadrature():
    # Numerical integration at actual ground locations, using Cartesian
    # line-of-sight vectors rather than integrating the production expression.
    nodes, weights = np.polynomial.legendre.leggauss(96)
    azimuth = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for radius, mask, earth in (
        (6_771_000, 0, 6_371_000),
        (6_771_000, 10, 6_371_000),
        (25_508_000, 5, 6_378_137),
        (26_559_800, 2, 6_371_000),
        (29_600_000, 5, 6_371_000),
        (42_164_000, 0, 6_371_000),
        (42_164_000, 85, 6_371_000),
    ):
        e = np.deg2rad(mask)
        cutoff = np.arccos(earth / radius * np.cos(e)) - e
        # The surface area element in polar coordinates is sin(theta) dtheta dphi.
        theta = (nodes + 1) * cutoff / 2
        area = np.sin(theta) * weights
        area /= np.sum(area)
        transverse = earth * np.sin(theta[:, None])
        sites = np.stack(
            np.broadcast_arrays(
                earth * np.cos(theta[:, None]),
                transverse * np.cos(azimuth),
                transverse * np.sin(azimuth),
            ),
            axis=-1,
        )
        los = [radius, 0, 0] - sites
        los /= np.linalg.norm(los, axis=-1, keepdims=True)
        expected = np.sqrt(area @ (los**2).mean(axis=1))
        w1, w2 = sisre_weights(radius, elevation_deg=mask, earth_radius_m=earth)
        np.testing.assert_allclose([w1, w2, w2], expected, rtol=2e-12)
        assert w1**2 + 2 * w2**2 == pytest.approx(1, abs=1e-15)


def test_geometry_recovers_gps_weights_without_preset_or_rounding():
    gps = sisre_weights(26_559_800, elevation_deg=2)
    assert tuple(round(w, 3) for w in gps) == (0.980, 0.141)
    np.testing.assert_allclose(gps, [0.9797818675176493, 0.14146994748643152], rtol=1e-14)
    near_zenith = sisre_weights(26_559_800, elevation_deg=89.999999)
    assert near_zenith[0] == pytest.approx(1)
    assert 0 < near_zenith[1] < 1e-8
    comparison = compare_orbits(*_pair())
    numerical = sisre(comparison, weights={"G": gps})
    assert numerical.w2.item() == gps[1]
    assert numerical.w2.item() != sisre(comparison, weights="gps_2deg").w2.item()


@pytest.mark.parametrize(
    ("orbit", "earth", "mask"),
    [
        (100, 100, 5),
        (90, 100, 0),
        (np.inf, 100, 10),
        (np.nan, 100, 10),
        (10, 0, 5),
        (10, np.nan, 5),
        (100, 10, -1),
        (100, 10, 90),
        (100, 10, np.nan),
    ],
)
def test_invalid_spherical_geometry(orbit, earth, mask):
    with pytest.raises(ValueError):
        sisre_weights(orbit, earth_radius_m=earth, elevation_deg=mask)
