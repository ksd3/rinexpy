"""Atmospheric bounds for single-point fixes with low satellites."""

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import spp
from rinexpy.geodesy import lla_to_ecef, saastamoinen


def _geometry(monkeypatch, *, height=0, count=9):
    # At the equator and Greenwich X is Up, Y East and Z North.
    receiver = np.array(lla_to_ecef(0, 0, height))
    az = np.radians([270, 100, 330, 180, 305, 215, 95, 133, 15])[:count]
    el = np.radians([0.05, 2.9, 3.1, 7.5, 19, 30, 45, 65, 75])[:count]
    satellites = receiver + 20e6 * np.column_stack(
        (np.sin(el), np.cos(el) * np.sin(az), np.cos(el) * np.cos(az))
    )
    data = xr.Dataset(
        {
            "position": (("time", "sv", "ECEF"), satellites[None, ...]),
            "corrected_range_m": (("time", "sv"), np.full((1, count), 20e6)),
            "valid": (("time", "sv"), np.ones((1, count), dtype=bool)),
        },
        coords={
            "time": [np.datetime64("2018-07-19T10:00", "ns")],
            "sv": [f"G{i + 1:02d}" for i in range(count)],
            "ECEF": list("XYZ"),
        },
    )
    monkeypatch.setattr(spp, "gps_transmit_states", lambda *a, **kw: data)
    return xr.Dataset(attrs={"position": receiver.tolist()}), xr.Dataset()


def test_unsafe_horizon_mask_uses_recorded_minimum(monkeypatch):
    pair = _geometry(monkeypatch)
    assert saastamoinen(0.05, 0) < -1e6
    low = rp.spp_from_rinex(*pair, elevation_mask_deg=0)
    assert low.status.item() == "ok"
    assert low.attrs["elevation_mask_deg"] == 0
    assert low.attrs["effective_elevation_mask_deg"] == 3
    assert np.linalg.norm(low.position.values[0] - pair[0].attrs["position"]) < 100
    assert low.used.values.tolist() == [[False, False, *([True] * 7)]]
    assert low.equals(rp.spp_from_rinex(*pair, elevation_mask_deg=3))
    default = rp.spp_from_rinex(*pair)
    assert default.attrs["effective_elevation_mask_deg"] == 7
    assert default.n_used.item() == 6
    raw = rp.spp_from_rinex(*pair, elevation_mask_deg=0, apply_tropo=False)
    assert raw.used.values.all()
    assert raw.attrs["effective_elevation_mask_deg"] == 0


def test_aircraft_omits_nonpositive_slant_delay(monkeypatch):
    pair = _geometry(monkeypatch, height=14000)
    assert saastamoinen(3.1, 14000) < 0
    corrected = rp.spp_from_rinex(*pair, elevation_mask_deg=3)
    assert corrected.status.item() == "ok"
    assert corrected.used.values.tolist() == [[False, False, False, *([True] * 6)]]
    raw = rp.spp_from_rinex(*pair, elevation_mask_deg=3, apply_tropo=False)
    assert raw.n_used.item() == 7


def test_too_few_satellites_after_atmospheric_screening(monkeypatch):
    for height, count in [(0, 5), (14000, 6)]:
        pair = _geometry(monkeypatch, height=height, count=count)
        result = rp.spp_from_rinex(*pair, elevation_mask_deg=0)
        assert result.status.item() == "insufficient_satellites"
        assert not result.used.values.any()
        assert np.isnan(result.position.values).all()
        assert np.isfinite(result.elevation_deg.values).all()


@pytest.mark.parametrize(
    ("latitude", "height", "expected"),
    [
        (51.15, 712.0, [32.0576844185, 16.7057661424, 6.9827496885, 3.3889901868, 2.1821591395]),
        (-34.6, 750.5, [32.0334174275, 16.6636477077, 6.9596532360, 3.3772740398, 2.1745540817]),
        (86.8, 1300.0, [29.8129537435, 15.4789180463, 6.4610721194, 3.1350742245, 2.0185789345]),
    ],
)
def test_niell_separate_dry_wet_mapping_against_rtklib(latitude, height, expected):
    # RTKLIB explorer c89aadd88 tropmapf(), GPS week 2010, SOW 388800.
    # Multiply each dry and wet factor by its own standard-atmosphere
    # Saastamoinen zenith component, including latitude-dependent gravity.
    elevation = np.array([3.0, 7.0, 18.0, 40.0, 90.0])
    actual = spp._niell_standard(elevation, latitude, height, 200.5)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


def test_niell_option_records_model_and_obeys_mask(monkeypatch):
    pair = _geometry(monkeypatch)
    classic = rp.spp_from_rinex(*pair, elevation_mask_deg=0)
    assert classic.attrs["tropo_mapping"] == "saastamoinen"
    assert classic.identical(
        rp.spp_from_rinex(*pair, elevation_mask_deg=0, tropo_mapping="saastamoinen")
    )
    niell = rp.spp_from_rinex(*pair, elevation_mask_deg=0, tropo_mapping="niell")
    assert niell.attrs["tropo_mapping"] == "niell"
    assert niell.attrs["effective_elevation_mask_deg"] == 3
    assert niell.status.item() == "ok"
    assert niell.used.equals(classic.used)
    assert np.linalg.norm(classic.position.values - niell.position.values) > 0.1
    raw = rp.spp_from_rinex(*pair, apply_tropo=False)
    assert raw.attrs["tropo_mapping"] == "none"
    with pytest.raises(ValueError, match="apply_tropo"):
        rp.spp_from_rinex(*pair, apply_tropo=False, tropo_mapping="niell")
    with pytest.raises(ValueError, match="tropo_mapping"):
        rp.spp_from_rinex(*pair, tropo_mapping="undefined")
