"""Single-station differential code bias estimates against known slant TEC."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rinexpy.dcb import BiasIndex
from rinexpy.tec import estimate_receiver_dcb

_CODES = ("C1W", "C2W")
_SV = ["G01", "G02", "G03", "G04"]


def _station(*, n=90, rx=0.75, noise=0, galileo=False):
    sv = [s.replace("G", "E") for s in _SV] if galileo else _SV
    time = np.datetime64("2018-07-19T00:00:18", "ns") + np.arange(n).astype("m8[s]")
    obs = xr.Dataset(coords={"time": time, "sv": sv}, attrs={"time_system": "GPS"})
    delay = xr.DataArray([1.8, -0.4, 2.2, 0.1], dims="sv", coords={"sv": sv}, attrs={"units": "m"})
    reference = xr.DataArray(
        20.0 + np.arange(n)[:, None] / 50 + np.arange(4),
        dims=("time", "sv"),
        coords=obs.coords,
        attrs={"units": "TECU"},
    )
    common = 20_000_000 + np.arange(n)[:, None] * 150 + 3500 * np.arange(4)
    codes = ("C1X", "C5X") if galileo else _CODES
    first = common + (40.3 / 1575.42e6**2) * reference.values * 1e16
    second = common + (40.3 / (1176.45e6 if galileo else 1227.6e6) ** 2) * reference.values * 1e16
    obs[codes[0]] = (("time", "sv"), first + delay.values + rx + noise)
    obs[codes[1]] = (("sv", "time"), second.T)
    return obs, reference, delay


def test_signed_bias_recovered_from_raw_codes_only_and_reversed_order():
    obs, reference, sat = _station(rx=-0.873)
    original = obs.copy(deep=True)
    fit = estimate_receiver_dcb(obs, reference.T, codes=_CODES, satellite_dcb_m=sat)
    xr.testing.assert_identical(obs, original)
    assert fit.receiver_dcb_m.item() == pytest.approx(-0.873, abs=1e-8)
    assert fit.receiver_dcb_ns.item() == pytest.approx(-0.873 / 0.299792458, abs=1e-8)
    assert fit.receiver_dcb_ns.attrs["units"] == "ns"
    np.testing.assert_allclose(fit.receiver_by_sv_m, -0.873, rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.residual_std_m, 0, atol=1e-8)
    np.testing.assert_array_equal(fit.n_samples, 90)
    assert fit.eligible.all()
    reverse = estimate_receiver_dcb(obs, reference, codes=_CODES[::-1], satellite_dcb_m=-sat)
    np.testing.assert_allclose(reverse.receiver_by_sv_m, -fit.receiver_by_sv_m)


def test_equal_weight_per_qualifying_satellite_with_independent_scatter():
    noise = np.zeros((6, 4))
    noise[:, 0] = [-0.4, -0.2, 0, 0, 0.2, 0.4]
    obs, reference, sat = _station(n=6, rx=[1, 3, 13, -99], noise=noise)
    reference.values[:2, 1] = np.nan
    obs.C1W.values[3, 1] = 0
    obs.C2W.values[2, :4] = -1
    sat.values[3] = np.nan
    fit = estimate_receiver_dcb(
        obs, reference, codes=_CODES, satellite_dcb_m=sat, min_samples=3, min_satellites=2
    )
    np.testing.assert_array_equal(fit.n_samples, [6, 3, 2, 0])
    np.testing.assert_array_equal(fit.eligible, [True, True, False, False])
    np.testing.assert_allclose(fit.receiver_by_sv_m, [1, 3, 13, np.nan], atol=1e-8)
    np.testing.assert_allclose(
        fit.residual_std_m, [np.std(noise[:, 0], ddof=1), 0, 0, np.nan], atol=1e-8
    )
    assert fit.satellite_scatter_m.item() == pytest.approx(np.sqrt(2))
    assert fit.receiver_dcb_m.item() == pytest.approx(2)
    too_few = estimate_receiver_dcb(
        obs, reference, codes=_CODES, satellite_dcb_m=sat, min_samples=3
    )
    assert np.isnan(too_few.receiver_dcb_m)
    assert np.isnan(too_few.receiver_dcb_ns)


def test_receiver_estimate_ignores_known_station_rows_and_mismatched_satellite_codes():
    obs, reference, sat = _station()
    rows = [
        {
            "prn": sv,
            "value": val / 0.299792458,
            "unit": "ns",
            "obs1": "C1W",
            "obs2": "C2W",
            "time_system": "UTC",
            "start": "2018-07-19T00:00:10",
            "end": "2018-07-19T00:01:10",
        }
        for sv, val in zip(_SV, sat.values, strict=True)
    ]
    rows[-1]["obs1"] = "C1C"
    rows.append({**rows[0], "prn": "G", "station": "SITE", "value": -30})
    obs.attrs["marker_name"] = "SITE"
    fit = estimate_receiver_dcb(obs, reference, codes=_CODES, biases=BiasIndex(rows))
    np.testing.assert_array_equal(fit.n_samples, [61, 61, 61, 0])
    assert fit.receiver_dcb_m.item() == pytest.approx(0.75)
    assert fit.attrs["marker_name"] == "SITE"
    assert np.isnan(fit.receiver_by_sv_m.sel(sv="G04"))


def test_other_constellations_and_time_dependent_satellite_delays():
    obs, reference, sat = _station(galileo=True, rx=1.25)
    drift = np.arange(obs.sizes["time"])[:, None] / 100
    obs.C1X.values[:] += drift
    varying = xr.ones_like(reference) * sat + drift
    varying.attrs["units"] = "m"
    fit = estimate_receiver_dcb(obs, reference, codes=("C1X", "C5X"), satellite_dcb_m=varying.T)
    assert fit.receiver_dcb_m.item() == pytest.approx(1.25)
    assert fit.attrs["system"] == "E"
    assert fit.attrs["f2_hz"] == 1176.45e6


def test_no_data_or_single_observation_scatter():
    obs, reference, sat = _station(n=1)
    fit = estimate_receiver_dcb(obs, reference, codes=_CODES, satellite_dcb_m=sat, min_samples=1)
    assert np.isnan(fit.residual_std_m).all()
    assert fit.receiver_dcb_m.item() == pytest.approx(0.75)
    blank = estimate_receiver_dcb(obs, reference, codes=_CODES, biases=[])
    assert np.isnan(blank.receiver_dcb_m)
    assert np.isnan(blank.satellite_scatter_m)
    assert not blank.eligible.any()
    assert not blank.n_samples.any()


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        (["G01", "G02", "R03", "G04"], "single constellation"),
        (["R01", "R02", "R03", "R04"], "fixed frequencies"),
        (["G01", "G02", "G03", "G03"], "unique"),
        (["G", "G02", "G03", "G04"], "PRNs"),
    ],
)
def test_invalid_constellation_combinations(labels, reason):
    obs, reference, _ = _station()
    with pytest.raises(ValueError, match=reason):
        estimate_receiver_dcb(obs.assign_coords(sv=labels), reference, codes=_CODES, biases=[])


def test_alignment_and_preapplied_bias_checks():
    obs, reference, sat = _station()
    with pytest.raises(ValueError, match="exactly one"):
        estimate_receiver_dcb(obs, reference, codes=_CODES)
    with pytest.raises(ValueError, match="exactly one"):
        estimate_receiver_dcb(obs, reference, codes=_CODES, satellite_dcb_m=sat, biases=[])
    for invalid in (0, True, -5, 1.5):
        with pytest.raises(ValueError, match="min_satellites"):
            estimate_receiver_dcb(obs, reference, codes=_CODES, biases=[], min_satellites=invalid)
    for bad in (
        reference.values,
        reference.isel(sv=slice(None, None, -1)),
        reference.isel(time=slice(None, None, -1)),
        reference.isel(time=0),
        reference.assign_attrs(units="m"),
        reference + np.inf,
    ):
        with pytest.raises(ValueError, match="reference_stec"):
            estimate_receiver_dcb(obs, bad, codes=_CODES, satellite_dcb_m=sat)
    with pytest.raises(ValueError, match="satellite_dcb_m"):
        estimate_receiver_dcb(
            obs, reference, codes=_CODES, satellite_dcb_m=sat.assign_attrs(units="ns")
        )
    obs.attrs["dcbs_applied"] = "G CORRECTED         previous product"
    with pytest.raises(ValueError, match="DCBS APPLIED"):
        estimate_receiver_dcb(obs, reference, codes=_CODES, satellite_dcb_m=sat)
