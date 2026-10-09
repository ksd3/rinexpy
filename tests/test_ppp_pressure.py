"""Use measured weather-station pressure for GNSS zenith delay retrievals."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy._pressure import station_pressure

from .test_met import _fields, _header
from .test_ppp_driver import _synth_session
from .test_ppp_meteorology import _grid, _wet_session


def test_measured_pressure_recovers_column_through_short_outage():
    pressure = 990 + 0.05 * np.arange(180)
    obs, orbit, clocks, truth = _wet_session(0.267, pressure_hpa=pressure)
    obs.attrs.update(marker_name="SITE00XYZ", marker_number="00001M001")
    # One-minute MET versus 30-second observations. Failed barometers in
    # archival files sometimes report zero pressure until the next sample.
    text = _header(3.05, ["PR"])
    for minute in range(91):
        hour, m = divmod(minute, 60)
        value = 0 if minute == 20 else 990 + 0.1 * minute
        text += f" 2024 01 01 {hour:02d} {m:02d} 00" + _fields(value) + "\n"
    met = rp.load_met(StringIO(text))
    result = rp.ppp_solve(
        obs,
        orbit,
        clocks,
        gpt2w_grid=_grid(),
        pressure_hpa=met,
        estimate_zwd=True,
        sigma_zwd_rate_m_per_sqrt_hr=0.0,
        sigma_code=0.05,
        sigma_phase=0.001,
    )
    trace = result["trace"]
    np.testing.assert_allclose([r["pressure_hpa"] for r in trace], pressure, atol=1e-10, rtol=0)
    assert result["pressure_hpa"] == trace[-1]["pressure_hpa"]
    assert result["zwd_m"] == pytest.approx(0.267, abs=0.0001)
    assert result["pwv_mm"] == pytest.approx(41.465, abs=0.02)
    np.testing.assert_allclose(result["position"], truth, rtol=0, atol=0.0003)


def _series(times, values):
    return xr.DataArray(values, dims="time", coords={"time": times}, attrs={"units": "mbar"})


def test_observed_pressure_without_grid_and_explicit_utc():
    obs, orbit, clocks, _ = _synth_session(n_epochs=10)
    times = rp.gpst_to_utc(obs.time.values)
    series = _series(times[:5], [992.5] * 5)
    series.attrs["time_system"] = "UTC"
    options = {"estimate_zwd": True, "max_epochs": 5}
    station = rp.ppp_solve(obs, orbit, clocks, pressure_hpa=series, max_pressure_gap=0, **options)
    fixed = rp.ppp_solve(obs, orbit, clocks, pressure_hpa=992.5, **options)
    assert station["position"] == fixed["position"]
    assert station["zwd_m"] == fixed["zwd_m"]
    assert station["pressure_hpa"] == 992.5 and "pwv_mm" not in station
    with pytest.raises(ValueError, match="cover"):
        rp.ppp_solve(obs, orbit, clocks, pressure_hpa=series, estimate_zwd=True)


def test_bounded_pressure_alignment():
    times = np.datetime64("2024-01-01", "ns") + np.arange(5) * np.timedelta64(30, "s")
    series = _series(times, [0, 901, np.nan, 903, -9999.9])
    numbers = station_pressure(series, {}, times, None)
    np.testing.assert_array_equal(numbers, [901, 901, 902, 903, 903])
    with pytest.raises(ValueError, match="max_pressure_gap"):
        station_pressure(series, {}, times, 30)
    with pytest.raises(ValueError, match="cover"):
        station_pressure(series, {}, times, 0)
    np.testing.assert_array_equal(station_pressure(series, {}, times[[1, 3]], 0), [901, 903])
    with pytest.raises(ValueError, match="cover"):
        station_pressure(series, {}, times + np.timedelta64(1, "s"), 500)
    # Natural cadence is 30 s. Do not interpolate a 1-hour outage by default.
    hours = np.array([0, 0, 1, 1, 1], dtype="timedelta64[h]")
    sparse = _series(times + hours, [990] * 5)
    with pytest.raises(ValueError, match="max_pressure_gap"):
        station_pressure(sparse, {}, times, None)


def test_reject_wrong_pressure_station_scale_and_units():
    times = np.array(["2018-07-19", "2018-07-20"], dtype="datetime64[ns]")
    series = _series(times, [900.0, 901.0])
    met = xr.Dataset({"PR": series}, attrs={"marker_name": "IISC", "time_system": "GPS"})
    with pytest.raises(ValueError, match="marker_name"):
        station_pressure(met, {"marker_name": "WTZR"}, times, None)
    met.attrs["marker_number"] = "22306M002"
    with pytest.raises(ValueError, match="marker_number"):
        station_pressure(met, {"marker_number": "22306M001"}, times, None)
    series.attrs["time_system"] = "GAL"
    with pytest.raises(ValueError, match="GPS time"):
        station_pressure(series, {}, times, None)
    series.attrs["time_system"] = "GPS"
    series.time.attrs["time_system"] = "UTC"
    with pytest.raises(ValueError, match="conflicting"):
        station_pressure(series, {}, times, None)
    series.attrs["units"] = "Pa"
    with pytest.raises(ValueError, match="hPa"):
        station_pressure(series, {}, times, None)


def test_missing_malformed_and_contradictory_pressure_arguments():
    obs, orbit, clocks, _ = _synth_session(n_epochs=4)
    times = obs.time.values
    met = _series(times, [900] * 4)
    for source, reason in [
        (0, "station pressure"),
        (101325.0, "hPa"),
        (np.nan, "station pressure"),
        (True, "station pressure"),
        (_series(times, [True] * 4), "numeric"),
        (_series(np.array(["1700", "2000"], dtype="datetime64[ns]"), [900] * 2), "time span"),
        (xr.Dataset(), "PR"),
        (xr.DataArray([900, 901]), "time series"),
        (_series(np.arange(4), [900] * 4), "datetime64"),
        (_series(times[::-1], [900] * 4), "increasing"),
        (_series(times[[0, 0]], [900] * 2), "increasing"),
        (_series(times, [0, -999.9, np.nan, np.inf]), "no valid"),
    ]:
        with pytest.raises(ValueError, match=reason):
            station_pressure(source, {}, times, None)
    for invalid in [-1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="max_pressure_gap"):
            station_pressure(met, {}, times, invalid)
    with pytest.raises(ValueError, match="estimate_zwd"):
        rp.ppp_solve(obs, orbit, clocks, pressure_hpa=met)
    with pytest.raises(ValueError, match="pressure_hpa"):
        rp.ppp_solve(obs, orbit, clocks, estimate_zwd=True, max_pressure_gap=60)
