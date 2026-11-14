"""Offline checks for the public rover and base comparison."""

import numpy as np
import pytest
import xarray as xr
from benchmarks import check_car_track as car


def test_fixed_reference_dates_and_different_sampling_rates(monkeypatch, capsys):
    t, xyz = car._reference(
        "% Test trajectory\n"
        "2018/11/28 23:59:59.000 0 0 1.000 1 18\n"
        "2018/11/28 23:59:59.200 0 0 1.100 2 17\n"
        "2018/11/29 00:00:00.000 0 0 1.200 1 19\n"
    )
    np.testing.assert_allclose(xyz[:, 0], [6378138, 6378138.2], atol=1e-5, rtol=0)
    times = t[0] + np.arange(6) * np.timedelta64(200, "ms")
    rover = xr.Dataset(coords={"time": times})
    base = xr.Dataset(coords={"time": t})
    position = np.full((6, 3), np.nan)
    position[0] = xyz[0] + [0, 0.1, 0]
    position[5] = xyz[1] + [0, 0, -0.3]
    track = xr.Dataset(
        {
            "status": ("time", ["fixed", *(["no_base_epoch"] * 4), "float"]),
            "position": (("time", "axis"), position),
        }
    )
    monkeypatch.setattr(car.rp, "rtk_from_rinex", lambda *a, **kw: track)
    car.compare(rover, base, xr.Dataset(), t, xyz)
    report = capsys.readouterr().out
    assert "2 shared epochs, 2 with a reference fix" in report
    assert "2 0.200 0.290 0.300" in report
    assert "1 0.100 0.100 0.100" in report


def test_empty_and_duplicate_references():
    line = "2018/01/01 00:00:00.0 0 0 0 1\n"
    for text in ("", line + line):
        with pytest.raises(ValueError, match="increasing"):
            car._reference(text)
    assert car._statistics(np.array([np.nan])) == "0 - - -"


def test_velocity_comparison_uses_identical_finite_endpoints(monkeypatch, capsys):
    epochs = np.datetime64("2018-11-28", "ns") + np.arange(5) * np.timedelta64(1, "s")
    rover = xr.Dataset(coords={"time": epochs})
    xyz = np.arange(5)[:, None] * np.array([10, 0, 0])
    track = xr.Dataset({"position": (("time", "ECEF"), xyz)})
    velocity = xr.Dataset(
        {
            "interval_s": ("time", [np.nan, np.nan, 2.0, 2.0, 2.0]),
            "velocity_m_s": (("time", "ECEF"), np.broadcast_to([10.01, 0.0, 0.0], (5, 3))),
        }
    )
    velocity.velocity_m_s.data = velocity.velocity_m_s.values.copy()
    velocity.velocity_m_s.values[:2] = np.nan
    monkeypatch.setattr(car.rp, "spp_from_rinex", lambda *a: track)
    monkeypatch.setattr(car.rp, "tdcp_from_rinex", lambda *a, **kw: velocity)
    # Reference endpoint 1 is absent. The lag-2 intervals ending at 2
    # and 4 remain available.
    car.compare_velocity(rover, xr.Dataset(), np.delete(epochs, 1), np.delete(xyz, 1, axis=0), [2])
    report = capsys.readouterr().out
    assert "2 10.000 10.000 10.000" in report
    assert "2 0.000 0.000 0.000" in report


def test_station_velocity_check_on_small_files():
    from benchmarks.check_tdcp import evaluate

    from .conftest import fixture

    data = car.rp.rinexobs(fixture("14601736.18o"), useindicators=True)
    nav = car.rp.rinexnav(fixture("14601736.18n"), records=True)
    speeds, code, ms = evaluate(data, nav, 1, 1, True)
    assert ms > 0 and speeds.shape == code.shape == (2,)
    assert np.isfinite(speeds).all() and np.isfinite(code).all()
