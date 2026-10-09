"""Offline checks for the TU Wien comparison in check_ppp_network."""

from __future__ import annotations

import hashlib
import io
import sys

import numpy as np
import pytest
from benchmarks import check_ppp_network, igs_2018
from benchmarks.vmf3_2018 import WaterCheck, zenith_delays


def test_unavailable_met_station_is_rejected_before_download(monkeypatch, capsys):
    args = ["replay", "--download", "--site", "ABMF", "--met-pressure"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(check_ppp_network, "product", lambda *_: pytest.fail("unexpected fetch"))
    with pytest.raises(SystemExit):
        check_ppp_network.main()
    assert "--met-pressure requires a station with MET data" in capsys.readouterr().err


def test_vmf_files_are_verified_and_opt_in(tmp_path, monkeypatch):
    fetched = []
    content = b"vmf3"

    def read(url, timeout):
        fetched.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(igs_2018, "urlopen", read)
    for day in igs_2018.DAYS:
        name = f"2018{day}.vmf3_g"
        with pytest.raises(FileNotFoundError):
            igs_2018.product(tmp_path, name, False)
        with pytest.raises(ValueError, match="checksum"):
            igs_2018.product(tmp_path, name, True)
        assert not (tmp_path / name).exists()
        assert fetched[-1] == (
            "https://vmf.geo.tuwien.ac.at/trop_products/GNSS/VMF3/VMF3_OP/daily/2018/" + name
        )
        monkeypatch.setitem(igs_2018._FILES, name, hashlib.sha256(content).hexdigest())
        assert igs_2018.product(tmp_path, name, True).read_bytes() == content
    assert len(fetched) == 2 * len(igs_2018.DAYS)


def test_wet_reference_epochs_and_interpolation(tmp_path, capsys):
    path = tmp_path / "2018200.vmf3_g"
    path.write_text(
        "STN1 58318.00 0.0012 0.0005 2.2 0.10 980 12 11\n"
        "STN1 58318.25 0.0012 0.0005 2.2 0.11 980 12 11\n"
        "STN2 58318.25 0.0012 0.0005 2.2 0.13 980 12 11\n"
        "STN1 58318.50 0.0012 0.0005 2.2 0.15 980 12 11\n"
        "STN1 58318.75 0.0012 0.0005 2.2 0.17 980 12 11\n"
    )
    reference = zenith_delays(path)
    assert len(reference["STN1"]) == 3
    six = np.datetime64("2018-07-19T06:00:18")
    assert reference["STN2"] == [(six, 2.2, 0.13)]

    def row(epoch, zwd):
        return {
            "epoch": np.datetime64("2018-07-19T" + epoch),
            "zhd_m": 2.201,
            "zwd_m": zwd,
            "weighted_mean_temperature_k": 275.0,
            "pwv_mm": zwd * 150,
        }

    trace = [
        row("05:59:30", np.nan),
        row("06:00:00", 0.10),
        row("06:00:30", 0.12),
        row("12:00:18", 0.14),
        row("18:02:00", 0.16),
    ]
    water = WaterCheck()
    water.compare(trace, reference["STN1"])
    assert water.expected == 3 and water.invalid == 1
    assert len(water.pairs) == 2
    assert water.delays[0] == pytest.approx((1.0, 2.0))
    assert water.delays[1] == pytest.approx((1.0, -10.0))
    assert [p[0] for p in water.pairs] == pytest.approx([16.8, 21.0])
    water.report()
    report = capsys.readouterr().out
    assert "2/3 epochs" in report
    assert "hydrostatic delay difference in mm  1.000" in report
    assert "total delay difference in mm  6.000" in report


def test_no_extrapolation_or_invalid_water_replacement():
    water = WaterCheck()
    t = np.datetime64("2018-07-19T18:00:18")
    step = np.timedelta64(30, "s")
    trace = [
        {
            "epoch": t,
            "zhd_m": 2.2,
            "zwd_m": -0.1,
            "weighted_mean_temperature_k": 273.0,
            "pwv_mm": np.nan,
        }
    ]
    water.compare(trace, [(t - step, 2.2, 0.1), (t, 2.2, 0.1), (t + step, 2.2, 0.1)])
    assert water.delays == [(0.0, -200.0)]
    assert not water.pairs and water.invalid == 1
