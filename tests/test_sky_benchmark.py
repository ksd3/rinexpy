"""Run the GPS coverage workflow offline with known geometry."""

import sys

import numpy as np
import pytest
import xarray as xr
from benchmarks import check_sky_geometry as sky

from .test_dop import _RX, _sky


def test_geometry_coverage_time_weighted_and_strict_cutoff():
    edges = np.array([0, 30, 60, 90, 120, 123])
    values = np.array([np.nan, 6, 6.1, np.inf, 15])
    assert sky.coverage(values, edges, 6) == pytest.approx((3000 / 123, 63))
    assert sky.coverage(values, edges, None) == pytest.approx((6300 / 123, 30))
    assert sky.coverage(np.ones(5), edges, None) == (100, 0)


@pytest.mark.parametrize(
    "args",
    [
        ["--mask", "nan"],
        ["--mask", "91"],
        ["--step", "0"],
        ["--repeat", "0"],
        ["--max-pdop", "inf"],
        ["--site", "ABMF", "--site", "ABMF"],
    ],
)
def test_invalid_request_precedes_download(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["sky", "--download", *args])
    monkeypatch.setattr(sky, "product", lambda *a: pytest.fail("unexpected file access"))
    with pytest.raises(SystemExit) as info:
        sky.main()
    assert info.value.code == 2


@pytest.mark.parametrize("limit, report", [("2.1", ["0.00%", "86400"]), ("4", ["100.00%", "0"])])
def test_known_orbits(monkeypatch, capsys, limit, report):
    t = np.datetime64("2018-07-19", "ns") + np.arange(-4, 101) * np.timedelta64(900, "s")
    orbit = xr.Dataset(
        {
            "position": (
                ("time", "sv", "ECEF"),
                np.broadcast_to(_sky() / 1000, (len(t), 8, 3)),
                {"units": "km"},
            )
        },
        coords={"time": t, "sv": [f"G{i:02d}" for i in range(1, 9)], "ECEF": ["x", "y", "z"]},
    )
    products = []

    def product(folder, name, download):
        assert not download
        products.append(name)
        return folder / name

    monkeypatch.setattr(sky, "product", product)
    monkeypatch.setattr(sky.rp, "stitch_sp3", lambda *args, **kwargs: orbit)
    monkeypatch.setattr(sky.rp, "load_sinex", lambda path: None)
    monkeypatch.setattr(sky.rp, "sinex_position", lambda reference, site: _RX)
    args = ["sky", "--site", "ABMF", "--step", "3600", "--repeat", "1", "--compare-svd"]
    monkeypatch.setattr(sys, "argv", [*args, "--max-pdop", limit])
    sky.main()
    assert products == ["igs20103.sp3.Z", "igs20104.sp3.Z", "igs20105.sp3.Z", "igs18p20104.ssc.Z"]
    lines = capsys.readouterr().out.splitlines()
    assert "24 epochs" in lines[0]
    assert lines[-1].split() == ["ABMF", "2.234", "2.234", "2.234", *report]
