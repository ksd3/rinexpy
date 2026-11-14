"""Exercise SPP replay, input validation and pooled failures offline."""

import sys

import numpy as np
import pytest
import xarray as xr
from benchmarks import check_spp_network as replay

from .conftest import fixture


@pytest.mark.parametrize(
    "options",
    [
        ["--site", "ABMF", "--site", "ABMF"],
        ["--site", "ABMF", "--network", "all"],
        ["--tropo-mapping", "niell", "niell"],
        ["--mask", "nan"],
        ["--repeat", "0"],
    ],
)
def test_invalid_run_does_not_fetch_products(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["replay", "--download", *options])
    monkeypatch.setattr(replay, "product", lambda *a: pytest.fail("unexpected product request"))
    with pytest.raises(SystemExit) as info:
        replay.main()
    assert info.value.code == 2


def test_replay_includes_failed_epochs_and_checks_station(monkeypatch, tmp_path, capsys):
    args = [
        "replay",
        "--folder",
        str(tmp_path),
        "--site",
        "ABMF",
        "--mask",
        "0",
        "--tropo-mapping",
        "saastamoinen",
        "niell",
        "none",
    ]
    monkeypatch.setattr(sys, "argv", args)
    obs = replay.rp.load(fixture("14601736.18o"))
    obs.attrs.update(marker_name="ABMF", marker_number="XYZ")
    obs.C1.values[1] = np.nan
    reference = xr.Dataset({"domes": ("station", ["XYZ"])}, coords={"station": ["ABMF"]})

    def product(folder, name, download):
        assert folder == tmp_path and not download
        return fixture("14601736.18n") if name.startswith("BRDC") else tmp_path / name

    def observation(folder, site, day, download):
        assert folder == tmp_path and site == "ABMF" and day == 200 and not download
        return tmp_path / "dummy.obs"

    monkeypatch.setattr(replay, "product", product)
    monkeypatch.setattr(replay, "station_file", observation)
    monkeypatch.setattr(replay.rp, "rinexobs", lambda *a, **kw: obs)
    monkeypatch.setattr(replay.rp, "load_sinex", lambda path: reference)
    monkeypatch.setattr(replay.rp, "sinex_position", lambda data, site: obs.attrs["position"])
    replay.main()
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[2:]]
    assert len(rows) == 6
    for rows_to_check in (rows[:3], rows[3:]):
        assert [row[2:4] for row in rows_to_check] == [["3", "2/3"], ["3", "2/3"], ["0", "2/3"]]
    assert [row[0] for row in rows] == ["ABMF"] * 3 + ["Pooled"] * 3
    obs.attrs["marker_number"] = "other"
    with pytest.raises(ValueError, match="marker"):
        replay.main()


def test_no_solution_is_reported(capsys):
    replay._report("TEST", "niell", 85, np.array([np.nan, np.nan]), 0.1)
    fields = capsys.readouterr().out.split()
    assert fields[3:7] == ["0/2", "nan", "nan", "nan"]
