"""Multi-day OBS joins must retain information needed for later calculations and export."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import lazy
from rinexpy.tools import concat_files

from .test_observation_scales import _cell, _obs2, _record


def _modern(day: int, extra: str = "", version: str = "3.05") -> str:
    if day == 19:
        types = ("G    2 C1C L1C", "E    1 C5X")
        scales = ("G   10   2 C1C L1C",)
        rows = [
            "G07" + _cell(230_123_456.789, " 8") + _cell(123_456_789.123, "16"),
            "E03" + _cell(21_234_567.123),
        ]
    else:
        types = ("R    2 C1C L1C", "G    1 C1C")
        scales = ("R 1000   1 L1C", "G  100   1 C1C")
        rows = [
            "R01" + _cell(21_345_678.901) + _cell(9_172_345.678, "27"),
            "G07" + _cell(2_201_234_567.891),
        ]
    return (
        _record(f"     {version}           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + "".join(_record(text, "SYS / # / OBS TYPES") for text in types)
        + "".join(_record(text) for text in scales)
        + _record(f"  2019     7    {day}     0     0    0.0000000     GPS", "TIME OF FIRST OBS")
        + extra
        + _record("", "END OF HEADER")
        + f"> 2019 07 {day} 00 00 00.0000000  0  2\n"
        + "\n".join(rows)
        + "\n"
    )


def _inputs(tmp_path, *days):
    paths = []
    for i, text in enumerate(days):
        path = tmp_path / f"day-{i}.rnx"
        path.write_text(text)
        paths.append(path)
    return paths


@pytest.fixture(params=["eager", "lazy"])
def join(request):
    if request.param == "lazy":
        pytest.importorskip("dask.array")
        return rp.load_lazy
    return concat_files


@pytest.mark.parametrize("indicators", [True, False])
def test_join_preserves_signal_systems_and_precision_on_export(
    join, tmp_path, monkeypatch, indicators
):
    paths = _inputs(tmp_path, _modern(20), _modern(19))
    requested = []

    def tracked(path, **kwargs):
        requested.append(path)
        return rp.load(path, **kwargs)

    monkeypatch.setattr(lazy, "load", tracked)
    data = join(paths, strict=True, useindicators=indicators)
    assert data.C1C.attrs["systems"] == data.L1C.attrs["systems"] == "GR"
    assert data.C5X.attrs["systems"] == "E"
    assert data.C1C.attrs["scale_factors"] == "G=100"
    assert data.L1C.attrs["scale_factors"] == "G=10 R=1000"
    if indicators:
        assert data.L1Clli.attrs["systems"] == data.L1Cssi.attrs["systems"] == "GR"
    if join is rp.load_lazy:
        assert not requested and data.L1C.chunks
        data = data.compute(scheduler="synchronous")
        assert sorted(requested) == paths
    out = rp.to_rinex_obs(data, tmp_path / "joined.rnx")
    header = rp.rinexheader(out)
    assert header["fields"]["E"] == ["C5X"]
    assert header["scale_factors"] == {"G": {"L1C": 10, "C1C": 100}, "R": {"L1C": 1000}}
    again = rp.load(out, useindicators=indicators)
    xr.testing.assert_allclose(again, data, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        again.C1C.sel(sv="G07"), [23012345.6789, 22012345.67891], rtol=0, atol=1e-8
    )


def test_legacy_nondecimal_scales_use_a_common_multiple(join, tmp_path):
    first = _obs2().replace("    10     3", "     2     3")
    second = _obs2().replace("    10     3", "     3     3").replace("19  7 19", "19  7 20")
    data = join(_inputs(tmp_path, first, second), strict=True).compute()
    assert data.LA.attrs["scale_factors"] == "*=6"
    exported = rp.to_rinex_obs(data, tmp_path / "joined.19o")
    xr.testing.assert_allclose(data, rp.load(exported), atol=1e-10, rtol=0)


def test_legacy_divisor_beyond_rinex_field_width_is_reported(join, tmp_path):
    first = _obs2().replace("    10     3", "999998     3")
    second = _obs2().replace("    10     3", "999999     3").replace("19  7 19", "19  7 20")
    with pytest.raises(ValueError, match="OBS SCALE FACTOR"):
        join(_inputs(tmp_path, first, second))


_DCB = "SYS / DCBS APPLIED"
_PCV = "SYS / PCVS APPLIED"
_CLOCK = "RCV CLOCK OFFS APPL"
_GPS = "G CC2NONCC          p1c1bias.hist"
_GAL = "E CORRECTOR         galileo.dat"
_GLO = "R CORRECTOR         glonass.dat"


@pytest.mark.parametrize("label", [_DCB, _PCV])
@pytest.mark.parametrize("other", ["", "G CORRECTOR         changed.dat"])
def test_correction_state_change_requires_a_split(join, tmp_path, label, other):
    first = _modern(19, _record(_GPS, label))
    second = _modern(20, _record(other, label))
    paths = _inputs(tmp_path, first, second)
    with pytest.raises(ValueError, match=rf"{label} for G in day-0.rnx and day-1.rnx.*Split"):
        join(paths)
    # Neither Galileo nor GLONASS changed. GPS can be excluded at load time.
    ds = join(paths, use=("E", "R"), strict=True)
    assert "dcbs_applied" not in ds.attrs
    assert "pcvs_applied" not in ds.attrs


@pytest.mark.parametrize("indicators", [False, True])
def test_corrections_per_observed_system_survive_join_and_export(
    join, tmp_path, monkeypatch, indicators
):
    first = _modern(19, _record(_GPS, _DCB) + _record(_GAL, _PCV))
    second = _modern(20, _record(_GLO, _DCB) + _record(_GPS, _DCB))
    paths = _inputs(tmp_path, first, second)
    with monkeypatch.context() as patch:
        patch.setattr(lazy, "load", lambda *a, **k: pytest.fail("loaded deferred data"))
        ds = join(paths, strict=True, useindicators=indicators)
    assert ds.attrs["dcbs_applied"] == _GPS + "\n" + _GLO
    assert ds.attrs["pcvs_applied"] == _GAL
    out = rp.to_rinex_obs(ds.compute(), tmp_path / "station.rnx")
    again = rp.load(out)
    assert again.attrs["dcbs_applied"] == ds.attrs["dcbs_applied"]
    assert again.attrs["pcvs_applied"] == ds.attrs["pcvs_applied"]


def test_clock_applied_missing_means_zero(join, tmp_path):
    first = _modern(19)
    second = _modern(20, _record("     1", _CLOCK))
    paths = _inputs(tmp_path, first, second)
    with pytest.raises(ValueError, match=r"RCV CLOCK OFFS APPL.*day-0.rnx.*day-1.rnx.*Split"):
        join(paths)
    paths[1].write_text(_modern(20, _record("     0", _CLOCK)))
    assert join(paths).attrs["receiver_clock_offset_applied"] == 0


def test_only_retained_epochs_determine_static_calibrations(join, tmp_path):
    calibrated = _record(_GPS, _DCB) + _record("     1", _CLOCK)
    paths = _inputs(tmp_path, _modern(19), _modern(19, calibrated), _modern(20, calibrated))
    ds = join(paths[:2])
    assert "dcbs_applied" not in ds.attrs
    assert "receiver_clock_offset_applied" not in ds.attrs
    for ds in (
        join(paths[1::-1]),
        join(paths, tlim=("2019-07-20T00:00:00", "2019-07-20T01:00:00")),
    ):
        assert ds.attrs["dcbs_applied"] == _GPS
        assert ds.attrs["receiver_clock_offset_applied"] == 1
        assert ds.sizes["time"] == 1
    with pytest.raises(ValueError, match="RCV CLOCK OFFS APPL"):
        join(paths)


def test_unlabelled_archives_cannot_silently_inherit_a_correction(tmp_path):
    pytest.importorskip("netCDF4")
    paths = [tmp_path / f"{i}.nc" for i in range(2)]
    for i, path in enumerate(paths):
        ds = xr.Dataset(
            {"C1C": ("time", [21e6])},
            coords={"time": [np.datetime64(f"2019-07-{19 + i}", "ns")]},
            attrs={"rinextype": "obs", "time_system": "GPS"},
        )
        if i:
            ds.attrs["dcbs_applied"] = _GPS
        ds.to_netcdf(path)
    with pytest.raises(ValueError, match="DCBS APPLIED for G"):
        concat_files(paths, strict=True)
