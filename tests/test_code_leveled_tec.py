"""Independent code group delay, phase advance and hardware bias fixtures."""

from __future__ import annotations

from io import StringIO
from itertools import pairwise

import numpy as np
import pytest
import xarray as xr

from rinexpy.dcb import BiasIndex
from rinexpy.ionex_bias import read_ionex_dcb
from rinexpy.tec import code_leveled_tec

_GPS = (1575.42e6, 1227.60e6)
_CODES = ("C1W", "C2W")
_METRES_PER_TECU = 0.10504595284873214


def _observations(tec, *, bias=0, noise=0, frequencies=_GPS, sv="G07"):
    # Simulate the two received signals independently. Put the hardware
    # differential bias in the first code only and noise in the second.
    tec = np.asarray(tec, dtype=float)
    time = np.arange(tec.size)
    common = 2.04e7 + 314.75 * time - 0.3 * time**2
    data = xr.Dataset(
        coords={"time": time * 30, "sv": [sv]},
        attrs={"marker_name": "TEST", "interval": 30.0},
    )
    for code, phase, freq, ambiguity, offset in zip(
        _CODES, ("L1C", "L2W"), frequencies, (23579, -80341), (bias, noise), strict=True
    ):
        delay = (40.3 / freq**2) * tec * 1e16
        cycles = (common - delay) / (299792458.0 / freq) + ambiguity
        data[code] = (("time", "sv"), (common + delay + offset)[:, None])
        data[phase] = (("time", "sv"), cycles[:, None])
    return data


def test_arc_level_signed_bias_fixed_codes_and_order():
    tec = np.array([12.1, 17.2, 10.0, 12.9, 28.1, 17.0])
    noise = np.array([0.2, 0.1, -0.4, 0.2, 0.3, -0.4])
    obs = _observations(tec, bias=-1.27, noise=noise)
    obs["C1C"] = obs.C1W + 5
    original = obs.copy(deep=True)
    default = code_leveled_tec(obs)
    assert default.p1.item() == "C1C"
    assert default.attrs["bias_correction"] == "none"
    uncalibrated = code_leveled_tec(obs, codes=_CODES)
    expected = tec + 1.27 / _METRES_PER_TECU
    np.testing.assert_allclose(uncalibrated.stec[:, 0], expected, atol=1e-7)
    dcb = xr.DataArray([-1.27], coords={"sv": ["G07"]}, attrs={"units": "m"})
    data = code_leveled_tec(obs, codes=_CODES, dcb_m=dcb)
    xr.testing.assert_identical(obs, original)
    assert data.stec.attrs["units"] == "TECU"
    assert data.attrs["marker_name"] == "TEST"
    assert data.p1.item() == "C1W" and data.l1.item() == "L1C"
    assert data.p2.item() == "C2W" and data.l2.item() == "L2W"
    assert data.f1_hz.item() == _GPS[0]
    np.testing.assert_allclose(data.stec[:, 0], tec, atol=1e-7)
    np.testing.assert_allclose(data.code_tec[:, 0], tec + noise / _METRES_PER_TECU, atol=1e-7)
    np.testing.assert_array_equal(data.n_samples, 6)
    np.testing.assert_allclose(data.dcb_m, -1.27)
    reverse = code_leveled_tec(obs.sel(sv="G07"), codes=_CODES[::-1], dcb_m=-dcb)
    np.testing.assert_allclose(reverse.stec, data.stec)
    assert reverse.p1.item() == "C2W"


def test_tracking_arcs_ignore_code_gaps_and_preserve_counts_on_short_arcs():
    tec = np.linspace(10, 25, 37)
    obs = _observations(tec)
    obs.C1W.values[[0, 3, 4, 10, 11], 0] = np.nan
    obs.C2W.values[[1, 12], 0] = 0
    obs.C2W.values[13, 0] = -2
    obs.L1C.values[8, 0] = 0
    obs.L2W.values[15, 0] = np.nan
    lli = np.zeros(37)
    lli[21], lli[26] = 1, 2
    obs["L2Wlli"] = (("time", "sv"), lli[:, None])
    obs.coords["epoch_flag"] = ("time", (np.arange(37) == 18).astype(int))
    time = obs.time.values.copy()
    time[24:] += 120
    obs["time"] = time
    expected_starts = [0, 9, 16, 18, 21, 24, 27, 33]
    for start in expected_starts[1:]:
        obs.L2W.values[start:] += start + 1
    result = code_leveled_tec(obs, slip_masks={"G07": np.arange(37) == 33})
    np.testing.assert_array_equal(np.flatnonzero(result.arc_start), expected_starts)
    np.testing.assert_array_equal(
        result.n_samples[:, 0],
        np.repeat([4, 0, 2, 0, 2, 3, 3, 2, 0, 6, 4], [8, 1, 6, 1, 2, 3, 3, 2, 1, 6, 4]),
    )
    expected = np.where(result.n_samples.values[:, 0] >= 3, tec, np.nan)
    np.testing.assert_allclose(result.stec[:, 0], expected, atol=1e-7)
    np.testing.assert_array_equal(
        np.flatnonzero(np.isnan(result.code_tec)), [0, 1, 3, 4, 8, 10, 11, 12, 13, 15, 26]
    )


def test_varying_bias_and_missing_coverage_split_arcs():
    tec = np.array([3, 5, 2, 12, 27, 16, 12, 20, 2])
    offsets = np.arange(9.0) / 20
    obs = _observations(tec, bias=offsets)
    obs.L1C.values[4:] -= 817
    offsets[3] = np.nan
    dcb = xr.DataArray(
        offsets[None, :],
        dims=("sv", "time"),
        coords={"time": obs.time, "sv": obs.sv, "p1": ("sv", ["C1W"]), "p2": ("sv", ["C2W"])},
    )
    result = code_leveled_tec(obs, dcb_m=dcb)
    np.testing.assert_array_equal(np.flatnonzero(result.arc_start), [0, 4])
    np.testing.assert_array_equal(result.n_samples[:, 0], [3, 3, 3, 0, 5, 5, 5, 5, 5])
    np.testing.assert_allclose(
        result.stec[:, 0], np.where(np.isnan(offsets), np.nan, tec), atol=1e-7
    )


def test_irregular_arcs_against_independent_code_noise_averages():
    rng = np.random.default_rng(8841)
    n = 5000
    true = rng.normal(30, 2, n)
    noise = rng.normal(0, 0.7, n)
    missing = rng.random(n) < 0.3
    slips = rng.random(n) < 0.08
    slips[0] = True
    obs = _observations(true, noise=noise)
    obs.L1C.values[:, 0] += np.cumsum(slips * rng.integers(-10000, 10000, n))
    obs.C2W.values[missing, 0] = np.nan
    result = code_leveled_tec(obs, slip_masks={"G07": slips})
    reference = np.full(n, np.nan)
    groups = np.r_[np.flatnonzero(slips), n]
    for lo, hi in pairwise(groups):
        present = noise[lo:hi][~missing[lo:hi]]
        if present.size >= 3:
            reference[lo:hi] = true[lo:hi] + np.mean(present) / _METRES_PER_TECU
    np.testing.assert_allclose(result.stec[:, 0], reference, atol=2e-7, rtol=0)


def test_mixed_signals_real_glonass_channels_and_legacy_codes():
    tec = np.linspace(3, 19, 18)
    gps = _observations(tec).rename(C1W="P1", C2W="P2")
    f1, f2 = 1602e6 - 3 * 562500, 1246e6 - 3 * 437500
    glo = _observations(tec + 3, frequencies=(f1, f2), sv="R08").rename(C1W="P1", C2W="P2")
    gal = _observations(tec + 7, frequencies=(_GPS[0], 1176.45e6), sv="E09")
    gal = gal.rename(C1W="C1X", C2W="C5X", L2W="L5X")
    missing = gps.assign_coords(sv=["G08"]).drop_vars("P1")
    obs = xr.concat([gps, glo, gal, missing], dim="sv")
    obs.attrs["glonass_slot_freq"] = "  1 R08 -3"
    result = code_leveled_tec(obs.transpose("sv", "time"))
    assert result.p2.values.tolist() == ["P2", "P2", "C5X", ""]
    np.testing.assert_allclose(result.f1_hz, [_GPS[0], f1, _GPS[0], np.nan])
    np.testing.assert_allclose(result.stec.values, tec[:, None] + [0, 3, 7, np.nan], atol=1e-7)
    assert not result.arc_start.sel(sv="G08").any()
    del obs.attrs["glonass_slot_freq"]
    assert np.isnan(code_leveled_tec(obs).stec.sel(sv="R08")).all()


def test_picosecond_alignment_and_invalid_dcb_inputs():
    obs = _observations([10, 15, 18])
    obs["time"] = np.repeat(np.datetime64("2024-01-01", "ns"), 3)
    obs.coords["time_residual_ps"] = ("time", [0, 1, 2])
    dcb = xr.zeros_like(obs.C1W)
    aligned = code_leveled_tec(obs, codes=_CODES, dcb_m=dcb)
    np.testing.assert_array_equal(aligned.time_residual_ps, [0, 1, 2])
    with pytest.raises(ValueError, match="p1 and p2"):
        code_leveled_tec(obs, dcb_m=dcb)
    for bad, message in [
        (dcb.assign_coords(sv=["G08"]), "sv"),
        (dcb.assign_coords(time=[1, 2, 3]), "time"),
        (dcb.drop_vars("time_residual_ps"), "residual"),
        (dcb.assign_attrs(units="ns"), "units"),
        (dcb.assign_coords(p1=("sv", ["C1C"])), "selected p1"),
        (dcb + np.inf, "finite"),
        (dcb.sel(sv="G07"), "DataArray"),
        (np.zeros(3), "DataArray"),
    ]:
        with pytest.raises(ValueError, match=message):
            code_leveled_tec(obs, codes=_CODES, dcb_m=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"codes": ("C1C", "C2W")},
        {"codes": ("C1W", "C1C")},
        {"codes": ("L1C", "C2W")},
        {"codes": ("P1",)},
        {"codes": "P1P2"},
        {"codes": _CODES, "bands": (2, 1)},
        {"min_samples": 0},
        {"min_samples": True},
        {"min_samples": 1.5},
        {"max_gap_s": 0},
        {"slip_masks": {"G07": [True, False]}},
    ],
)
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        code_leveled_tec(_observations([1, 2, 3]), **kwargs)


def test_all_blank_or_empty_observations():
    obs = _observations([10, 13, 15])
    obs.C1W.values[:] = np.nan
    result = code_leveled_tec(obs)
    assert np.isnan(result.stec).all() and np.isnan(result.code_tec).all()
    assert not result.arc_start.any()
    assert code_leveled_tec(obs.isel(time=[])).stec.shape == (0, 1)
    assert code_leveled_tec(obs.isel(sv=[])).stec.shape == (3, 0)
    with pytest.raises(ValueError, match="unique"):
        code_leveled_tec(xr.concat([obs, obs], dim="sv"))


def _record(value, **changes):
    row = {"prn": "G07", "value": value, "unit": "m", "obs1": "C1W", "obs2": "C2W"}
    return {**row, **changes}


def _dated(tec, **kwargs):
    obs = _observations(tec, **kwargs)
    obs["time"] = np.datetime64("2018-07-19T00:00:00", "ns") + np.arange(len(tec)).astype("m8[s]")
    return obs


def test_real_ionex_signal_pair_sign_and_utc_lower_bound():
    def line(text, label):
        return f"{text:<60}{label}\n"

    # CODE 2018 day 200, as in test_ionex_bias.py.
    header = (
        line("  2018     7    19     0     0     0", "EPOCH OF FIRST MAP")
        + line("  2018     7    20     0     0     0", "EPOCH OF LAST MAP")
        + line("DIFFERENTIAL CODE BIASES", "START OF AUX DATA")
        + line("Reference observables for GPS    : C1W-C2W", "COMMENT")
        + line("   G01    -7.882     0.009", "PRN / BIAS / RMS")
        + line("Reference observables for ALGO 40104M002 (G): C1W-C2W", "COMMENT")
        + line("   G  ALGO 40104M002           1.796     0.039", "STATION / BIAS / RMS")
        + line("DIFFERENTIAL CODE BIASES", "END OF AUX DATA")
        + line("", "END OF HEADER")
    )
    rows = read_ionex_dcb(StringIO(header))
    tec = np.arange(29) + 15
    delay = (-7.882 + 1.796) * 0.299792458
    obs = _dated(tec, sv="G01", bias=delay)
    obs.attrs["time_system"] = "GPS"
    obs["C1C"] = obs.C1W + 2
    result = code_leveled_tec(obs, codes=_CODES, biases=rows, station="algo")
    assert result.attrs["bias_correction"] == "DSB"
    assert result.attrs["bias_station"] == "ALGO"
    assert result.attrs["bias_time_system"] == "UTC"
    assert np.isnan(result.dcb_m[:18]).all()
    np.testing.assert_allclose(result.dcb_m.values[18:], delay)
    np.testing.assert_array_equal(np.flatnonzero(result.arc_start), [18])
    assert np.isnan(result.stec[:18]).all()
    np.testing.assert_allclose(result.stec[18:, 0], tec[18:], atol=1e-7)
    wrong_pair = code_leveled_tec(obs, biases=BiasIndex(rows), station="ALGO")
    assert wrong_pair.p1.item() == "C1C"
    assert np.isnan(wrong_pair.dcb_m).all() and np.isnan(wrong_pair.stec).all()


@pytest.mark.parametrize(
    ("observations", "product", "offset"),
    [
        ("GPS", "UTC", -18),
        ("GLO", "G", 18),
        ("UTC", "R", 0),
        ("UTC", "E", 18),
        ("GAL", "TAI", 19),
        ("GPS", "C", -14),
        ("BDT", "GPS", 14),
        ("BDT", "UTC", -4),
        ("GLO", "", 0),
    ],
)
def test_nominal_bias_clocks(observations, product, offset):
    obs = _dated([30, 32, 29, 27, 26, 21], bias=1.3)
    obs.attrs["time_system"] = observations
    times = obs.time.values + np.timedelta64(offset, "s")
    rows = [
        _record(1.1, time_system=product, start=times[1], end=times[4]),
        _record(0.2, time_system=product, prn="G", station="TEST"),
    ]
    result = code_leveled_tec(obs, biases=BiasIndex(rows), station="TEST")
    np.testing.assert_allclose(result.stec[:, 0], [np.nan, 32, 29, 27, 26, np.nan], atol=1e-7)


def test_bias_prn_priority_exact_pairs_and_no_missing_component_substitution():
    tec = np.arange(9) + 11
    obs = _dated(tec, bias=np.array([1, 1, 1, 5, 5, 5, 5, 1, 1]))
    times = obs.time.values
    sat = _record(0.3)
    rx = _record(0.7, station="TEST", prn="G")
    link = _record(4.7, station="TEST", start=times[3], end=times[6])
    result = code_leveled_tec(obs, station="TEST", biases=[sat, rx, link])
    np.testing.assert_allclose(result.stec[:, 0], tec, atol=1e-7)
    np.testing.assert_array_equal(result.dcb_m[:, 0], [1, 1, 1, 5, 5, 5, 5, 1, 1])
    for rows in (
        [sat],
        [rx],
        [sat, {**rx, "station": "ABCD"}],
        [sat, {**rx, "prn": "R"}],
        [sat, {**rx, "prn": "G08"}],
        [sat, {**rx, "obs1": "C2W", "obs2": "C1W"}],
        [sat, {**rx, "obs1": "C1C"}],
        [rx, {**sat, "obs2": ""}],
    ):
        result = code_leveled_tec(obs, station="TEST", biases=rows)
        assert np.isnan(result.stec).all()
        assert np.isnan(result.dcb_m).all()
        assert not result.arc_start.any()


def test_unrepresentable_utc_leap_second_breaks_tracking():
    obs = _dated([4, 5, 7, 3, 8, 12, 15])
    obs["time"] = np.datetime64("2017-01-01T00:00:14", "ns") + np.arange(7).astype("m8[s]")
    rows = [_record(0, time_system="UTC"), _record(0, station="TEST", prn="G")]
    result = code_leveled_tec(obs, biases=rows, station="TEST")
    np.testing.assert_allclose(result.stec[:, 0], [4, 5, 7, np.nan, 8, 12, 15], atol=1e-7)
    np.testing.assert_array_equal(np.flatnonzero(result.arc_start), [0, 4])


def test_indexed_bias_options_and_time_validation():
    obs = _dated([1, 3, 7])
    with pytest.raises(ValueError, match="station"):
        code_leveled_tec(obs, biases=[])
    with pytest.raises(ValueError, match="station"):
        code_leveled_tec(obs, station="TEST")
    with pytest.raises(ValueError, match="only one"):
        code_leveled_tec(obs, station="TEST", biases=[], dcb_m=obs.C1W)
    with pytest.raises(ValueError, match="datetime64"):
        code_leveled_tec(_observations([4, 2, 5]), station="TEST", biases=[])
    with pytest.raises(ValueError, match="PRNs"):
        code_leveled_tec(obs.isel(sv=0, drop=True), station="TEST", biases=[])
    with pytest.raises(ValueError, match="time system"):
        code_leveled_tec(obs, station="TEST", biases=[_record(0, time_system="X")])


def test_preapplied_dcb_guard_considers_only_selected_and_corrected_systems():
    obs = _dated([4, 5, 6])
    obs.attrs["dcbs_applied"] = "E COD               reference\nG TEST              source"
    obs.attrs["pcvs_applied"] = "G PAGES             igs05.atx"
    raw = code_leveled_tec(obs)
    assert raw.attrs["dcbs_applied"] == obs.attrs["dcbs_applied"]
    assert raw.attrs["pcvs_applied"] == obs.attrs["pcvs_applied"]
    rows = [_record(1), _record(2, station="TEST", prn="G")]
    with pytest.raises(ValueError, match=r"SYS / DCBS APPLIED.*G07"):
        code_leveled_tec(obs, station="TEST", biases=rows)
    correction = xr.DataArray([3.0], coords={"sv": obs.sv})
    with pytest.raises(ValueError, match=r"SYS / DCBS APPLIED.*G07"):
        code_leveled_tec(obs, codes=_CODES, dcb_m=correction)
    uncalibrated = code_leveled_tec(obs, codes=_CODES, dcb_m=correction * np.nan)
    assert np.isnan(uncalibrated.stec).all()
    obs.attrs["dcbs_applied"] = "E COD               reference\nG"
    np.testing.assert_allclose(
        code_leveled_tec(obs, station="TEST", biases=rows).stec[:, 0],
        np.array([4, 5, 6]) + 3 / _METRES_PER_TECU,
    )
