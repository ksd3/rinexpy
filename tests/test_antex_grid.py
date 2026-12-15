"""ANTEX grids are scoped to their antenna, including the azimuth step."""

from datetime import datetime
from io import StringIO

import numpy as np
import pytest

from rinexpy.antex import apply_antex_pcv, load_antex
from rinexpy.antex_calibrate import calibrate_pcv, write_antex

_FILE = """     1.4            M                                       ANTEX VERSION / SYST
A                                                           PCV TYPE / REFANT
                                                            END OF HEADER
                                                            START OF ANTENNA
CAL-A           NONE                                        TYPE / SERIAL NO
   180.0                                                    DAZI
     0.0  60.0  30.0                                        ZEN1 / ZEN2 / DZEN
     1                                                      # OF FREQUENCIES
   G01                                                      START OF FREQUENCY
      0.00      0.00     50.00                              NORTH / EAST / UP
   NOAZI    0.00    3.00    6.00
     0.0    0.00    2.00    4.00
   180.0    0.00    4.00    8.00
   360.0    0.00    2.00    4.00
   G01                                                      END OF FREQUENCY
                                                            END OF ANTENNA
                                                            START OF ANTENNA
CAL-B           NONE                                        TYPE / SERIAL NO
     0.0                                                    DAZI
     0.0  15.0   5.0                                        ZEN1 / ZEN2 / DZEN
     1                                                      # OF FREQUENCIES
   G01                                                      START OF FREQUENCY
      0.00      0.00     50.00                              NORTH / EAST / UP
   NOAZI    0.00    1.00    2.00    3.00
   G01                                                      END OF FREQUENCY
                                                            END OF ANTENNA
"""


def test_azimuth_dependent_and_satellite_grids():
    a, b = load_antex(StringIO(_FILE))
    np.testing.assert_array_equal(a["frequencies"]["G01"]["azimuth_deg"], [0, 180, 360])
    assert apply_antex_pcv(a, "G01", 30, az_deg=180) == pytest.approx(0.008)
    assert apply_antex_pcv(a, "G01", 45, az_deg=-90) == pytest.approx(0.0045)
    assert apply_antex_pcv(a, "G01", 0, az_deg=360) == pytest.approx(0.004)
    assert apply_antex_pcv(a, "G01", 30) == pytest.approx(0.006)
    assert "azimuth_deg" not in b["frequencies"]["G01"]
    np.testing.assert_array_equal(b["frequencies"]["G01"]["zenith_deg"], [0, 5, 10, 15])
    assert apply_antex_pcv(b, "G01", 80) == pytest.approx(0.002)


def test_write_per_antenna_grid_and_period(tmp_path):
    entries = [
        calibrate_pcv(
            np.array([0.005, 0.007]),
            np.deg2rad([20, 40]),
            np.deg2rad([30, 220]),
            antenna_type=f"CAL-{dazi}",
            dazi_deg=dazi,
            dzen_deg=dzen,
            valid_from=datetime(2020, 6, 1, 11, 0, 0, 125000),
            valid_until=datetime(2021, 5, 31, 23, 59, 59, 999999),
        )
        for dazi, dzen in [(30, 15), (10, 5)]
    ]
    path = tmp_path / "grid.atx"
    write_antex(entries, path)
    text = path.read_text()
    assert "DAZI" not in text.split("END OF HEADER")[0]
    assert text.count("DAZI") == 2
    assert "\n   NOAZI" in text
    for src, dst in zip(entries, load_antex(path), strict=True):
        assert dst["valid_from"] == src["valid_from"]
        assert dst["valid_until"] == src["valid_until"]
        for key in ("azimuth_deg", "zenith_deg", "pcv", "noazi"):
            np.testing.assert_allclose(
                dst["frequencies"]["G01"][key], src["frequencies"]["G01"][key], atol=0.005
            )


@pytest.mark.parametrize("bad", ["     0.0  60.0   0.0", "    90.0  60.0   5.0"])
def test_rejects_invalid_zenith_grids(bad):
    with pytest.raises(ValueError, match="zenith grid"):
        load_antex(StringIO(_FILE.replace("     0.0  60.0  30.0", bad)))


def test_select_models_before_converting_grids():
    damaged = _FILE.replace("    4.00    8.00", "    4.00 invalid")
    with pytest.raises(ValueError):
        load_antex(StringIO(damaged))
    assert not load_antex(StringIO(_FILE), models=[])
    selected = load_antex(StringIO(damaged), models="CAL-B           NONE  ")
    assert [a["type"] for a in selected] == ["CAL-B           NONE"]
    requested = [a["type"] for a in reversed(load_antex(StringIO(_FILE)))]
    assert [a["type"] for a in load_antex(StringIO(_FILE), models=requested)] == requested[::-1]


def test_azimuth_grid_includes_adjacent_fixed_width_and_fortran_values():
    packed = _FILE.replace("    4.00    8.00", " 4.0D+00-1234.56")
    a, _ = load_antex(StringIO(packed))
    np.testing.assert_array_equal(a["frequencies"]["G01"]["pcv"][1], [0, 4, -1234.56])


def test_calibration_counts_only_observed_cells():
    entry = calibrate_pcv(
        np.array([1, 5, 6, 8, 10, np.nan, 50, 30, 40], dtype=float) / 1000,
        np.deg2rad([80, 80, 80, 30, 60, 60, 5, 95, np.nan]),
        np.deg2rad([20, 20, -90, 360, np.nan, 20, 12, 68, 140]),
        antenna_type="TEST",
        zen_max_deg=60,
        dazi_deg=90,
        dzen_deg=30,
    )
    freq = entry["frequencies"]["G01"]
    np.testing.assert_array_equal(freq["sample_count"], [[2, 1], [0, 0], [0, 0], [1, 0]])
    np.testing.assert_allclose(freq["noazi"], [4, 8, 8])
    np.testing.assert_allclose(freq["pcv"], [[3, 8, 8], [4, 8, 8], [4, 8, 8], [6, 8, 8], [3, 8, 8]])


def test_empty_session_and_invalid_bin_sizes():
    entry = calibrate_pcv([], [], [], antenna_type="TEST")
    assert not entry["frequencies"]["G01"]["pcv"].any()
    for kwargs in ({"dazi_deg": 0}, {"dzen_deg": 7}, {"zen_max_deg": -1}, {"dazi_deg": 0.01}):
        with pytest.raises(ValueError):
            calibrate_pcv([], [], [], antenna_type="TEST", **kwargs)


def test_calibration_matches_scalar_accumulation():
    rng = np.random.default_rng(80)
    n = 86_400
    r, el, az = rng.normal(0, 0.005, n), rng.uniform(0, 90, n), rng.uniform(-360, 360, n)
    entry = calibrate_pcv(r, np.deg2rad(el), np.deg2rad(az), antenna_type="TEST")
    actual = entry["frequencies"]["G01"]
    counts, sums = np.zeros((72, 18), dtype=int), np.zeros((72, 18))
    for residual, elev, azi in zip(r, el, az, strict=True):
        cell = (int((azi % 360) // 5), int((90 - elev) // 5))
        sums[cell] += residual * 1000
        counts[cell] += 1
    np.testing.assert_array_equal(actual["sample_count"], counts)
    np.testing.assert_allclose(actual["pcv"][:-1, :-1], sums / counts, rtol=0, atol=1e-12)


def test_batched_pcv_for_multiple_epochs_and_missing_positions():
    from rinexpy import pcv_corrections_for_observations
    from rinexpy.geodesy import azimuth_elevation

    rng = np.random.default_rng(11)
    sv = rng.normal(size=(80, 12, 3)) * 26e6
    station = np.array([4846664.8, -370195.0, 4116929.6])
    sv[0, 3, 2] = np.nan
    az, el = azimuth_elevation(station, sv)
    for ant in load_antex(StringIO(_FILE)):
        for signal in ("G01", "G02"):
            actual = pcv_corrections_for_observations(ant, signal, sv, station)
            expected = np.array(
                [
                    apply_antex_pcv(ant, signal, e, az_deg=a)
                    for e, a in zip(el.ravel(), az.ravel(), strict=True)
                ]
            ).reshape(el.shape)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert pcv_corrections_for_observations(ant, "G01", sv[1, 0], station).shape == (1,)
    assert pcv_corrections_for_observations(ant, "G01", sv[:0], station).shape == (0, 12)
    with pytest.raises(ValueError, match="station ECEF"):
        pcv_corrections_for_observations(ant, "G01", sv[:, :, :2], station)


def test_receiver_matches_model_radome_and_valid_serial_at_start():
    from datetime import UTC, timedelta, timezone

    import xarray as xr

    from rinexpy import find_antenna, receiver_antenna

    model = "CAL-A           NONE"
    start, end = datetime(2018, 1, 1), datetime(2019, 1, 1)
    generic = {"type": model, "serial": ""}
    other = {"type": "CAL-A           DOME", "serial": "42"}
    bounded = {"type": model, "serial": "42", "valid_from": start, "valid_until": end}
    expired = {"type": model, "serial": "42", "valid_until": datetime(2016, 1, 1)}
    rows = [other, expired, generic, bounded]
    obs = xr.Dataset(coords={"time": [np.datetime64("2018-07-19", "ns")]})
    assert receiver_antenna(rows, obs) is None
    obs.attrs["antenna"] = f"{'42':20s}{model}"
    assert receiver_antenna(rows, obs) is bounded
    assert receiver_antenna(rows, obs, epoch=end) is bounded
    assert receiver_antenna(rows, obs, epoch=start.replace(tzinfo=UTC)) is bounded
    earlier = start.replace(tzinfo=timezone(timedelta(hours=1)))
    assert receiver_antenna(rows, obs, epoch=earlier) is generic
    assert receiver_antenna([other, expired], obs) is None
    assert find_antenna([expired], model, epoch=start) is None
    assert find_antenna([expired], model, epoch=datetime(2015, 1, 1)) is expired
    obs.attrs["antenna"] = f"{'':20s}{model}"
    assert receiver_antenna(rows, obs) is generic
    assert receiver_antenna([other, expired, bounded], obs) is None


def test_write_loaded_receiver_and_satellite_calibrations(tmp_path):
    satellite = f"{'BLOCK IIR-M':<20}{'G01':<20}{'G049':<10}{'2009-014A':<10}"
    method = f"{'ROBOT':<20}{'AGENCY':<20}{3:6d}    {'29-JAN-17':<10}"
    data = _FILE.replace(f"{'CAL-B           NONE':<60}", satellite)
    data = data.replace(
        "TYPE / SERIAL NO\n", f"TYPE / SERIAL NO\n{method}METH / BY / # / DATE\n", 1
    )
    validity = "  2024     4    21    23    59   59.9999999"
    data = data.replace(
        "# OF FREQUENCIES\n",
        f"# OF FREQUENCIES\n{validity:<60}VALID UNTIL\n{'IGS20_2309':<60}SINEX CODE\n",
    )
    entries = load_antex(StringIO(data))
    assert entries[0]["calibration_info"] == method.rstrip()
    assert entries[1]["sinex_code"] == "IGS20_2309"
    assert entries[1]["valid_until"] == datetime(2024, 4, 21, 23, 59, 59, 999999)
    assert entries[1]["valid_until_extra_ns"] == 900
    path = tmp_path / "calibrations.atx"
    write_antex(entries, path)
    text = path.read_text()
    assert f"{satellite}TYPE / SERIAL NO" in text
    assert f"{validity:<60}VALID UNTIL" in text
    assert f"{'     0.0':<60}DAZI" in text
    for old, new in zip(entries, load_antex(path), strict=True):
        old_bands, new_bands = old.pop("frequencies"), new.pop("frequencies")
        assert old == new
        assert old_bands.keys() == new_bands.keys()
        for name, band in old_bands.items():
            assert band.keys() == new_bands[name].keys()
            for key, value in band.items():
                np.testing.assert_array_equal(value, new_bands[name][key])


def test_write_relative_antenna_preserves_reference(tmp_path):
    reference = f"{'R':<20}{'TRM41249.00     NONE':<20}{'AB123':<20}"
    data = _FILE.replace(f"{'A':<60}PCV TYPE / REFANT", f"{reference}PCV TYPE / REFANT")
    entries = load_antex(StringIO(data))
    path = tmp_path / "relative.atx"
    write_antex(entries, path)
    assert f"{reference}PCV TYPE / REFANT" in path.read_text()
    assert all(entry["pcv_reference"] == reference.rstrip() for entry in load_antex(path))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("mix", "cannot mix"),
        ("overlong", "cospar"),
        ("overflow", "F8.2"),
        ("offset", "F10.2"),
        ("missing", "NOAZI"),
        ("nonfinite", "azimuth-dependent"),
        ("different", "share the antenna grid"),
        ("spacing", "zenith grid"),
    ],
)
def test_write_rejects_invalid_calibration_without_truncating_file(tmp_path, fault, message):
    entries = load_antex(StringIO(_FILE))
    a, b = entries
    band = b["frequencies"]["G01"]
    if fault == "mix":
        b["pcv_reference"] = "R"
    elif fault == "overlong":
        b["cospar"] = "2009-014ABCD"
    elif fault == "overflow":
        band["noazi"][0] = -10000
    elif fault == "offset":
        band["up"] = np.inf
    elif fault == "missing":
        band["noazi"] = [1, 2]
    elif fault == "nonfinite":
        a["frequencies"]["G01"]["pcv"][0, 0] = np.nan
    elif fault == "different":
        b["frequencies"]["G02"] = dict(band, zenith_deg=np.arange(4))
    elif fault == "spacing":
        band["zenith_deg"] += 1
    path = tmp_path / "existing.atx"
    path.write_text("previous contents")
    with pytest.raises(ValueError, match=message):
        write_antex(entries, path)
    assert path.read_text() == "previous contents"
    assert list(tmp_path.iterdir()) == [path]


def test_receiver_selects_calibration_at_exact_antex_endpoints():
    import xarray as xr

    from rinexpy import find_antenna, receiver_antenna

    model = "CAL-A           NONE"
    epoch = datetime(2024, 4, 2)
    dated = {
        "type": model,
        "serial": "42",
        "valid_from": epoch,
        "valid_from_extra_ns": 200,
        "valid_until": epoch,
        "valid_until_extra_ns": 800,
    }
    fallback = {"type": model, "serial": ""}
    rows = [fallback, dated]
    ref = np.datetime64(epoch, "ns")
    for ns, ps, chosen in [
        (199, 999, fallback),
        (200, 0, dated),
        (800, 0, dated),
        (800, 1, fallback),
    ]:
        stamp = ref + np.timedelta64(ns, "ns")
        session = xr.Dataset(
            coords={"time": [stamp], "time_residual_ps": ("time", [ps])},
            attrs={"antenna": f"{'42':20s}{model}"},
        )
        assert receiver_antenna(rows, session) is chosen
        assert receiver_antenna(rows, session, epoch=ref + np.timedelta64(200, "ns")) is dated
    with pytest.raises(ValueError, match="NaT"):
        find_antenna(rows, model, epoch=np.datetime64("NaT", "ns"))
    with pytest.raises(ValueError, match="time_residual_ps"):
        find_antenna(rows, model, epoch=ref, time_residual_ps=1000)
