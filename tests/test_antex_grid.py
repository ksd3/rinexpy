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
