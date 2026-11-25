"""Independent GPT2w unit, interpolation and time checks on synthetic cells."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from rinexpy.gpt2w import gpt2w, load_gpt2w_grid

_J2000 = datetime(2000, 1, 1, 12)


def _cell(*, pressure=100000.0, elevation=130.0, geoid=30.0):
    """Mean and four harmonics in the raw TU Wien units."""
    return [
        *(pressure, 200, -300, 400, -500),  # Pa
        *(280, 3, 1, 0.5, -0.1),  # K
        *(6, 2, 0, 0, 0),  # g / kg
        *(-6, 0.5, 0, 0, 0),  # K / km
        *(geoid, elevation),
        *(1.2, 0.01, 0, 0, 0),  # 10^3 a_h
        *(0.56, 0.02, 0, 0, 0),  # 10^3 a_w
        *(2, 0.3, 0, 0, 0),
        *(272, 2, 0, 0, 0),  # K
    ]


def _load(path, rows):
    np.savetxt(path, rows, header="lat lon pressure ...", comments="%")
    return load_gpt2w_grid(path)


def test_raw_scale_and_epoch(tmp_path):
    grid = _load(tmp_path / "model.grd", [[48, 16, *_cell()]])
    assert grid["layout"] == "gpt2w"
    expected = {
        "pressure_hpa": 1006.0,
        "temperature_k": 283.5,
        "e_hpa": 0.008 * 1006 / (0.622 + 0.378 * 0.008),
        "a_h": 0.00121,
        "a_w": 0.00058,
        "T_lapse": -0.0055,
        "undulation_m": 30,
        "weighted_mean_temperature_k": 274.0,
        "water_vapor_decrease_factor": 2.3,
    }
    for epoch in [
        _J2000,
        datetime(2000, 1, 1, 14, tzinfo=timezone(timedelta(hours=2))),
        np.datetime64("2000-01-01T12:00:00.000000000"),
        1.0,
    ]:
        assert gpt2w(grid, 48, 16, epoch, 160) == pytest.approx(expected, rel=1e-14)
    # 90 degrees of seasonal phase occurs a fraction of a day after midnight.
    quarter = _J2000 + timedelta(days=365.25 / 4)
    for epoch in (quarter, np.datetime64(quarter)):
        assert gpt2w(grid, 48, 16, epoch, 160)["pressure_hpa"] == pytest.approx(993.0)
        assert gpt2w(grid, 48, 16, epoch, 160, seasonal=False)["pressure_hpa"] == 1000.0


def test_reduce_each_corner_before_interpolation(tmp_path):
    rows = [
        [40, 15, *_cell(pressure=80000, elevation=1960, geoid=40)],
        [45, 15, *_cell(pressure=98000, elevation=310, geoid=-10)],
        [40, 10, *_cell(pressure=93000, elevation=730, geoid=-30)],
        [45, 10, *_cell(pressure=100000, elevation=90, geoid=10)],
    ]
    grid = _load(tmp_path / "model.grd", rows)
    # Station at quarter latitude, 3/4 longitude and 600 m above ellipsoid.
    weights = [9 / 16, 3 / 16, 3 / 16, 1 / 16]
    expected = np.zeros(3)
    for w, row in zip(weights, rows, strict=True):
        p0 = row[2] / 100
        dz = 600 - row[22] - row[23]
        tv = 280 * (1 + 0.6077 * 0.006)
        ratio = math.exp(-9.80665 * 0.028965 * dz / (8.3143 * tv))
        e0 = 0.006 * p0 / (0.622 + 0.378 * 0.006)
        expected += w * np.array([p0 * ratio, 280 - 0.006 * dz, e0 * ratio**3])
    actual = gpt2w(grid, 41.25, 13.75, _J2000, 600, seasonal=False)
    assert [actual[k] for k in ("pressure_hpa", "temperature_k", "e_hpa")] == pytest.approx(
        expected
    )
    # At the edge of a regional grid, longitude interpolation is still active.
    edge = gpt2w(grid, 45, 13.75, _J2000, 600, seasonal=False)
    assert edge["undulation_m"] == pytest.approx(-5)


@pytest.mark.parametrize("sign", [1, -1])
def test_wrap_at_greenwich_and_polar_caps(tmp_path, sign):
    rows = [
        [lat * sign, j + 0.5, *_cell(pressure=100000 + 10 * j)]
        for lat in (89.5, 88.5)
        for j in range(360)
    ]
    grid = _load(tmp_path / "grid.grd", rows)
    for lon in (-360, 0, 360, 720):
        mid = gpt2w(grid, 89 * sign, lon, _J2000, 160, seasonal=False)
        assert mid["pressure_hpa"] == pytest.approx(1017.95)
    near0 = np.nextafter(0.5, 0.0)
    assert gpt2w(grid, 89 * sign, near0, _J2000, 160)["pressure_hpa"] == pytest.approx(1006)
    for lat in [89.5, 89.9, 90]:
        pole = gpt2w(grid, lat * sign, -0.1, _J2000, 160, seasonal=False)
        assert pole["pressure_hpa"] == pytest.approx(1035.9)


def test_geoid_first_custom_grid(tmp_path):
    source = np.asarray(_cell())
    legacy = [
        *source[20:22],
        *(source[:5] / 100),
        *source[5:10],
        *(source[10:20] / 1000),
        *source[37:42],
        *source[32:37],
        *(source[22:32] / 1000),
    ]
    actual = _load(tmp_path / "legacy.grd", [[48, 16, *legacy, 0, 0]])
    expected = _load(tmp_path / "model.grd", [[48, 16, *source]])
    assert actual["layout"] == "legacy"
    assert gpt2w(actual, 48, 16, 58, 720) == pytest.approx(gpt2w(expected, 48, 16, 58, 720))


@pytest.mark.parametrize(
    "coords",
    [
        [],
        [(0, 0), (1, 0), (0, 1)],
        [(0, 0), (1, 0), (0, 1), (0, 1)],
        [(0, 0), (0, 360)],
        [(0, 0), (1, 0), (3, 0)],
        [(91, 45)],
        [(45, math.nan)],
    ],
)
def test_bad_input_grid(tmp_path, coords):
    with pytest.raises(ValueError):
        _load(tmp_path / "bad.grd", [[*point, *_cell()] for point in coords])


@pytest.mark.parametrize(
    "args",
    [
        (91, 16, _J2000, 0),
        (math.nan, 16, _J2000, 0),
        (48, math.inf, _J2000, 0),
        (48, 16, np.datetime64("NaT", "ns"), 0),
        (48, 16, math.nan, 0),
        (48, 16, _J2000, math.nan),
    ],
)
def test_bad_coordinates(tmp_path, args):
    grid = _load(tmp_path / "model.grd", [[48, 16, *_cell()]])
    with pytest.raises(ValueError, match="finite"):
        gpt2w(grid, *args)
