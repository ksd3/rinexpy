"""Fixed-width maps with missing records, changing exponents and signed coordinates."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest

from rinexpy.ionex import load_ionex


def _record(label, content=""):
    return f"{content:<60}{label:<20}\n"


def _fields(*values):
    return "  " + "".join(f"{x:6.1f}" for x in values)


def _header(*, lat=(2.5, -2.5, -2.5), lon=(-180, -80, 5), extra=""):
    return (
        _record("IONEX VERSION / TYPE", "     1.0            IONOSPHERE MAPS")
        + _record("LAT1 / LAT2 / DLAT", _fields(*lat))
        + _record("LON1 / LON2 / DLON", _fields(*lon))
        + extra
        + _record("END OF HEADER")
    )


def _epoch(hour):
    return _record("EPOCH OF CURRENT MAP", f"  2018     5    13{hour:6}     0     0")


def _map(index, data, *, kind="TEC", hour=None):
    return (
        _record(f"START OF {kind} MAP", f"{index:6}")
        + _epoch(index - 1 if hour is None else hour)
        + data
        + _record(f"END OF {kind} MAP", f"{index:6}")
    )


def _row(lat, values, *, lon=(-180, -80, 5), height=450):
    result = _record("LAT/LON1/LON2/DLON/H", _fields(lat, *lon, height))
    for i in range(0, len(values), 16):
        result += "".join(f"{x:>5}" for x in values[i : i + 16]) + "\n"
    return result


def _read(records, **kwargs):
    return load_ionex(StringIO(records + _record("END OF FILE")), **kwargs)


@pytest.mark.parametrize("missing", [9999, "", "***", "1_000"])
@pytest.mark.parametrize("position", [0, 4, 15, 16, 20])
def test_unavailable_fields_preserve_all_following_longitudes(missing, position):
    values = list(range(301, 322))
    values[position] = missing
    ds = _read(_header() + _map(1, _row(0, values)))
    expected = np.arange(301, 322, dtype=float) * 0.1
    expected[position] = np.nan
    np.testing.assert_allclose(ds.tec.values[0, 1], expected, rtol=0, atol=1e-12)
    assert np.isnan(ds.tec.values[0, (0, 2)]).all()
    assert ds.tec.attrs["units"] == "TECU"


def test_sentinel_at_last_slot_before_new_record_matches_code_longitude_example():
    values = list(range(73))
    values[14:18] = [291, 9999, 313, 321]
    lon = (-180, 180, 5)
    result = _read(_header(lon=lon) + _map(1, _row(0, values, lon=lon)))
    assert np.isnan(result.tec.sel(lat=0, lon=-105).item())
    assert result.tec.sel(lat=0, lon=-100).item() == pytest.approx(31.3)
    assert result.tec.sel(lat=0, lon=180).item() == pytest.approx(7.2)


def test_fixed_width_signed_integers_and_explicit_coordinate_order():
    lon = (-180, -170, 5)
    # The latitude records are reversed with a missing middle latitude.
    data = _row(-2.5, [12345, -2345, 3], lon=(-170, -180, -5))
    data += _row(2.5, [1, 2, 3], lon=lon)
    ds = _read(_header(lon=lon) + _map(1, data))
    np.testing.assert_allclose(ds.tec.values[0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(ds.tec.values[0, 1]).all()
    np.testing.assert_allclose(ds.tec.values[0, 2], [0.3, -234.5, 1234.5])


def test_row_segments_and_exponent_changes_preserve_previous_values():
    exponent = _record("EXPONENT", "    -2")
    start = _header(extra=exponent)
    data = _row(0, [60, 9999, 120], lon=(-180, -170, 5))
    data += _record("EXPONENT", "     1")
    data += _row(0, [70, 80, 90], lon=(-90, -80, 5))
    data += _record("COMMENT", "9999 is missing")
    second = _row(0, [5, 6], lon=(-180, -175, 5))
    ds = _read(start + _map(1, data) + _map(2, second))
    np.testing.assert_allclose(ds.tec.values[0, 1, :3], [0.6, np.nan, 1.2])
    np.testing.assert_allclose(ds.tec.values[0, 1, -3:], [700, 800, 900])
    np.testing.assert_allclose(ds.tec.values[1, 1, :2], [50, 60])


def test_singleton_axes_zero_step_and_reject_inconsistent_rows():
    lon = (10, 10, 0)
    start = _header(lon=lon, lat=(0, 0, 0))
    row = _row(0, [92], lon=lon)
    ds = _read(start + _map(1, row))
    assert ds.tec.item() == pytest.approx(9.2)
    with pytest.raises(ValueError, match="repeated"):
        _read(start + _map(1, row + row))
    with pytest.raises(ValueError, match="outside"):
        _read(start + _map(1, _row(5, [10], lon=lon)))
    with pytest.raises(ValueError, match="grid"):
        _read(_header(lat=(0, 10, 0)) + _map(1, row))


def test_only_recorded_utc_epochs_with_gap_and_midnight_rollover_are_returned():
    header = _header(extra=_record("INTERVAL", "  3600"))
    records = _map(1, _row(0, [100]), hour=22) + _map(3, _row(0, [140]), hour=24)
    result = _read(header + records)
    assert result.attrs["time_system"] == "UTC"
    assert result.attrs["interval"] == 3600
    expected = np.array(["2018-05-13T22:00", "2018-05-14T00:00"], dtype="datetime64[ns]")
    np.testing.assert_equal(result.time.values, expected)
    np.testing.assert_allclose(result.tec.values[:, 1, 0], [10, 14])
    empty = _read(header)
    assert empty.tec.shape == (0, 3, 21)
    assert empty.time.dtype == np.dtype("datetime64[ns]")


@pytest.mark.parametrize(
    "records",
    [
        _map(1, "").replace(_epoch(0), ""),
        _map(1, _epoch(1)),
        _map(1, "") + _map(2, "", hour=0),
        _map(1, "", hour=1) + _map(2, "", hour=0),
        _map(1, "").replace("  2018", "  2300"),
        _map(1, "").replace("  2018     5    13", "  2018     2    30"),
        _map(1, "").replace(_record("END OF TEC MAP", "     1"), ""),
    ],
)
def test_reject_missing_duplicate_invalid_or_truncated_map_epochs(records):
    with pytest.raises(ValueError):
        _read(_header() + records)


def test_bulk_cells_match_independent_integer_decoding_for_mixed_fields():
    rng = np.random.default_rng(320)
    expected = np.full((9, 73), np.nan)
    lon = (-180, 180, 5)
    data = ""
    irregular = ["+345", " 12  ", "  7 9", "    -", "1_005", "1.500", "  +00", "ABC", "9999"]
    for row, lat in enumerate(range(4, -5, -1)):
        fields = [str(v) for v in rng.integers(-9999, 100000, 73)]
        fields[: len(irregular)] = irregular
        fields[16:32] = [""] * 16  # Full record of unavailable fields.
        for j, text in enumerate(fields):
            if text.strip().lstrip("+-").isdigit() and int(text) != 9999:
                expected[row, j] = int(text) / 10
        data += _row(lat, fields, lon=lon)
    result = _read(_header(lat=(4, -4, -1), lon=lon) + _map(1, data))
    np.testing.assert_allclose(result.tec.values[0], expected, rtol=1e-15, atol=1e-15)


def test_truncated_row_and_mid_row_scale_changes_preserve_slots_across_records():
    data = _row(0, [10] * 16 + [20] * 2).splitlines(keepends=True)
    first = "".join(data[:2]) + _record("EXPONENT", "    -2") + data[2]
    # The final latitude has only one data line for 21 declared cells.
    ds = _read(_header() + _map(1, first + _row(-2.5, [30] * 16)))
    np.testing.assert_allclose(ds.tec.values[0, 1, :16], 1.0)
    np.testing.assert_allclose(ds.tec.values[0, 1, 16:18], 0.2)
    assert np.isnan(ds.tec.values[0, 1, 18:]).all()
    np.testing.assert_allclose(ds.tec.values[0, 2, :16], 0.3)
    assert np.isnan(ds.tec.values[0, 2, 16:]).all()
