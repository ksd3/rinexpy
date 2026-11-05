"""RINEX Clock Table A15 station metadata and reference frames."""

import gzip
from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import clk

from .test_clk_records import _row


def _station(name, monument, coordinates, width=4):
    xyz = " ".join(f"{v:>11}" if v is not None else " " * 11 for v in coordinates)
    return f"{name:{width}} {monument:20}{xyz}SOLN STA NAME / NUM \n"


def _header(version, declaration, records):
    width = 65 if version == "3.04" else 60
    first = f"{version:>9}{'C':>{12 if width == 60 else 13}}"
    text = f"{first:{width}}RINEX VERSION / TYPE\n"
    text += f"{'  GPS':{width}}TIME SYSTEM ID\n"
    text += f"{declaration:{width}}# OF SOLN STA / TRF \n"
    text += "".join(records)
    return text + f"{'':{width}}END OF HEADER\n"


@pytest.mark.parametrize("version", ["3.00", "3.02", "3.04"])
def test_header_only_reference_row_and_shared_monuments_survive_filters(version):
    width = 9 if version == "3.04" else 4
    abmf = "ABMF00GLP" if width == 9 else "ABMF"
    kokb = "KOKB00USA" if width == 9 else "kokb"
    kokv = "KOKV00USA" if width == 9 else "kokv"
    records = [
        _station(abmf, "97103M001", [2919785824, -5383744920, 1774604925], width),
        _station(kokb, "40424M004", [-5543837601, -2054586820, 2387814087], width),
        _station(kokv, "40424M004", [-5543837603, -2054586822, 2387814088], width),
    ]
    frame = "IGS20 : IGS REALIZATION of THE ITRF2020"
    header = _header(version, f"     3    {frame}", records)
    body = _row("G01", 0, 0, legacy=width == 4)
    body += _row(kokv, 0, 3e-8, kind="AR", legacy=width == 4)
    body += _row(abmf, 0, 4e-8, kind="AR", legacy=width == 4)
    stream = StringIO(header + body)
    table = clk.clock_stations(stream)
    assert stream.read() == body
    assert table.attrs["reference_frame"] == frame
    assert table.attrs["declared_stations"] == 3
    assert table.attrs["version"] == float(version)
    assert table.attrs["time_system"] == "GPS"
    assert table.position.dims == ("station", "ECEF")
    assert table.position.attrs["units"] == "m"
    np.testing.assert_array_equal(table.ECEF, ["x", "y", "z"])
    np.testing.assert_array_equal(table.station, [abmf, kokb, kokv])
    np.testing.assert_array_equal(table.monument, ["97103M001", "40424M004", "40424M004"])
    np.testing.assert_array_equal(table.shared_monument, [False, True, True])
    np.testing.assert_array_equal(
        table.position.sel(station=abmf), [2919785.824, -5383744.920, 1774604.925]
    )
    assert table.position.sel(station=kokv, ECEF="z").item() == 2387814.088
    rx = clk.load_receiver_clocks(stream, stations=kokv)
    assert rx.station.item() == kokv
    xr.testing.assert_identical(clk.clock_stations(rx), table)
    sat, empty = clk.load_clock_products(stream, stations=[])
    assert not empty.bias.size
    xr.testing.assert_identical(clk.clock_stations(empty), table)
    xr.testing.assert_identical(sat, clk.load_clk(stream, include_auxiliary=True))
    with pytest.raises(ValueError, match="receiver clock dataset"):
        clk.clock_stations(sat)


def test_blanks_invalid_coordinates_and_full_width_identifier_are_distinct():
    records = [
        _station("ABMF", "12345678901234567890", [-1234567890, None, 0]),
        _station("TEST", "", [None, 0, "unreadable"]),
        _station("TEST", "", [None, None, 9876543210]),
    ]
    # As in the standard's example, the stated number can differ from
    # the actual row count. The header rows themselves are authoritative.
    text = _header("3.02", "     2", records)
    table = clk.clock_stations(StringIO(text))
    assert table.attrs["declared_stations"] == 2
    assert "reference_frame" not in table.attrs
    np.testing.assert_array_equal(table.station, ["ABMF", "TEST", "TEST"])
    np.testing.assert_array_equal(table.monument, ["12345678901234567890", "", ""])
    np.testing.assert_array_equal(table.shared_monument, [False, False, False])
    np.testing.assert_array_equal(
        table.position,
        [[-1234567.890, np.nan, 0], [np.nan, 0, np.nan], [np.nan, np.nan, 9876543.210]],
    )


def test_no_stations_and_invalid_metadata():
    empty = clk.clock_stations(StringIO("END OF HEADER\n"))
    assert empty.position.shape == (0, 3)
    assert empty.shared_monument.dtype == bool
    assert empty.station.dtype.kind == empty.monument.dtype.kind == "U"
    text = _header("3.00", "     1", [_station("", "", [0, 0, 0])])
    rx = clk.load_receiver_clocks(StringIO(text))
    with pytest.raises(ValueError, match="station header row 1"):
        clk.clock_stations(rx)
    del rx.attrs["solution_station_records"]
    with pytest.raises(ValueError, match="original CLK file"):
        clk.clock_stations(rx)


def test_station_header_persists_in_netcdf_and_compressed_clocks(tmp_path):
    pytest.importorskip("netCDF4")
    from rinexpy.netcdf import open_products, write_dataset

    records = [
        _station("ABMF", "97103M001", [2919785824, -5383744920, 1774604925]),
        _station("WSRT", "13506M005", [3828735571, 443305267, 5064884893]),
    ]
    text = _header("3.00", "     2    IGS20", records) + _row("WSRT", 0, 0, kind="AR", legacy=True)
    path = tmp_path / "clock.gz"
    path.write_bytes(gzip.compress(text.encode()))
    table = clk.clock_stations(path)
    assert table.attrs["filename"] == path.name
    rx = clk.load_receiver_clocks(path)
    file = tmp_path / "receiver.nc"
    write_dataset(rx, file, group="CLK")
    with open_products(file) as restored:
        xr.testing.assert_identical(table, clk.clock_stations(restored))
    table.to_netcdf(file, mode="w")
    xr.testing.assert_identical(table, xr.load_dataset(file))


def test_station_example_requires_both_identifiers_and_rejects_ambiguous_pairs():
    from benchmarks.compare_clock_stations import compare

    left = [
        _station("CHOF00JPN", "21788M001", [-3946217122, 3366689586, 3698971776], 9),
        _station("KOKB00USA", "40424M004", [0, 1, 2], 9),
        _station("WSRT00NLD", "", [0, 1, 2], 9),
        _station("ABMF00GLP", "97103M001", [0, 1, 2], 9),
        _station("ABMF10GLP", "97103M001", [0, 1, 2], 9),
        _station("TEST00USA", "00000M001", [0, None, 2], 9),
    ]
    right = [
        _station("ABMF", "97103M001", [0, 1, 2]),
        _station("KOKV", "40424M004", [0, 1, 2]),
        _station("WSRT", "", [0, 1, 2]),
        _station("TEST", "00000M001", [0, 1, 2]),
        _station("chof", "21788M001", [-3946217207, 3366689452, 3698971781]),
    ]
    a = clk.clock_stations(StringIO(_header("3.04", "     6", left)))
    b = clk.clock_stations(StringIO(_header("3.00", "     5", right)))
    with pytest.raises(ValueError, match="no unambiguous"):
        compare(a, b)
    matched = compare(a, b, site_code=True)
    assert matched.left_station.item() == "CHOF00JPN"
    assert matched.right_station.item() == "chof"
    np.testing.assert_allclose(matched.difference, [[85, 134, -5]], atol=1e-6)
    assert matched.distance.item() == pytest.approx(158.764, abs=0.0005)
