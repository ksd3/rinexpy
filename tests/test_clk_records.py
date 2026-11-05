"""Clock product record validation and exact epochs."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import clk
from rinexpy.clk import load_clk


def _product(body: str) -> StringIO:
    header = f"{'3.04                 C                    M':65}RINEX VERSION / TYPE\n"
    header += f"{'The next END OF HEADER terminates the header':65}COMMENT\n"
    header += f"{'   GPS':65}TIME SYSTEM ID\n{'':65}END OF HEADER\n"
    return StringIO(header + body)


def test_nonfinite_and_unrepresentable_records_do_not_replace_valid_bias():
    product = _product("""\
AS G01 2024 03 14 00 00 00.000000 1 1.0d-04
AS G01 2024 03 14 00 00 00.000000 1 nan
AS G01 2024 03 14 00 00 00.000000 1 -Inf
AS G01 2024 03 14 00 00 00.000000 1 1.0E+999
AS G02 2024 03 14 00 00 00.000000 1 inf
AS G02 2024 03 14 00 00 01.00000000x 1 2
AS G02 2500 03 14 00 00 00.000000 1 3
AS G02 1000000000000000 03 14 00 00 00.000000 1 4
AS E03 2024 03 14 00 00 00.000000 1 0
""")
    ds = load_clk(product)
    assert ds.attrs["time_system"] == "GPS"
    np.testing.assert_array_equal(ds.sv, ["E03", "G01"])
    np.testing.assert_array_equal(ds.bias, [[0.0, 1e-4]])


def test_fractional_seconds_are_never_reinterpreted_as_microseconds():
    product = _product("""\
AS G01 2024 03 14 00 00 00.000000001 1 1
AS G01 2024 03 14 00 00 00.0000001 1 2
AS G01 2024 03 14 00 00 00.000001 1 3
""")
    times = np.datetime64("2024-03-14") + np.array([1, 100, 1000], "timedelta64[ns]")
    ds = load_clk(product)
    np.testing.assert_array_equal(ds.time, times)
    exact = load_clk(product, tlim=("2024-03-14T00:00:00.000000001001", times[1]))
    assert exact.bias.item() == 2.0


def _row(name, second, value, *, kind="AS", legacy=False, exponent="E", sigma=None):
    stamp = f"2024 04 09 00 00 {second:02}.000000"
    count = 1 if sigma is None else 2
    data = f"{value:19.12E}"
    if sigma is not None:
        data += f"  {sigma:19.12E}"
    data = data.replace("E", exponent)
    return f"{kind} {name:{4 if legacy else 9}} {stamp} {count:2}   {data:50}\n"


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("exponent", ["E", "D", "d"])
def test_uniform_blocks_across_epoch_and_duplicate_boundaries(monkeypatch, legacy, exponent):
    from functools import partial

    row = partial(_row, legacy=legacy, exponent=exponent)
    first = "WAB2" if legacy else "WAB200CHE"
    last = "BRUX" if legacy else "BRUX00BEL"
    body = "".join(
        [
            row(first, 0, 1e-8, kind="AR", sigma=3e-13),
            row("E02", 0, -2.3e-4, sigma=2e-11),
            row("G01", 0, 1e-4),
            row("G01", 0, -5e-5),
            row("G02", 5, 4e-4),
            row("G01", 5, 2e-4),
            row("E02", 0, 2e-4),
            row(last, 10, -1e-5, kind="CR"),
            row("R01", 10, 7e-4),
        ]
    )
    expected = load_clk(_product(body))
    np.testing.assert_array_equal(expected.sv, ["E02", "G01", "G02", "R01"])
    np.testing.assert_array_equal(
        expected.bias,
        [
            [2e-4, -5e-5, np.nan, np.nan],
            [np.nan, 2e-4, 4e-4, np.nan],
            [np.nan, np.nan, np.nan, 7e-4],
        ],
    )
    for size in [13, len(body) // 3, len(body) // 3 - 1]:
        monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", size)
        xr.testing.assert_identical(load_clk(_product(body)), expected)
        epoch = ("2024-04-09T00:00:05",) * 2
        selected = load_clk(_product(body), use="GE", tlim=epoch)
        np.testing.assert_array_equal(selected.sv, ["G01", "G02"])
        np.testing.assert_array_equal(selected.bias, [[2e-4, 4e-4]])
        assert selected.attrs["stations"] == [last, first]
        empty = load_clk(_product(body), use="I")
        assert empty.bias.shape == (0, 0)
        assert empty.attrs["stations"] == [last, first]


def test_mixed_and_damaged_blocks_keep_the_correct_satellite(monkeypatch):
    first = _row("G02", 0, 1e-4)
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", len(first) - 2)
    body = first
    body += "AS E12 2024 04 09 00 00 05.125000 1 -1.2e-4\n"
    body += _row("G02", 0, np.nan)
    body += _row("G02", 0, np.inf)
    body += _row("G02", 0, 8e-4).replace("2024", "2500")
    body += _row("C09", 5, -3.2e-4, legacy=True)
    body += _row("E12", 10, 1e-5).rstrip()
    ds = load_clk(_product(body))
    np.testing.assert_array_equal(ds.sv, ["C09", "E12", "G02"])
    np.testing.assert_array_equal(
        ds.bias,
        [
            [np.nan, np.nan, 1e-4],
            [-3.2e-4, np.nan, np.nan],
            [np.nan, -1.2e-4, np.nan],
            [np.nan, 1e-5, np.nan],
        ],
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_orphan_sigma_never_supplies_a_clock_correction(legacy):
    entry = _row("G08", 5, 0.0025, legacy=legacy, sigma=1e-11)
    start = 40 if legacy else 45
    damaged = entry[:start] + " " * 19 + entry[start + 19 :]
    ds = load_clk(_product(entry + damaged + damaged.replace("G08", "G09")))
    np.testing.assert_array_equal(ds.sv, ["G08"])
    assert ds.bias.item() == 0.0025


def _complete(name, second, values, *, kind="AS", legacy=False):
    primary = _row(name, second, values[0], sigma=values[1], kind=kind, legacy=legacy)
    count = 36 if legacy else 41
    primary = primary[:count] + str(len(values)) + primary[count + 1 :]
    continuation = "   " + "  ".join(
        f"{value:19.12E}" if value is not None else " " * 19 for value in values[2:]
    )
    return primary + continuation + "\n"


@pytest.mark.parametrize("legacy", [False, True])
def test_auxiliary_clock_reports_do_not_fill_missing_epochs(legacy):
    body = _row("G01", 0, 1e-4, legacy=legacy, sigma=2e-13, exponent="D")
    body += _row("G01", 5, 1.1e-4, legacy=legacy, exponent="D")
    body += _row("G01", 10, 1.2e-4, legacy=legacy, sigma=0, exponent="D")
    ds = load_clk(_product(body), include_auxiliary=True)
    xr.testing.assert_identical(ds[["bias"]], load_clk(_product(body)))
    np.testing.assert_array_equal(ds.bias_sigma[:, 0], [2e-13, np.nan, 0])
    assert ds.bias_sigma.units == "s"
    for field in ("rate", "rate_sigma", "acceleration", "acceleration_sigma"):
        assert np.isnan(ds[field]).all()
    assert ds.rate.units == "s/s"
    assert ds.acceleration_sigma.units == "s/s^2"
    empty = load_clk(_product(body), include_auxiliary=True, use="C")
    assert set(empty.data_vars) == set(ds.data_vars)
    assert empty.sizes == {"time": 0, "sv": 0}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("chunk", [9, 94, 512 * 1024])
def test_clock_continuations_and_sibling_records(monkeypatch, legacy, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    body = _complete("G01", 0, [4e-6, 0, 1e-12, 2e-14, -8e-19, 5e-20], legacy=legacy)
    body += _complete("G01", 5, [5e-6, 6e-13, -1e-12, 0], legacy=legacy)
    body += _complete("G01", 10, [4e-6, 0, None, 9e-15, 8e-19, 2e-20], legacy=legacy)
    body += "AS G01 2024 04 09 00 00 15.000000 4 7.0D-6 bad\n   2e-12 9e-14\n"
    body += "AS G01 2024 04 09 00 00 20.000000 6 8.0D-6 8e-14\n"
    body += _row("G01", 25, 1e-5, legacy=legacy)
    ds = load_clk(_product(body), include_auxiliary=True)
    xr.testing.assert_identical(ds[["bias"]], load_clk(_product(body)))
    np.testing.assert_array_equal(ds.bias[:, 0], [4e-6, 5e-6, 4e-6, 7e-6, 8e-6, 1e-5])
    np.testing.assert_array_equal(ds.bias_sigma[:, 0], [0, 6e-13, 0, np.nan, 8e-14, np.nan])
    np.testing.assert_array_equal(ds.rate[:, 0], [1e-12, -1e-12, np.nan, 2e-12, np.nan, np.nan])
    np.testing.assert_array_equal(ds.rate_sigma[:, 0], [2e-14, 0, 9e-15, 9e-14, np.nan, np.nan])
    np.testing.assert_array_equal(
        ds.acceleration[:, 0], [-8e-19, np.nan, 8e-19, np.nan, np.nan, np.nan]
    )
    np.testing.assert_array_equal(
        ds.acceleration_sigma[:, 0], [5e-20, np.nan, 2e-20, np.nan, np.nan, np.nan]
    )


@pytest.mark.parametrize("chunk", [84, 512 * 1024])
def test_last_valid_clock_row_replaces_all_uncertainties(monkeypatch, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    body = _complete("E11", 0, [-4e-4, 3e-12, 5e-9, 3e-15])
    body += _row("E11", 0, -4.1e-4)
    body += _row("E11", 0, np.nan, sigma=3e-15)
    ds = load_clk(_product(body), include_auxiliary=True)
    assert ds.bias.item() == -4.1e-4
    assert np.isnan(ds.bias_sigma.item())
    assert np.isnan(ds.rate.item())


@pytest.mark.parametrize("chunk", [1, 512 * 1024])
def test_sparse_receiver_clock_types_jumps_and_missing_derivatives(monkeypatch, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    body = _complete("WSRT00NLD", 0, [-4e-5, 3e-13, 1e-12, 0], kind="AR")
    body += _row("WSRT", 0, -2e-5, kind="AR")
    body += _row("G09", 0, 9e-4)
    body += _row("WSRT00NLD", 0, 3e-6, kind="CR")
    body += _row("WSRT00NLD", 0, -3e-5, kind="AR", sigma=2e-13)
    body += "DR WSRT00NLD 2024 04 09 00 00 10.123456 1 1e-5\n"
    body += "MS G09 2024 04 09 00 00 10.123456 1 1e-4\n"
    body += "AR OUTSIDE 2024 04 09 00 00 10.123456 1 NaN\n"
    ds = clk.load_receiver_clocks(_product(body))
    assert ds.sizes == {"record": 5}
    assert ds.attrs["stations"] == ["WSRT", "WSRT00NLD"]
    np.testing.assert_array_equal(ds.clock_type, ["AR", "AR", "CR", "AR", "DR"])
    np.testing.assert_array_equal(ds.repeated_epoch, [True, False, False, True, False])
    np.testing.assert_array_equal(ds.bias, [-4e-5, -2e-5, 3e-6, -3e-5, 1e-5])
    np.testing.assert_array_equal(ds.bias_sigma, [3e-13, np.nan, np.nan, 2e-13, np.nan])
    np.testing.assert_array_equal(ds.rate, [1e-12, np.nan, np.nan, np.nan, np.nan])
    assert ds.time.values[-1] == np.datetime64("2024-04-09T00:00:10.123456")
    assert ds.attrs["time_system"] == "GPS"
    jump = clk.load_receiver_clocks(
        _product(body), types={"DR", "AR"}, tlim=("2024-04-09T00:00:10.123456",) * 2
    )
    assert jump.bias.item() == 1e-5
    assert jump.clock_type.item() == "DR"


@pytest.mark.parametrize("legacy", [True, False])
def test_fixed_receiver_selection_preserves_source_order_and_shorthand(legacy):
    long = "BRUX" if legacy else "WSRT00NLD"
    body = _row(long, 0, 1e-6, kind="AR", legacy=legacy, sigma=4e-13)
    body += _row("WSRT", 0, 2e-6, kind="AR", legacy=legacy, sigma=3e-13)
    body += _row("G01", 0, 9e-4, legacy=legacy)
    body += _row("WSRT", 5, -2e-6, kind="CR", legacy=legacy)
    body += _row("WSRT", 0, 3e-6, kind="AR", legacy=legacy)
    ds = clk.load_receiver_clocks(_product(body))
    np.testing.assert_array_equal(ds.station, [long, "WSRT", "WSRT", "WSRT"])
    np.testing.assert_array_equal(ds.clock_type, ["AR", "AR", "CR", "AR"])
    np.testing.assert_array_equal(ds.repeated_epoch, [False, True, False, True])
    keep = clk.load_receiver_clocks(_product(body), stations="WSRT", types="AR")
    np.testing.assert_array_equal(keep.bias, [2e-6, 3e-6])
    np.testing.assert_array_equal(keep.bias_sigma, [3e-13, np.nan])
    assert keep.attrs["stations"] == ["WSRT"]
    assert clk.load_receiver_clocks(_product(body), stations=[long], types="CR").bias.size == 0
    assert clk.load_receiver_clocks(_product(body), stations=[]).time.dtype == "datetime64[ns]"
    assert clk.load_receiver_clocks(_product(body), types=[]).sizes == {"record": 0}
    with pytest.raises(ValueError, match="AR, CR or DR"):
        clk.load_receiver_clocks(_product(body), types="AS")


def test_receiver_time_system_and_reference_intervals_survive_netcdf(tmp_path):
    pytest.importorskip("netCDF4")
    from rinexpy.netcdf import open_products, write_dataset

    lines = [
        f"{'     1 2024 04 09 00 00 00.000000':65}# OF CLK REF",
        f"{'SITE00USA 11111M001':65}ANALYSIS CLK REF",
        f"{'     1 2024 04 09 12 00 00.000000':65}# OF CLK REF",
        f"{'SITE00AUS 22222M001':65}ANALYSIS CLK REF",
    ]
    src = f"{'3.04                 C                    M':65}RINEX VERSION / TYPE\n"
    src += f"{'   GLO':65}TIME SYSTEM ID\n" + "\n".join(lines)
    src += f"\n{'':65}END OF HEADER\n"
    src += _row("SITE00USA", 0, 1e-5, kind="AR")
    src += _row("SITE00USA", 0, 3e-5, kind="AR")
    ds = clk.load_receiver_clocks(StringIO(src))
    assert ds.attrs["time_system"] == "GLO"
    assert ds.time.values[0] == np.datetime64("2024-04-09T00:00:00")
    assert ds.attrs["reference_records"].splitlines() == lines
    path = write_dataset(ds, tmp_path / "stations.nc", group="CLK")
    with open_products(path) as loaded:
        xr.testing.assert_identical(loaded, ds)


@pytest.mark.parametrize("chunk", [19, 512 * 1024])
@pytest.mark.parametrize("legacy", [False, True])
def test_clock_time_scans_check_representatives_and_recover_sibling_values(
    monkeypatch, chunk, legacy
):
    from functools import partial

    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    row = partial(_row, legacy=legacy)
    body = row("WAB2", 0, 8e-6, kind="AR")
    body += row("G01", 20, -4e-5)
    body += row("E01", 5, np.nan)
    body += row("G01", 5, 9e-5)
    body += row("G01", 10, np.inf)
    body += row("G01", 15, 7e-5).replace("2024", "2500")
    body += row("E01", 25, 2e-5)
    body += row("G01", 20, 9e-5)
    source = _product(body)
    day = np.datetime64("2024-04-09")
    expected = day + np.array([5, 20, 25], "timedelta64[s]")
    np.testing.assert_array_equal(clk.clktime(source), expected)
    for systems in [None, "G", {"E"}, "J"]:
        scan = clk.clktime(source, use=systems)
        assert scan.dtype == "datetime64[ns]"
        np.testing.assert_array_equal(scan, load_clk(source, use=systems).time.values)
    exact = ("2024-04-09T00:00:20.000000000001Z", "2024-04-09T00:00:25Z")
    np.testing.assert_array_equal(clk.clktime(source, tlim=exact), expected[-1:])
    assert clk.clktime(source, tlim=exact, use="G").size == 0
    assert not source.closed


def test_clock_time_scan_does_not_build_a_grid(monkeypatch):
    def fail(*_):
        pytest.fail("a timestamp scan must not allocate the dense satellite grid")

    monkeypatch.setattr(clk, "_clock_grid", fail)
    body = _row("G01", 5, 9e-5) + _row("E01", 5, 1e-4) + _row("G01", 10, 1e-4)
    assert clk.clktime(_product(body)).size == 2
    assert clk.clktime(_product(_row("WSRT", 0, 1e-3, kind="AR"))).size == 0


def test_general_clock_time_scan_uses_no_dense_loader(monkeypatch):
    import rinexpy as rp
    from rinexpy import api

    source = _product(_row("G01", 0, 1e-3) + _row("E07", 1, 1e-4))
    expected = rp.clktime(source)
    monkeypatch.setattr(api, "load_clk", lambda *_args: pytest.fail("loaded entire clock grid"))
    precise = rp.gettime(source, precise=True)
    np.testing.assert_array_equal(precise.time, expected)
    assert precise.dtype == np.dtype("datetime64[ns]")
    assert rp.gettime(source).dtype == np.dtype("datetime64[us]")


@pytest.mark.parametrize("chunk", [20, 200, 570, 512 * 1024])
def test_ordered_grid_across_partial_epochs_and_optional_sigmas(monkeypatch, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    names = ["E02", "G03", "R04"]
    values = np.arange(27).reshape(9, 3)
    body = "".join(
        _row(name, i * 5, float(value), sigma=1e-11 if i == 3 else None)
        for i, row in enumerate(values)
        for name, value in zip(names, row, strict=True)
    )
    full = load_clk(_product(body), include_auxiliary=True)
    np.testing.assert_array_equal(full.sv, names)
    np.testing.assert_array_equal(full.bias, values)
    sigma = np.full(values.shape, np.nan)
    sigma[3] = 1e-11
    np.testing.assert_array_equal(full.bias_sigma, sigma)
    assert full.rate.isnull().all()
    assert full.acceleration_sigma.isnull().all()
    xr.testing.assert_identical(load_clk(_product(body)).bias, full.bias)


@pytest.mark.parametrize("second_name", ["E02", "G04", "R01"])
def test_equal_satellite_counts_do_not_guarantee_matching_labels(second_name):
    body = _row("E02", 0, 1) + _row("G03", 0, 2)
    body += _row("E02", 5, 3, sigma=1e-13) + _row(second_name, 5, 4)
    ds = load_clk(_product(body), include_auxiliary=True)
    np.testing.assert_array_equal(ds.sv, sorted({"E02", "G03", second_name}))
    assert ds.bias.sel(sv=second_name).values[1] == 4
    assert np.isnan(ds.bias.sel(sv="G03").values[1])
    assert np.isnan(ds.bias_sigma.sel(sv=second_name).values[1])


@pytest.mark.parametrize("legacy", [True, False])
def test_receiver_filters_validate_only_requested_records(monkeypatch, legacy):
    body = _row("G03", 0, np.nan, legacy=legacy)
    body += _row("ABMF", 0, -0.25, kind="AR", legacy=legacy)
    body += _row("BRUX", 0, np.inf, kind="AR", legacy=legacy)
    body += _row("ABMF", 5, 0.02, kind="DR", legacy=legacy, sigma=0.001)
    body += _row("ABMF", 5, -0.23, kind="AR", legacy=legacy)
    body += _row("ABMF", 5, -0.22, kind="AR", legacy=legacy)
    body += _row("G01", 5, 0.1, legacy=legacy)
    body += _row("ABMF", 10, np.inf, kind="CR", legacy=legacy)
    body += _row("ABMF", 10, -0.21, kind="AR", legacy=legacy)

    def unexpected(*args):
        pytest.fail("unselected AS records and other sites must not force scalar decoding")

    monkeypatch.setattr(clk, "_loose_clocks", unexpected)
    kwargs = {"stations": ["ABMF", "ABSENT"], "types": ["AR", "DR"]}
    tags = ("2024-04-09T00:00:05", "2024-04-09T00:00:10")
    ds = clk.load_receiver_clocks(_product(body), tlim=tags, **kwargs)
    np.testing.assert_array_equal(ds.clock_type, ["DR", "AR", "AR", "AR"])
    np.testing.assert_array_equal(ds.bias, [0.02, -0.23, -0.22, -0.21])
    np.testing.assert_array_equal(ds.bias_sigma, [0.001, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(ds.repeated_epoch, [False, True, True, False])
    assert ds.attrs["stations"] == ["ABMF"]
    assert not clk.load_receiver_clocks(_product(body), stations="ABMF ").bias.size


def test_receiver_free_format_padded_name_matches_exact_selector():
    row = _row("WSRT", 0, 2e-6, kind="AR").replace("WSRT     ", "     WSRT")
    ds = clk.load_receiver_clocks(_product(row), stations="WSRT")
    assert ds.station.item() == "WSRT"
    assert ds.bias.item() == 2e-6


def test_station_metadata_unifies_repeated_ids_across_record_widths(monkeypatch):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", 16)
    body = _row("WSRT", 0, 1, kind="AR", legacy=True) * 3
    body += _row("WSRT", 0, 1, kind="CR")
    body += _row("WSRT00NLD", 0, 1, kind="AR")
    body += "AR WSRT 2024 04 09 00 00 20.000000 1 1.0\n"
    body += _row("ABMF", 10, 1, kind="CR", legacy=True)
    body += _row("ZIMM", 10, 1, kind="DR", legacy=True)
    body += _row("E03", 5, -0.01)
    ds = load_clk(_product(body), use="G")
    assert ds.bias.shape == (0, 0)
    assert ds.attrs["stations"] == ["ABMF", "WSRT", "WSRT00NLD"]


def _legacy_record(name, second, values, *, kind="AS"):
    primary = _row(name, second, values[0], sigma=values[1], kind=kind, legacy=True)
    # Clock 3.00 and 3.02, Table A16. I3 count and one-space separators.
    primary = primary[:34] + f"{len(values):3}   " + primary[40:59] + " " + primary[61:80]
    fields = [f"{v:19.12E}" if v is not None else " " * 19 for v in values[2:]]
    return primary + "\n" + (" ".join(fields) + "\n" if fields else "")


@pytest.mark.parametrize("chunk", [7, 80, 512 * 1024])
def test_legacy_clock_continuations_begin_in_the_first_column(monkeypatch, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    body = _legacy_record("G01", 0, [1e-4, 2e-12, -1e-13, 4e-15, None, 8e-19])
    body += _legacy_record("G01", 5, [5e-4, 0, None, 2e-14, -8e-19, 5e-20])
    body += _legacy_record("ABMF", 5, [1e-8, 1e-12, -3e-14, 0], kind="AR")
    body += _legacy_record("G01", 10, [3e-4, -2e-12, 1.2e-13])
    assert body.splitlines()[1].startswith("-")
    ds = load_clk(_product(body), include_auxiliary=True)
    np.testing.assert_array_equal(ds.bias_sigma[:, 0], [2e-12, 0, -2e-12])
    np.testing.assert_array_equal(ds.rate[:, 0], [-1e-13, np.nan, 1.2e-13])
    np.testing.assert_array_equal(ds.rate_sigma[:, 0], [4e-15, 2e-14, np.nan])
    np.testing.assert_array_equal(ds.acceleration[:, 0], [np.nan, -8e-19, np.nan])
    np.testing.assert_array_equal(ds.acceleration_sigma[:, 0], [8e-19, 5e-20, np.nan])
    receiver = clk.load_receiver_clocks(_product(body), stations="ABMF")
    assert receiver.rate.item() == -3e-14
    assert receiver.rate_sigma.item() == 0


@pytest.mark.parametrize("padding", [0, 1, 10])
def test_legacy_single_space_clk_sigmas_use_the_fixed_reader(monkeypatch, padding):
    def compact(name, second, value, sigma, kind="AS"):
        row = _legacy_record(name, second, [value, sigma], kind=kind)
        assert len(row.rstrip("\n")) == 79
        return row.rstrip("\n").replace("E", "e") + " " * padding + "\n"

    body = compact("GPST", 0, 3.919071724033e-9, 0, "AR")
    body += compact("ABMF", 0, -4.212971713433e-4, 4.362864090350e-11, "AR")
    body += compact("G01", 0, 1.787540274487e-4, 1.806894063290e-11)
    body += compact("G01", 30, 1.787540274488e-4, -1.123456789123e-11)

    def unexpected(*args):
        pytest.fail("79-column RINEX Clock 3.00 rows must use the batch decoder")

    monkeypatch.setattr(clk, "_loose_clocks", unexpected)
    ds = load_clk(_product(body), include_auxiliary=True)
    np.testing.assert_array_equal(ds.bias_sigma[:, 0], [1.806894063290e-11, -1.123456789123e-11])
    receivers = clk.load_receiver_clocks(_product(body))
    np.testing.assert_array_equal(receivers.station, ["GPST", "ABMF"])
    np.testing.assert_array_equal(receivers.bias_sigma, [0, 4.362864090350e-11])
    np.testing.assert_array_equal(receivers.bias, [3.919071724033e-9, -4.212971713433e-4])


def test_mixed_legacy_sigma_spacing_never_loses_the_sign():
    first = _legacy_record("G01", 0, [2e-6, -2e-13])
    second = _row("G01", 5, 3e-6, legacy=True, sigma=-8e-11)
    body = first.rstrip("\n").ljust(len(second) - 1) + "\n" + second
    ds = load_clk(_product(body), include_auxiliary=True)
    np.testing.assert_array_equal(ds.bias_sigma[:, 0], [-2e-13, -8e-11])


@pytest.mark.parametrize("read", [load_clk, clk.clktime, clk.load_receiver_clocks, clk.stitch_clk])
@pytest.mark.parametrize(
    "first",
    [
        f"{'     3.05           OBSERVATION DATA    G':60}RINEX VERSION / TYPE",
        f"{'     2.11           G':60}RINEX VERSION / TYPE",
        f"{'     4.00           NAVIGATION DATA     M':60}RINEX VERSION / TYPE",
        f"{'     3.05           METEOROLOGICAL DATA':60}RINEX VERSION / TYPE",
        f"{'     1.00           IONOSPHERE MAPS':60}IONEX VERSION / TYPE",
        "#dP2024  4  9  0  0  0.00000000       1 ORBIT IGS20 FIT TEST",
    ],
)
def test_direct_clock_readers_reject_incompatible_products(read, first):
    text = first + f"\n{'':60}END OF HEADER\n" + _row("G01", 0, 2e-7)
    with pytest.raises(ValueError, match="RINEX clock"):
        read(StringIO(text))


def test_incomplete_clock_header_does_not_disguise_missing_samples():
    header = f"{'     3.00           C':60}RINEX VERSION / TYPE\n"
    with pytest.raises(ValueError, match="END OF HEADER"):
        load_clk(StringIO(header + _row("G01", 0, 1e-4)))
    with pytest.raises(ValueError, match="version"):
        load_clk(StringIO(header.replace("3.00", " NaN") + f"{'':60}END OF HEADER\n"))


def test_unlabelled_legacy_clock_streams_and_station_only_products():
    body = f"{'GPS':60}TIME SYSTEM ID\n{'':60}END OF HEADER\n"
    body += _row("ABMF", 0, 3e-6, kind="AR", legacy=True)
    assert not clk.clktime(StringIO(body)).size
    assert load_clk(StringIO(body)).attrs["stations"] == ["ABMF"]
    assert clk.load_receiver_clocks(StringIO(body)).bias.item() == 3e-6


@pytest.mark.parametrize("legacy", [False, True])
def test_many_fixed_clock_epochs_keep_exact_microseconds_across_dates(monkeypatch, legacy):
    # The selected runs span the first and last representable whole
    # microseconds, both sides of 1970, leap days and single digit fields.
    from datetime import datetime

    dates = [
        datetime(1677, 9, 21, 0, 12, 43, 145225),
        datetime(1969, 12, 31, 23, 59, 59, 999999),
        datetime(1970, 1, 1),
        datetime(2000, 2, 29, 0, 0, 1),
        datetime(2262, 4, 11, 23, 47, 16, 854775),
    ]
    dates += [datetime(2024, 4, 9, 0, i // 60, i % 60, i * 5011) for i in range(128)]
    rows = []
    for i, dt in enumerate(dates):
        stamp = dt.strftime("%Y %m %d %H %M %S.%f")
        if legacy:
            stamp = (
                f"{dt.year:4} {dt.month:2} {dt.day:2} {dt.hour:2} {dt.minute:2} "
                f"{dt.second:2}.{dt.microsecond:06}"
            )
        for label, kind in [("G01", "AS"), ("WSRT", "AR")]:
            row = _row(label, 0, i, kind=kind, legacy=legacy)
            rows.append(row.replace("2024 04 09 00 00 00.000000", stamp))
    product = _product("".join(rows))

    def unexpected(*args):
        raise AssertionError("valid F9.6 timestamps should stay on the fixed-width path")

    monkeypatch.setattr(clk, "_loose_clocks", unexpected)
    sat, rx = clk.load_clock_products(product)
    expected = np.array(dates, dtype="datetime64[ns]")
    np.testing.assert_array_equal(sat.time, np.sort(expected))
    np.testing.assert_array_equal(clk.clktime(product), np.sort(expected))
    np.testing.assert_array_equal(sat.bias.values[:, 0], np.argsort(expected))
    np.testing.assert_array_equal(rx.time, expected)
    np.testing.assert_array_equal(rx.bias, np.arange(len(dates)))


@pytest.mark.parametrize(
    "stamp",
    [
        "1677 09 21 00 12 43.145224",
        "2262 04 11 23 47 16.854776",
        "1900 02 29 00 00 00.000000",
        "2024 04 09 00 00 60.000000",
        "2024 04 09 00 00   .000000",
        "2024 04 09 00 00 00.00000X",
        "2024 04 09 00 00 00X000000",
        "2024-04 09 00 00 00.000000",
    ],
)
def test_invalid_fixed_epoch_never_wraps_or_replaces_its_neighbor(stamp):
    body = "".join(_row("G01", i, i) for i in range(30))
    body += _row("G01", 0, 99).replace("2024 04 09 00 00 00.000000", stamp)
    ds = clk.load_clk(_product(body))
    np.testing.assert_array_equal(ds.bias.values[:, 0], np.arange(30))
    np.testing.assert_array_equal(ds.time, clk.clktime(_product(body)))


def test_many_nonstandard_fractional_epochs_keep_tenths_of_microseconds():
    # One less integer digit and one extra fractional digit retain the
    # same record width. Do not round these labels to F9.6.
    body = "".join(_row("G01", 0, i).replace("00.000000", f"0.{i:07}") for i in range(24))
    expected = np.datetime64("2024-04-09") + np.arange(24) * np.timedelta64(100, "ns")
    np.testing.assert_array_equal(load_clk(_product(body)).time, expected)
    np.testing.assert_array_equal(clk.clktime(_product(body)), expected)
