"""One-pass satellite and receiver CLK extraction."""

import gzip
from functools import partial
from io import StringIO

import numpy as np
import pytest
import xarray as xr

from rinexpy import clk

from .test_clk_records import _complete, _legacy_record, _product, _row


class _OneWay(StringIO):
    def seekable(self):
        return False

    def seek(self, *args):
        raise AssertionError("clock stream cannot be rewound")

    def read(self, size=-1):
        assert size > 0
        return super().read(size)


def _source(body):
    refs = "".join(f"{name:65}ANALYSIS CLK REF\n" for name in ["REF1", "REF2"])
    return (
        _product(body)
        .getvalue()
        .replace(" " * 65 + "END OF HEADER", refs + " " * 65 + "END OF HEADER")
    )


def _check_pair(text, **options):
    stream = _OneWay(text)
    satellites, receivers = clk.load_clock_products(stream, **options)
    assert not stream.closed and stream.tell() == len(text)
    tlim = options.get("tlim")
    expected_satellites = clk.load_clk(
        StringIO(text),
        tlim=tlim,
        use=options.get("use"),
        include_auxiliary=options.get("include_auxiliary", True),
    )
    expected_receivers = clk.load_receiver_clocks(
        StringIO(text),
        tlim=tlim,
        stations=options.get("stations"),
        types=options.get("types"),
    )
    xr.testing.assert_identical(satellites, expected_satellites)
    xr.testing.assert_identical(receivers, expected_receivers)
    return satellites, receivers


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("chunk", [7, 205, 1 << 19])
def test_filtered_clocks_keep_jump_order_and_whole_file_station_list(monkeypatch, legacy, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    row = partial(_row, legacy=legacy, sigma=5e-12)
    site = "ABMF" if legacy else "ABMF00GLP"
    body = row(site, 0, 1e-8, kind="AR")
    body += row("E01", 0, 2e-5)
    body += row("G01", 0, 3e-5)
    body += row(site, 0, 4e-8, kind="DR")
    body += row("G01", 0, 5e-5)
    body += row("GPST", 0, 6e-8, kind="AR")
    body += row(site, 0, 7e-8, kind="AR")
    body += row("WAB2", 5, 8e-8, kind="CR")
    body += row("G02", 5, 9e-5)
    body += row("DR00", 5, 1e-8, kind="DR")
    text = _source(body)
    satellites, receivers = _check_pair(text, use="G")
    np.testing.assert_array_equal(satellites.sv, ["G01", "G02"])
    assert satellites.bias[0, 0].item() == 5e-5
    assert satellites.attrs["stations"] == [site, "GPST", "WAB2"]
    assert "reference_records" not in satellites.attrs
    assert len(receivers.attrs["reference_records"].splitlines()) == 2
    np.testing.assert_array_equal(receivers.station, [site, site, "GPST", site, "WAB2", "DR00"])
    epoch = ("2024-04-09T00:00:00",) * 2
    sat, rx = _check_pair(
        text, use="E", stations=site, types="AR", tlim=epoch, include_auxiliary=False
    )
    assert sat.attrs["stations"] == satellites.attrs["stations"]
    assert list(sat.data_vars) == ["bias"]
    assert sat.bias.item() == 2e-5
    np.testing.assert_array_equal(rx.bias, [1e-8, 7e-8])
    np.testing.assert_array_equal(rx.bias_sigma, [5e-12] * 2)
    assert rx.repeated_epoch.all().item()
    assert rx.attrs["stations"] == [site]


@pytest.mark.parametrize("chunk", [7, 198, 1 << 19])
def test_derivatives_and_mixed_formats_on_one_way_streams(monkeypatch, chunk):
    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    body = _legacy_record("G01", 0, [1e-4, 2e-11, -3e-14, 1e-15, None, 8e-19])
    body += _complete("ABMF00GLP", 0, [4e-8, 1e-12, -2e-13, 4e-15], kind="AR")
    body += _row("G01", 0, np.nan)
    body += "CR ABMF 2024 04 09 00 00 05.000000001 1 3.25D-08\n"
    body += _row("GPST", 5, 0, kind="DR", legacy=True).rstrip()
    text = _source(body)
    sat, rx = _check_pair(text)
    assert sat.rate.item() == -3e-14
    assert sat.acceleration_sigma.item() == 8e-19
    assert rx.rate[0].item() == -2e-13
    np.testing.assert_array_equal(rx.bias, [4e-8, 3.25e-8, 0])
    sat, rx = _check_pair(text, types=["AR", "CR"], stations=["ABMF"], include_auxiliary=False)
    assert list(sat.data_vars) == ["bias"]
    assert rx.time.values[0] == np.datetime64("2024-04-09T00:00:05.000000001")


@pytest.mark.parametrize("body", ["", _row("G01", 0, 1e-4), _row("ABMF", 0, 2e-8, kind="AR")])
def test_one_or_both_products_empty(body):
    text = _source(body)
    _check_pair(text)
    _check_pair(text, use="C", stations=[])
    _check_pair(text, types=[])


def test_mixed_record_classifier_runs_once_per_block(monkeypatch):
    body = (_row("E01", 0, 1e-4) + _row("G01", 0, 2e-4) + _row("ABMF", 0, 2e-8, kind="AR")) * 50
    calls = []

    def scan(rows, start):
        calls.append((rows.shape[0], start))
        return rows[:, 1] == ord("S")

    monkeypatch.setattr(clk._native, "scan_clk_rows", scan)
    sat, rx = clk.load_clock_products(_product(body), use="G")
    assert calls == [(150, 13)]
    assert sat.bias.item() == 2e-4
    assert rx.bias.size == 50
    assert rx.repeated_epoch.all().item()


def test_combined_clock_compression_and_selection_errors(tmp_path):
    path = tmp_path / "daily.clk.gz"
    body = _row("G01", 0, 3e-5) + _row("GPST", 0, 0, kind="AR")
    path.write_bytes(gzip.compress(_source(body).encode()))
    sat, rx = clk.load_clock_products(path)
    assert sat.attrs["filename"] == rx.attrs["filename"] == path.name
    xr.testing.assert_identical(sat, clk.load_clk(path, include_auxiliary=True))
    xr.testing.assert_identical(rx, clk.load_receiver_clocks(path))
    with pytest.raises(ValueError, match="AR, CR or DR"):
        clk.load_clock_products(path, types="AS")
    with pytest.raises(ValueError, match="END OF HEADER"):
        clk.load_clock_products(StringIO(body))


@pytest.mark.parametrize("all_analysis", [False, True])
@pytest.mark.parametrize("chunk", [13, 1 << 19])
def test_station_labels_and_repeats_match_independent_groups(monkeypatch, all_analysis, chunk):
    from collections import Counter

    monkeypatch.setattr(clk, "_CLOCK_CHUNK_SIZE", chunk)
    rng = np.random.default_rng(54321)
    labels = ["ABMF", "ABMF00GLP", "abmf", "ABM1", "XYZ1", "XYZ100USA"]
    kinds = ["AR"] if all_analysis else ["AR", "CR", "DR"]
    records = [
        ("ABMF", "AR", 9),
        ("ABMF00GLP", "AR", 9),
        ("ABMF", "AR", 9),
        ("abmf", "AR", 9),
        ("ABMF", "AR", 9),
    ]
    records.extend(
        (labels[int(site)], kinds[int(kind)], int(epoch))
        for site, kind, epoch in zip(
            rng.integers(len(labels), size=256),
            rng.integers(len(kinds), size=256),
            rng.integers(30, size=256),
            strict=True,
        )
    )
    lines = []
    for i, (station, kind, second) in enumerate(records):
        if i % 11 == 0:
            lines.append(f"{kind} {station} 2024 04 09 00 00 {second}.000000 1 {i}\n")
        else:
            legacy = len(station) <= 4 and bool(i % 2)
            lines.append(_row(station, second, i, kind=kind, legacy=legacy))
    receiver = clk.load_receiver_clocks(_product("".join(lines)))
    counts = Counter(records)
    expected = [counts[row] > 1 for row in records]
    np.testing.assert_array_equal(receiver.repeated_epoch, expected)
    np.testing.assert_array_equal(receiver.station, [row[0] for row in records])
    np.testing.assert_array_equal(receiver.clock_type, [row[1] for row in records])
    np.testing.assert_array_equal(receiver.bias, np.arange(len(records)))
    assert receiver.attrs["stations"] == sorted(labels)
