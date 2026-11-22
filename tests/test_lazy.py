"""Check that building and slicing a deferred dataset leaves other days off workers."""

from __future__ import annotations

import sys

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import lazy
from rinexpy.tools import concat_files

from .conftest import fixture


def test_no_dask_keeps_filters_and_warns(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "dask.array", None)
    paths = [fixture("demo.10o")]
    ds = rp.load_lazy(iter(paths), use="G", meas="L1")
    xr.testing.assert_identical(ds, concat_files(paths, use="G", meas="L1"))
    assert "eager" in caplog.text


@pytest.fixture
def synchronous():
    array = pytest.importorskip("dask.array")
    import dask.config

    with dask.config.set(scheduler="synchronous"):
        yield array


def _days(tmp_path):
    first = tmp_path / "1.rnx"
    second = tmp_path / "2.rnx"
    text = fixture("minimal3.10o").read_text()
    first.write_text(text)
    second.write_text(
        text.replace("> 2010 03 05", "> 2010 03 06")
        .replace("G13", "G12")
        .replace("30.0000000  0 8", "30.0000000  1 8")
    )
    return first, second


def test_slice_reads_one_day_once_for_multiple_signals(tmp_path, synchronous, monkeypatch):
    first, second = _days(tmp_path)
    requests = []

    def tracked_load(path, **options):
        requests.append(path)
        return rp.load(path, **options)

    monkeypatch.setattr(lazy, "load", tracked_load)
    ds = rp.load_lazy([first, second], chunk_size=1000)
    assert isinstance(ds.C1C.data, synchronous.Array)
    assert ds.C1C.chunks[0] == (1, 1)
    np.testing.assert_array_equal(ds.epoch_flag, [0, 1])
    assert not requests
    first.unlink()
    actual = ds[["C1C", "L1C"]].isel(time=1).compute()
    assert requests == [second]
    expected = rp.load(second)[["C1C", "L1C"]].isel(time=0).reindex(sv=ds.sv)
    xr.testing.assert_equal(actual, expected)


def test_file_changed_after_indexing_is_rejected(tmp_path, synchronous):
    paths = _days(tmp_path)
    ds = rp.load_lazy(paths)
    paths[1].write_text(paths[0].read_text())
    with pytest.raises(RuntimeError, match="changed after indexing"):
        ds.compute()


@pytest.mark.parametrize(
    "name",
    [
        "demo.10o",
        "minimal3.10o",
        "obs3.05gage.19o",
        "blank.10o",
        "blank3.10o",
        "P43300USA_R_20190012056_17M_15S_MO.crx",
    ],
)
@pytest.mark.parametrize("useindicators", [False, True])
def test_same_data_and_metadata_as_regular_concat(name, useindicators, synchronous):
    paths = [fixture(name)] * 2
    options = {"strict": True, "useindicators": useindicators, "use": "G", "meas": ("C", "L")}
    ds = rp.load_lazy(iter(paths), chunk_size={"time": 7, "sv": 2}, **options)
    xr.testing.assert_identical(ds.compute(), concat_files(paths, **options))


def test_unsorted_days_indicators_and_overlap(tmp_path, synchronous):
    first, second = _days(tmp_path)
    repeated = tmp_path / "new.rnx"
    repeated.write_text(first.read_text().replace("130321269.801", "130321269.901"))
    paths = [second, first, repeated]
    ds = rp.load_lazy(paths, useindicators=True)
    assert ds.sizes["time"] == 2
    xr.testing.assert_identical(ds.compute(), concat_files(paths, useindicators=True))


def test_invalid_file_and_non_observation_compatibility(tmp_path, synchronous):
    path = tmp_path / "missing.10o"
    with pytest.raises(FileNotFoundError):
        rp.load_lazy([path], strict=True)
    with pytest.raises(ValueError, match="no parseable"):
        rp.load_lazy([path])
    nav = fixture("demo.10n")
    xr.testing.assert_identical(rp.load_lazy([path, nav]).compute(), rp.load(nav))


def test_extra_picoseconds_are_not_duplicates(tmp_path, synchronous):
    path = tmp_path / "small.rnx"
    text = fixture("minimal3.10o").read_text().replace("3.01", "4.02", 1)
    header, body = text.split(">", 1)
    stamp, body = body.split("\n", 1)
    epochs = [(">" + stamp).ljust(57) + digits + "\n" + body for digits in ("00009", "00002")]
    path.write_text(header + "".join(epochs))
    ds = rp.load_lazy([path], chunk_size=1, strict=True)
    np.testing.assert_array_equal(ds.time_residual_ps, [2, 9])
    xr.testing.assert_identical(ds.compute(), concat_files([path]))


@pytest.mark.parametrize("indicators", [True, False])
def test_compact31_does_not_deduplicate_distinct_picoseconds(tmp_path, synchronous, indicators):
    from .test_crinex_31 import _compact31

    path = tmp_path / "receiver.crx"
    path.write_text(
        _compact31(
            "> 2019 07 19 00 00 00.0000001  0  1      G01\n 12345\n3&1000 &7\n"
            "\n     6\n1000\n"
            "\n     7\n0\n"
        )
    )
    ds = rp.load_lazy([path, path], chunk_size=1, strict=True, useindicators=indicators)
    np.testing.assert_array_equal(ds.time_residual_ps, [345, 346, 347])
    np.testing.assert_array_equal(ds.C1C.values[:, 0], [1, 2, 3])
    xr.testing.assert_identical(ds.compute(), concat_files([path], useindicators=indicators))


def test_late_compact31_extension_includes_earlier_chunks(tmp_path, synchronous):
    from .test_crinex_31 import _compact31

    path = tmp_path / "receiver.crx"
    body = []
    for i in range(257):
        epoch = f"> 2019 07 19 00 {i // 60:02} {i % 60:02}.0000001  0  1      G01\n"
        body.append(epoch + (" 00003" if i == 256 else "") + "\n3&1000 &7\n")
    path.write_text(_compact31("".join(body)))
    data = rp.load_lazy([path], strict=True, useindicators=True)
    np.testing.assert_array_equal(data.time_residual_ps, [0] * 256 + [3])
    xr.testing.assert_identical(data.compute(), concat_files([path], useindicators=True))


def test_chunked_scan_keeps_metadata_from_later_blocks(tmp_path, synchronous):
    path = tmp_path / "variable.rnx"
    header, body = fixture("minimal3.10o").read_text().split(">", 1)
    stamp, body = body.split("\n", 1)
    first = (">" + stamp + "\n" + body) * 256
    later = (">" + stamp.replace("00 00 30", "00 01 30")).ljust(41) + " 0.000120000000\n"
    path.write_text(header + first + later + body.replace("24799319.672 9", "24799319.67249"))
    ds = rp.load_lazy([path], useindicators=True)
    assert ds.sizes["time"] == 2
    assert "C1Plli" in ds
    xr.testing.assert_identical(ds.compute(), concat_files([path], useindicators=True))


@pytest.mark.parametrize("backend", ["line", "numpy", "native"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"use": "G", "meas": ["C1C", "D"]},
        {"meas": "L"},
        {"meas": "L9"},
        {"interval": 2},
        {"interval": 3},
        {"tlim": ("2018-07-19T00:00:02", "2018-07-19T00:00:03")},
    ],
)
def test_indicator_index_only_scans_optional_positions(
    tmp_path, synchronous, monkeypatch, backend, options
):
    from rinexpy import _native, _obs, _obs3_blocks, _obs3_numpy, obs3

    from .test_obs3_indicators import _station
    from .test_observation_scales import _record

    if backend == "native" and _native.pack_obs3_rows is None:
        pytest.skip("native packer unavailable")
    path = tmp_path / "indicators.rnx"
    text = _station().replace(
        _record("", "END OF HEADER"),
        _record("     1.000", "INTERVAL") + _record("", "END OF HEADER"),
    )
    # A receiver can supply a digit even when the value itself is blank.
    assert "  21404111.35906" in text
    path.write_text(text.replace("  21404111.35906", " " * 14 + "06"))
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "0")
    monkeypatch.setenv("RINEXPY_USE_JIT", "0")
    expected = concat_files([path], useindicators=True, strict=True, **options)
    monkeypatch.setenv("RINEXPY_USE_NATIVE", str(int(backend == "native")))
    monkeypatch.setattr(obs3, "_NUMPY_MIN_BYTES", 1 << 20 if backend == "line" else 0)
    monkeypatch.setattr(_obs3_blocks, "_BLOCK_CHARS", 1)
    packer = _native if backend == "native" else _obs3_numpy
    kernel = packer.pack_obs3_rows

    def no_measurements(*args, **kwargs):
        pytest.fail("converted a measurement during indexing")

    def check_positions(block, epochs, layouts):
        for system, columns in layouts:
            # L1C and L2W indicators are mandatory, skip their cells.
            assert set(columns) <= ({0, 2, 4, 5} if system == "G" else {0})
        return kernel(block, epochs, layouts)

    with monkeypatch.context() as index:
        index.setattr(lazy, "_scan_chunks", no_measurements)
        index.setattr(_obs, "_numbers", no_measurements)
        index.setattr(obs3, "_assemble_obs3", no_measurements)
        index.setattr(packer, "pack_obs3_rows", check_positions)
        actual = rp.load_lazy([path], useindicators=True, strict=True, **options)
    assert list(actual.data_vars) == list(expected.data_vars)
    xr.testing.assert_identical(actual.compute(), expected)


@pytest.mark.parametrize("decoder", ["auto", "python"])
@pytest.mark.parametrize(
    "limits, present",
    [
        (None, True),
        (("2019-07-19T00:00:01", "2019-07-19T00:00:02"), True),
        (("2019-07-19T00:00:03", "2019-07-19T00:00:05"), False),
    ],
)
def test_compact_indicator_index_follows_flag_differences_over_blanks(
    tmp_path, monkeypatch, synchronous, decoder, limits, present
):
    from rinexpy import _io, _native

    from .test_crinex_records import _gap_indicators

    if decoder == "python":
        monkeypatch.setattr(_native, "CrinexSVDecoder", None)
        monkeypatch.setattr(_io, "find_spec", lambda name: None)
    path = tmp_path / "flags.crx"
    path.write_text(_gap_indicators())
    monkeypatch.setattr(lazy, "_COMPACT_BATCH_BYTES", 48)
    monkeypatch.setattr(lazy, "_scan_chunks", lambda *args: pytest.fail("created dense arrays"))
    actual = rp.load_lazy([path], strict=True, tlim=limits, useindicators=True)
    assert ("C1Clli" in actual) == present
    reference = concat_files([path], strict=True, tlim=limits, useindicators=True)
    xr.testing.assert_identical(actual.compute(), reference)


def test_compact_index_reads_on_disk_positions_after_sparse_selection(tmp_path, synchronous):
    from .test_crinex_records import compact3

    source = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 3&2000 3&3000 &51207\n"
    )
    path = tmp_path / "multi.crx"
    path.write_text(source.replace(f"{'G    1 C1C':60}", f"{'G    3 C1C L1C C2W':60}"))
    actual = rp.load_lazy([path], strict=True, useindicators=True, meas=["C"])
    assert "C1Clli" not in actual
    loaded = actual.compute()
    assert loaded.C2Wlli.item() == 0
    reference = concat_files([path], strict=True, useindicators=True, meas=["C"])
    xr.testing.assert_identical(loaded, reference)


def test_mixed_product_conflict_still_raises(synchronous):
    with pytest.raises(ValueError, match="rinextype"):
        rp.load_lazy([fixture("demo.10o"), fixture("demo.10n")])
    with pytest.raises(ValueError, match="chunk size"):
        rp.load_lazy([fixture("demo.10o")], chunk_size=0)


@pytest.mark.parametrize("name", ["minimal3.10o", "P43300USA_R_20190012056_17M_15S_MO.crx"])
@pytest.mark.parametrize(
    "options",
    [{"interval": 117}, {"meas": "L9"}, {"use": "G", "tlim": ("2001-01-01", "2001-01-02")}],
)
def test_modern_index_never_builds_dense_measurements(synchronous, monkeypatch, name, options):
    from rinexpy import obs3

    path = fixture(name)
    expected = concat_files([path], **options)
    with monkeypatch.context() as patch:
        patch.setattr(lazy, "_scan_chunks", lambda *a: pytest.fail("scanned entire data"))
        patch.setattr(obs3, "_assemble_obs3", lambda *a, **k: pytest.fail("created arrays"))
        ds = rp.load_lazy([path], strict=True, **options)
    xr.testing.assert_identical(ds.compute(), expected)


def test_different_satellite_sets_and_signal_layouts(tmp_path, synchronous):
    first, second = _days(tmp_path)
    second.write_text(second.read_text().replace("S2P", "S2W"))
    lazy_ds = rp.load_lazy([first, second], chunk_size={"sv": 3})
    expected = concat_files([first, second])
    assert isinstance(lazy_ds.S2W.data, synchronous.Array)
    assert isinstance(lazy_ds.S2P.data, synchronous.Array)
    assert lazy_ds.sizes["sv"] == 9
    xr.testing.assert_identical(lazy_ds.compute(), expected)


def test_compact_index_keeps_clock_differences_and_defers_signal_checks(tmp_path, synchronous):
    from .test_crinex_records import compact3

    path = tmp_path / "sample.crx"
    path.write_text(
        compact3(
            "> 2019 07 19 00 00 00.0000000  0  1      G01\n3&-2\n3&1000\n"
            "                    1\n3\n100\n"
            "                    2\n2\ninvalid\n"
        )
    )
    ds = rp.load_lazy([path], strict=True, interval=2)
    np.testing.assert_equal(ds.receiver_clock_offset.values, [-2e-12, 6e-12])
    with pytest.raises(ValueError, match="integer"):
        ds.compute()


@pytest.mark.parametrize("last_line", ["", "1" * 32769 + "\n"])
def test_compact_index_still_checks_record_boundaries(tmp_path, synchronous, last_line):
    from .test_crinex_records import compact3

    path = tmp_path / "sample.crx"
    path.write_text(compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n\n" + last_line))
    with pytest.raises(ValueError, match=r"truncated|overlong"):
        rp.load_lazy([path], strict=True)
