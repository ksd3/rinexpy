"""Tests for the per-epoch streaming iterator."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
from pytest import approx

import rinexpy as rp
from rinexpy.streaming import iter_obs3_epochs

from .conftest import fixture


def test_iter_yields_one_per_epoch():
    """Number of yields equals number of epochs in the file."""
    fn = fixture("obs3.01gage.10o")
    epochs = list(iter_obs3_epochs(fn))
    bulk = rp.load(fn)
    assert len(epochs) == bulk.time.size


def test_iter_yields_correct_times():
    """Yielded datetime matches the bulk-loaded time coord."""
    fn = fixture("obs3.01gage.10o")
    yielded_times = [t for t, _ in iter_obs3_epochs(fn)]
    bulk = rp.load(fn)
    bulk_times = rp.to_datetime(bulk.time).tolist()
    if not isinstance(bulk_times, list):
        bulk_times = [bulk_times]
    assert yielded_times == bulk_times


def test_iter_per_epoch_values_match_bulk():
    """One SV's per-epoch value (via streaming) matches the bulk dataset."""
    fn = fixture("obs3.01gage.10o")
    bulk = rp.load(fn)
    bulk_g07 = bulk.C1C.sel(sv="G07").values

    streamed: list[float] = []
    for _, ds in iter_obs3_epochs(fn):
        if "G07" in ds.sv.values:
            # ds has a length-1 time axis; squeeze to scalar.
            streamed.append(float(ds.C1C.sel(sv="G07").item()))
        else:
            streamed.append(float("nan"))

    np.testing.assert_allclose(streamed, bulk_g07, equal_nan=True)


def test_iter_use_filter_drops_other_systems():
    """``use={'G'}`` only yields GPS SVs."""
    fn = fixture("obs3.01gage.10o")
    for _, ds in iter_obs3_epochs(fn, use={"G"}):
        for sv in ds.sv.values:
            assert sv.startswith("G")


def test_iter_tlim_skips_before_and_breaks_after():
    """``tlim`` cuts off before-start and after-stop epochs."""
    fn = fixture("obs3.01gage.10o")
    bulk = rp.load(fn)
    times = rp.to_datetime(bulk.time)
    if not isinstance(times, list):
        times = [times] if isinstance(times, datetime) else times.tolist()
    if len(times) < 2:
        pytest.skip("fixture has too few epochs to slice")
    second = times[1]
    out = list(iter_obs3_epochs(fn, tlim=(second, second)))
    assert len(out) == 1
    assert out[0][0] == second


def test_iter_zip_input():
    """Streaming through a zip-compressed input produces non-empty SV sets."""
    fn = fixture("ABMF00GLP_R_20181330000_01D_30S_MO.zip")
    epochs = list(iter_obs3_epochs(fn))
    assert len(epochs) >= 1
    assert all(ds.sv.size > 0 for _, ds in epochs)


def test_iter_value_matches_bulk_g07():
    """Cross-check one expected G07 value via streaming."""
    fn = fixture("obs3.01gage.10o")
    streamed_g07_first: float | None = None
    for _, ds in iter_obs3_epochs(fn):
        if "G07" in ds.sv.values:
            streamed_g07_first = float(ds.C1C.sel(sv="G07").item())
            break
    assert streamed_g07_first == approx(22227666.76)


@pytest.mark.parametrize(
    "name,options",
    [
        ("demo.10o", {"meas": ["L1", "C1"]}),
        ("ab430140.18o.zip", {"interval": 60}),
        ("obs3.01gage.10o", {"meas": ["L1", "C1"]}),
        ("obs3.05gage.19o", {"use": {"G", "R"}}),
        ("ABMF00GLP_R_20181330000_01D_30S_MO.zip", {"use": "G"}),
        ("P43300USA_R_20190012056_17M_15S_MO.crx", {"use": "G", "interval": 75}),
    ],
)
def test_chunks_match_filtered_bulk(name, options):
    import xarray as xr

    if name.endswith(".crx"):
        pytest.importorskip("hatanaka")
    path = fixture(name)
    bulk = rp.load(path, useindicators=True, **options)
    chunks = list(rp.iter_obs_chunks(path, chunk_size=1, useindicators=True, **options))
    assert all(ds.sizes["time"] == 1 for ds in chunks)
    joined = xr.concat(chunks, dim="time", join="outer", data_vars="all")
    np.testing.assert_array_equal(joined.time.values, bulk.time.values)
    np.testing.assert_array_equal(joined.sv.values, bulk.sv.values)
    assert set(joined.data_vars) == set(bulk.data_vars)
    for name in bulk.data_vars:
        np.testing.assert_array_equal(joined[name].values, bulk[name].values)
    np.testing.assert_allclose(
        joined.receiver_clock_offset.values, bulk.attrs.get("time_offset", np.nan), equal_nan=True
    )


def test_chunks_dont_read_ahead_and_keep_late_epoch_metadata():
    import io

    import xarray as xr

    source = io.StringIO(
        "     4.02           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'G    1 C1C':60s}SYS / # / OBS TYPES\n"
        f"{'':60s}END OF HEADER\n"
        "> 2023 01 02 00 00 00.0000000  0  1\nG01  12345678.500\n"
        "> 2023 01 02 00 00 30.0000000  1  1      -0.000000000001 01789\n"
        "G01  12345678.700\n"
    )
    chunks = rp.iter_obs_chunks(source, chunk_size=1)
    first = next(chunks)
    assert source.getvalue()[source.tell() :].startswith("> 2023 01 02 00 00 30")
    joined = xr.concat([first, *chunks], dim="time")
    assert not source.closed
    np.testing.assert_array_equal(joined.time_residual_ps.values, [0, 789])
    np.testing.assert_array_equal(joined.epoch_flag.values, [0, 1])
    np.testing.assert_allclose(joined.receiver_clock_offset.values, [np.nan, -1e-12])


@pytest.mark.parametrize("value", [True, 0, -1, 2.5])
def test_reject_invalid_chunk_size(value):
    with pytest.raises(ValueError, match="chunk_size"):
        next(rp.iter_obs_chunks(fixture("demo.10o"), chunk_size=value))


def test_reject_navigation_as_chunk_input():
    with pytest.raises(ValueError, match="observation"):
        next(rp.iter_obs_chunks(fixture("demo.10n")))


def test_epoch_stream_accepts_iso_filters_and_selected_indicators():
    path = fixture("obs3.01gage.10o")
    t = rp.load(path).time.values[-1].astype("datetime64[us]").item()
    ((stamp, epoch),) = rp.iter_obs3_epochs(
        path, tlim=(t.isoformat(), t.isoformat()), use="G", meas="L1C", useindicators=True
    )
    assert stamp == t
    assert set(epoch.data_vars) == {"L1C", "L1Clli", "L1Cssi"}
