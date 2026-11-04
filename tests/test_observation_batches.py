"""Check sparse measurement masks across forced batch boundaries."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _obs

from .conftest import fixture


@pytest.mark.parametrize("backend", ["numpy", "jit", "native"])
@pytest.mark.parametrize("indicators", [False, True])
def test_obs3_noncontiguous_mask_across_one_row_batches(monkeypatch, backend, indicators):
    if backend == "jit":
        pytest.importorskip("numba")
    if backend == "native":
        pytest.importorskip("rinexpy_native")
    path = fixture("obs3.01gage.10o")
    full = rp.rinexobs3(path, useindicators=indicators, use_native=False, use_jit=False)
    names = ("L1C", "S2P", "C1C")
    selected = [key for key in full if key.startswith(names)]
    monkeypatch.setattr(_obs, "_BATCH_BYTES", 16)
    narrow = rp.rinexobs3(
        path,
        meas=names,
        useindicators=indicators,
        use_native=backend == "native",
        use_jit=backend == "jit",
    )
    xr.testing.assert_identical(narrow, full[selected])


@pytest.mark.parametrize("backend", ["numpy", "jit", "native"])
def test_obs3_blanks_and_malformed_values_keep_adjacent_cells(backend):
    if backend == "jit":
        pytest.importorskip("numba")
    if backend == "native":
        pytest.importorskip("rinexpy_native")
    stream = StringIO(
        "     3.05           OBSERVATION DATA    G                   RINEX VERSION / TYPE\n"
        f"{'G    3 C1C L1C S1C':60s}SYS / # / OBS TYPES\n"
        f"{'':60s}END OF HEADER\n"
        "> 2019 07 19 00 00 00.0000000  0  2\n"
        f"G01{'bad':>14} 8{'':14}05{-9.0:14.3f}\n"
        f"G02{1.5:14.3f} 3\n"
    )
    ds = rp.rinexobs3(
        stream,
        useindicators=True,
        use_native=backend == "native",
        use_jit=backend == "jit",
    )
    np.testing.assert_equal(ds.C1C.values, [[np.nan, 1.5]])
    np.testing.assert_equal(ds.C1Cssi.values, [[8, 3]])
    np.testing.assert_equal(ds.L1C.values, [[np.nan, np.nan]])
    np.testing.assert_equal(ds.L1Clli.values, [[0, np.nan]])
    np.testing.assert_equal(ds.L1Cssi.values, [[5, np.nan]])
    np.testing.assert_equal(ds.S1C.values, [[-9, np.nan]])


def test_obs3_filtered_system_with_no_matching_signals_still_has_satellites():
    path = fixture("obs3.01gage.10o")
    full = rp.load(path)
    filtered = rp.load(path, meas=["S1C"])
    expected = full[["S1C"]]
    # xarray keeps dataset attributes during column selection. The reader
    # omits L1C alignment records when only signal strengths are requested.
    assert expected.attrs.pop("phase_shifts") == (
        "R L1C  0.00000  03 R11 R19 R23\nS L1C  0.00000  01 S24"
    )
    xr.testing.assert_identical(filtered, expected)


@pytest.mark.parametrize("filename", ["demo.10o", "obs3.01gage.10o"])
def test_observation_station_metadata_keeps_fixed_width_fields(filename):
    ds = rp.load(fixture(filename))
    assert ds.attrs["marker_name"] == "MRKR"
    assert ds.attrs["marker_number"] == "9080.1.34"
    assert (
        ds.attrs["observer_agency"] == "gAGE                UPC: Technical University of Catalonia"
    )
    assert ds.attrs["receiver"] == "IR2200716006        ASHTECH UZ-12       CQ00"
    assert ds.attrs["antenna"] == "482                 AOAD/M_T        NONE"
    assert ds.attrs["antenna_delta_hen"] == "         0.9030         0.0000         0.0000"
    if filename == "demo.10o":
        assert "marker_type" not in ds.attrs
    else:
        assert ds.attrs["marker_type"] == "GEODETIC"


def test_observation_metadata_omits_blanks_without_shifting_equipment_type():
    ds = rp.load(fixture("14601736.18o"))
    assert ds.attrs["antenna"] == " " * 20 + "UNKNOWN EXT"
    content = fixture("minimal3.10o").read_text().splitlines(keepends=True)
    content.insert(1, f"{'':60s}MARKER NAME\n")
    ds = rp.load(StringIO("".join(content)))
    assert "marker_name" not in ds.attrs
    assert "receiver" not in ds.attrs
