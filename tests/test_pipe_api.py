"""Routing a borrowed one-way stream through public readers."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture
from .test_crinex_stream import OneWaySource


@pytest.mark.parametrize(
    "name",
    [
        "demo.10o",
        "obs3.01gage.10o",
        "P43300USA_R_20190012056_17M_15S_MO.crx",
        "demo.10n",
        "demo_nav3.17n",
        "igs19362.sp3c",
    ],
)
def test_load_from_nonseekable(name):
    path = fixture(name)
    expected = rp.load(path)
    source = OneWaySource(path.read_text())
    xr.testing.assert_equal(rp.load(source), expected)
    assert not source.closed
    source = OneWaySource(path.read_text())
    assert rp.rinexinfo(source)["rinextype"] == expected.attrs["rinextype"]
    assert not source.closed
    if expected.attrs["rinextype"] != "sp3":
        source = OneWaySource(path.read_text())
        np.testing.assert_array_equal(rp.gettime(source), rp.gettime(path))
        assert not source.closed
        source = OneWaySource(path.read_text())
        assert rp.rinexheader(source)["version"] == rp.rinexheader(path)["version"]
        assert not source.closed
        reader = rp.rinexobs if expected.attrs["rinextype"] == "obs" else rp.rinexnav
        source = OneWaySource(path.read_text())
        xr.testing.assert_equal(reader(source), expected)
        assert not source.closed


def test_direct_streaming_without_reading_past_first_chunk():
    text = fixture("P43300USA_R_20190012056_17M_15S_MO.crx").read_text()
    source = OneWaySource(text)
    blocks = rp.iter_obs_chunks(source, chunk_size=2)
    assert next(blocks).sizes["time"] == 2
    blocks.close()
    assert source.tell() < len(text) // 5
    assert not source.closed
