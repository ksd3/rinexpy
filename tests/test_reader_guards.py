"""Direct product readers must not silently convert a different file type."""

from __future__ import annotations

from io import StringIO

import pytest
import xarray as xr

import rinexpy as rp

from .conftest import fixture
from .test_crinex_stream import OneWaySource
from .test_met import _sequence
from .test_nav4_standard import _eph, _file


@pytest.mark.parametrize(
    ("reader", "source"),
    [
        (rp.rinexnav, "obs3.01gage.10o"),
        (rp.rinexobs, "demo_nav3.17n"),
        (rp.rinexnav, "igs19362.sp3c"),
        (rp.rinexobs, "igs19362.sp3c"),
        (rp.rinexnav2, "demo.10o"),
        (rp.rinexobs2, "demo.10n"),
        (rp.rinexnav3, "obs3.01gage.10o"),
        (rp.rinexobs3, "demo_nav3.17n"),
        (rp.rinexnav4, "obs3.01gage.10o"),
        (rp.load_nav4, "demo_nav3.17n"),
        (rp.rinexobs2, "obs3.01gage.10o"),
        (rp.rinexobs3, "demo.10o"),
        (rp.rinexnav2, "demo_nav3.17n"),
        (rp.rinexnav3, "demo.10n"),
    ],
)
def test_reject_incompatible_products_and_record_layouts(reader, source):
    with pytest.raises(ValueError, match="expected a RINEX"):
        reader(fixture(source))


@pytest.mark.parametrize("reader", [rp.rinexnav, rp.rinexobs])
def test_wrong_kind_rejected_before_writing(reader, tmp_path):
    path = tmp_path / "prior.nc"
    path.write_bytes(b"prior contents")
    source = OneWaySource(_sequence())
    with pytest.raises(ValueError, match="got met"):
        reader(source, outfn=path, overwrite=True)
    assert not source.closed
    assert path.read_bytes() == b"prior contents"


@pytest.mark.parametrize("reader", [rp.rinexnav3, rp.rinexnav4, rp.rinexobs3, rp.load_nav4])
def test_weather_not_accepted_by_direct_readers(reader):
    with pytest.raises(ValueError, match="expected a RINEX"):
        reader(StringIO(_sequence()))


@pytest.mark.parametrize("source", ["ceda2100.18e", "p1462100.18g"])
def test_legacy_single_letter_navigation_type(source):
    original = fixture(source).read_text()
    bare = original[:21] + " " * 19 + original[40:]
    assert rp.rinexinfo(StringIO(bare))["rinextype"] == "nav"
    expected = rp.rinexnav2(StringIO(original))
    xr.testing.assert_equal(rp.rinexnav(StringIO(bare)), expected)
    xr.testing.assert_equal(rp.load(StringIO(bare)), expected)


def test_historical_nav3_entry_still_accepts_nav4():
    source = _file(_eph("G01", "LNAV", 8))
    xr.testing.assert_equal(rp.rinexnav3(source), rp.rinexnav4(source))
