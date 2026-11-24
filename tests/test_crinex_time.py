"""Read compact timestamps independently of the observation difference series."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _crinex_process, _native, crinex

from .conftest import fixture
from .test_crinex_31 import _STAMP
from .test_crinex_records import compact3
from .test_crinex_stream import OneWaySource


@pytest.mark.parametrize("name", ["york0440.15d", "P43300USA_R_20190012056_17M_15S_MO.crx"])
def test_gettime_skips_compact_measurements_on_paths_and_pipes(name, monkeypatch):
    def no_measurements(*args, **kwargs):
        pytest.fail("unexpected measurement decoding in a time scan")

    path = fixture(name)
    encoded = path.read_text()
    plain = StringIO(crinex.crx2rnx(encoded))
    expected = rp.gettime(plain, precise=True)
    monkeypatch.setattr(_crinex_process, "reference_records", no_measurements)
    monkeypatch.setattr(_native, "CrinexSVDecoder", None)
    monkeypatch.setattr(crinex._Satellite, "_restore", no_measurements)
    pipe = OneWaySource(encoded)
    for source in (path, StringIO(encoded), pipe):
        xr.testing.assert_identical(rp.gettime(source, precise=True), expected)
    assert not pipe.closed
    np.testing.assert_equal(rp.gettime(path), expected.values.astype("datetime64[us]"))


def test_times_and_clocks_are_independent_of_invalid_measurement_differences(tmp_path):
    encoded = _STAMP.replace("3&1000000 &7", "3&invalid &7")
    path = tmp_path / "sample.crx"
    path.write_text(encoded)
    expected = rp.gettime(StringIO(crinex.crx2rnx(_STAMP)), precise=True)
    xr.testing.assert_identical(rp.gettime(path, precise=True), expected)
    with pytest.raises(ValueError, match="integer"):
        rp.load(path)


@pytest.mark.parametrize(
    ("records", "error"),
    [
        ("3&invalid\n3&1000\n", "integer"),
        ("\n" + "0" * 32769 + "\n", "overlong"),
        ("\n", "truncated"),
    ],
)
@pytest.mark.parametrize("precise", [False, True])
def test_compact_time_scan_still_checks_clocks_and_record_boundaries(records, error, precise):
    text = compact3("> 2019 07 19 00 00 00.0000000  0  1      G01\n" + records)
    with pytest.raises(ValueError, match=error):
        rp.gettime(StringIO(text), precise=precise)
