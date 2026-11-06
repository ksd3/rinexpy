"""Verify omitted indicator and event counting logic without RNXCMP installed."""

import numpy as np
import pytest
from benchmarks.check_crinex import _cells, compare_rows

from rinexpy.crinex import crx2rnx

from .conftest import fixture
from .test_crinex_records import compact3


def test_check_crinex_blank_indicator_and_corruption():
    raw = bytearray(b" " * 14 + b"07" + b"         1.500  ")
    cells = np.array([[np.nan, 0, 7], [1.5, np.nan, np.nan]], dtype="f8")
    assert _cells(raw, bytearray(cells)) == {"slots": 2, "values": 1, "LLI": 1, "SSI": 1}
    cells[0, 1] = np.nan
    with pytest.raises(AssertionError, match="LLI"):
        _cells(raw, bytearray(cells))


def test_check_crinex_modern_layout_changes_inside_events():
    encoded = compact3(
        "> 2019 07 19 00 00 00.0000000  0  1      G01\n\n3&1000 &7\n"
        "> 2019 07 19 00 00 01.0000000  4  2\n"
        f"{'G    2 C1C L1C':60s}SYS / # / OBS TYPES\n"
        f"{'clock':60s}COMMENT\n"
        "> 2019 07 19 00 00 02.0000000  0  1      G01\n\n3&1000 3&2000 &7&5\n"
    )
    counts = compare_rows(encoded, crx2rnx(encoded))
    assert counts["events"] == 1 and counts["event_records"] == 2
    assert counts["epochs"] == 2 and counts["slots"] == 3


def test_check_crinex_legacy_with_satellite_continuations():
    encoded = fixture("york0440.15d").read_text(encoding="ascii")
    counts = compare_rows(encoded, crx2rnx(encoded))
    assert counts["events"] == counts["event_records"] == 23
    assert counts["slots"] == 299761 and counts["SSI"] == 53966
