"""Direct tests of the optional native Hatanaka observation channels."""

from math import comb
from random import Random

import numpy as np
import pytest

native = pytest.importorskip("rinexpy_native")
decoder = native.CrinexSVDecoder
pytestmark = pytest.mark.skipif(
    not getattr(decoder, "validated_fields", False), reason="needs updated native CRINEX decoder"
)


@pytest.mark.parametrize("value", ["3&", "9&1", "3&-", "3&x", "42", "3&12345678901234567890"])
def test_invalid_numeric_input_rejected(value):
    with pytest.raises(ValueError, match="CRINEX"):
        decoder("G01", 1).decode_line(value)


def test_missing_channel_must_be_reinitialized():
    sv = decoder("G01", 2)
    assert sv.decode_line("3&1000 3&2000").split() == ["1.000", "2.000"]
    assert sv.decode_line("1000 ").split() == ["2.000"]
    with pytest.raises(ValueError, match="uninitialized"):
        sv.decode_line("0 1000")


def test_invalid_delta_does_not_create_a_measurement():
    sv = decoder("G01", 1)
    sv.decode_line("3&2000")
    with pytest.raises(ValueError, match="CRINEX observation integer"):
        sv.decode_line("4x")


@pytest.mark.parametrize(
    ("initial", "delta", "formatted"),
    [
        (9_999_999_999_999, 1, "9999999999.999"),
        (-999_999_999_999, -1, "-999999999.999"),
    ],
)
def test_native_crinex_f14_boundaries(initial, delta, formatted):
    sv = decoder("G01", 1)
    assert sv.decode_line(f"3&{initial}") == formatted + "  "
    with pytest.raises(ValueError, match=r"F14\.3"):
        sv.decode_line(str(delta))
    assert sv.decode_line("3&1000").strip() == "1.000"


def test_crinex1_flags_change_independently_and_clear_on_gap():
    sv = decoder("G01", 1, True)
    assert sv.decode_line("3&1000 12")[-2:] == "12"
    assert sv.decode_line("0  7")[-2:] == "17"
    assert sv.decode_line("0 2")[-2:] == "27"
    assert sv.decode_line("0 &")[-2:] == " 7"
    assert sv.decode_line("") == " " * 16
    assert sv.decode_line("3&1001")[-2:] == "  "


def test_crinex3_padded_fields_and_indicator_inheritance():
    sv = decoder("G01", 6)
    values = ["3&0", "3&1", "3&-2", "3&-999", "3&1000", "3&12000000001"]
    expected = [".000", ".001", "-.002", "-.999", "1.000", "12000000.001"]
    flags = ["  ", " 7", "  ", "  ", "15", "  "]
    line = sv.decode_line(" ".join(values) + " &&&7&&&&15&&")
    assert line == "".join(f"{x:>14}{f}" for x, f in zip(expected, flags))
    assert sv.decode_line("0 0 0 0 0 0") == line
    assert sv.decode_line("0 0 0 0 0 0    &") == line.replace(".001 7", ".001  ")


@pytest.mark.skipif(
    not getattr(decoder, "blank_indicators", False), reason="requires CRINEX 3 gap indicators"
)
def test_crinex3_prefixed_records_and_terminators():
    sv = decoder("G01", 2)
    assert sv.decode_record("3&1000 3&2000 &712\r\n") == "G01         1.000 7         2.00012\n"
    assert sv.decode_record("200\n") == "G01         1.200 7              12\n"
    assert sv.decode_record("\n") == "G01               7              12\n"
    assert sv.decode_record("3&-5  &&") == "G01         -.005                12\n"
    assert sv.decode_record("0  &&&&") == "G01         -.005\n"
    with pytest.raises(ValueError, match="truncated"):
        sv.decode_record("")
    with pytest.raises(ValueError, match="overlong"):
        sv.decode_record(" " * 32769)


def test_full_day_crinex1_matches_reference_including_indicators():
    from rinexpy.crinex import crx2rnx

    from .conftest import fixture

    hatanaka = pytest.importorskip("hatanaka")
    compact = fixture("york0440.15d").read_text()
    assert crx2rnx(compact) == hatanaka.crx2rnx(compact)


@pytest.mark.skipif(not hasattr(decoder, "decode_values"), reason="requires numeric CRINEX rows")
@pytest.mark.parametrize("legacy", [False, True])
def test_native_crinex_numeric_records_share_state_with_text(legacy):
    sv = decoder("G01", 4, legacy)
    head = sv.decode_values("3&1000 2&-1 0&9999999999999 0&-999999999999 12&9&&&&\r\n")
    sv.advance("100  0 0  7\n")
    triples = sv.decode_values("1 2&-3 111  0&&&0&\n", True)
    # The native scratch space can be reused without changing older rows.
    np.testing.assert_equal(np.frombuffer(head), [1.0, -0.001, 9999999999.999, -999999999.999])
    np.testing.assert_equal(
        np.frombuffer(triples).reshape(-1, 3),
        [
            [1.201, 0, np.nan],
            [-0.003, np.nan, np.nan],
            [0.111, 0, np.nan],
            [np.nan, np.nan, np.nan],
        ],
    )
    assert sv.decode_line("0 0 -1").split() == ["1.3030", "-.003", "-.0010"]


@pytest.mark.skipif(not hasattr(decoder, "decode_values"), reason="requires numeric CRINEX rows")
@pytest.mark.parametrize("legacy", [False, True])
def test_native_crinex_numeric_gaps_and_indicators(legacy):
    if not legacy and not getattr(decoder, "blank_indicators", False):
        pytest.skip("requires CRINEX 3 gap indicators")
    sv = decoder("G01", 1, legacy)
    sv.advance("3&1 12\n")
    flags = [np.nan] * 2 if legacy else [1, 2]
    np.testing.assert_equal(np.frombuffer(sv.decode_values("\n", True)), [np.nan, *flags])
    restored = sv.decode_values("3&0\n", True)
    np.testing.assert_equal(np.frombuffer(restored), [0, *flags])
    np.testing.assert_equal(np.frombuffer(sv.decode_values("0 &?\n", True)), [0, np.nan, np.nan])


@pytest.mark.skipif(not hasattr(decoder, "decode_values"), reason="requires numeric CRINEX rows")
@pytest.mark.parametrize("name", ["decode_values", "advance"])
@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("", "truncated"),
        (" " * 32769, "overlong"),
        ("42", "uninitialized"),
        ("3&1x", "integer"),
        ("3&10000000000000", "width"),
    ],
)
def test_native_crinex_numeric_validation_including_skipped_rows(name, line, error):
    with pytest.raises(ValueError, match=error):
        getattr(decoder("G01", 1), name)(line)


def test_all_orders_recover_integer_differences_after_resets():
    """Generate forward differences by the binomial identity independently."""
    rng = Random(147)
    channel = native.CrinexChannel()
    row = decoder("G01", 1)
    for order in (7, 0, 3, 1, 6, 2, 4, 5, 7):
        channel.reset(order)
        samples = [rng.randrange(-999_999_999_999, 9_999_999_999_999) for _ in range(180)]
        for i, expected in enumerate(samples):
            k = min(i, order)
            delta = sum((-1) ** j * comb(k, j) * samples[i - j] for j in range(k + 1))
            assert channel.step(delta) == expected
            token = f"{order}&{delta}" if i == 0 else str(delta)
            assert float(row.decode_line(token)) == expected / 1000.0
