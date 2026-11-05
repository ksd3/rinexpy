"""Time labels from independent RTCM3 recordings."""

import numpy as np
import pytest

import rinexpy as rp


def test_car_observations_cross_midnight_at_the_same_gps_epoch():
    for msg, tag in [(1077, 344799000), (1087, 546851912), (1097, 344799000), (1127, 344785000)]:
        stamp = rp.msm_time({"msg_id": msg, "tow_ms": tag}, "2018-11-29")
        assert stamp == np.datetime64("2018-11-28T23:46:39.000")
        assert rp.msm_time({"msg_id": msg, "tow_ms": tag + 1590000}, stamp) == np.datetime64(
            "2018-11-29T00:13:09"
        )


def test_week_rollover_and_legacy_beidou_tag():
    anchor = "2012-10-14T00:00:00"
    first = np.datetime64("2012-10-13T23:59:44")
    for msg, tag in [(1077, 604784000), (1087, 10768000), (1117, 604784000)]:
        assert rp.msm_time({"msg_id": msg, "tow_ms": tag}, anchor) == first
    bds = {"msg_id": 1127, "tow_ms": 604784000}
    assert rp.msm_time(bds, anchor) == first + np.timedelta64(14, "s")
    assert rp.msm_time(bds, anchor, beidou_time="GPS") == first
    assert rp.msm_time({"msg_id": 1077, "tow_ms": 0}, first) == np.datetime64(anchor)


@pytest.mark.parametrize(
    "msg,tag",
    [(1074, -1), (1115, 604800000), (1086, 7 << 27), (1087, 86400000), (1005, 0), (1076, 1.5)],
)
def test_invalid_or_unresolved_tags(msg, tag):
    with pytest.raises(ValueError):
        rp.msm_time({"msg_id": msg, "tow_ms": tag}, "2020-01-01")


def test_anchor_validation():
    message = {"msg_id": 1077, "tow_ms": 0}
    for reference in (np.datetime64("NaT"), "1959-01-01", "2020-01-01T00:00:00Z"):
        with pytest.raises(ValueError):
            rp.msm_time(message, reference)
    with pytest.raises(ValueError, match="beidou_time"):
        rp.msm_time(message, "2020-01-01", beidou_time="UTC")


@pytest.mark.parametrize(
    "code, value, bounds",
    [
        (1074, 0, (0.0, 0.032)),
        (1085, 1, (0.032, 0.064)),
        (1093, 15, (524.288, np.inf)),
        (1107, 63, (0.063, 0.064)),
        (1117, 64, (0.064, 0.066)),
        (1126, 96, (0.128, 0.132)),
        (1137, 704, (67108.864, np.inf)),
    ],
)
def test_encoded_lock_time_is_an_interval(code, value, bounds):
    assert rp.msm_lock_bounds(code, value) == bounds


@pytest.mark.parametrize("code, value", [(1071, 1), (1087, -1), (1086, 705), (1074, 16), (1005, 0)])
def test_invalid_lock_times(code, value):
    with pytest.raises(ValueError):
        rp.msm_lock_bounds(code, value)
