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
    for reference in (np.datetime64("NaT", "ns"), "1959-01-01", "2020-01-01T00:00:00Z"):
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


def _frame(message, tow, station=22, sv=1, signal=2, channel=0, lock=64, half=0):
    from rinexpy.rtcm3 import crc24q

    from .test_rtcm3_msm_family import _msm_header_fields, pack_bits

    header = _msm_header_fields(message, sv - 1, signal - 1)
    header[1] = (station, 12)
    header[2] = (tow, 30)
    kind = message % 10
    if kind == 3:
        fields = [(0, 10), (0, 15), (0, 22), (1, 4), (0, 1)]
    elif kind == 4:
        fields = [(70, 8), (512, 10), (0, 15), (0, 22), (lock, 4), (half, 1), (32, 6)]
    else:
        fields = [
            (70, 8),
            (channel + 7, 4),
            (512, 10),
            (-218, 14),
            (0, 20),
            (0, 24),
            (lock, 10),
            (half, 1),
            (520, 10),
            (-2097, 15),
        ]
    body = pack_bits(*(header + fields))
    frame = b"\xd3" + len(body).to_bytes(2, "big") + body
    return frame + crc24q(frame).to_bytes(3, "big")


def test_rtcm3_cross_midnight_recording(tmp_path):
    import gzip
    from io import BytesIO

    import xarray as xr

    wire = b"".join(
        [
            _frame(1077, 344799000, sv=3),
            _frame(1077, 344799000, sv=3, signal=16),
            _frame(1087, 546851912, sv=6, channel=-4),
            _frame(1097, 344799000, sv=2, signal=15),
            _frame(1127, 344785000, sv=20),
            _frame(1107, 344799000),
            _frame(1117, 344799000),
            _frame(1137, 344799000, signal=22),
            _frame(1077, 346389000, sv=3),
        ]
    )
    path = tmp_path / "capture"
    path.write_bytes(gzip.compress(wire))
    opts = {"reference_time": "2018-11-29", "strict": True}
    data = rp.load_rtcm3(path, **opts)
    binary = BytesIO(wire)
    xr.testing.assert_identical(data, rp.load_rtcm3(binary, **opts))
    assert not binary.closed
    assert data.attrs["station_id"] == 22
    assert data.attrs["glonass_slot_freq"] == "  1 R06 -4"
    assert data.sv.values.tolist() == ["C20", "E02", "G03", "I01", "J01", "R06", "S20"]
    assert str(data.time.values[-1]) == "2018-11-29T00:13:09.000000000"
    assert data.L1C.attrs["systems"] == "GJRS"
    for sv, code, freq in [
        ("R06", "1C", 1599.75e6),
        ("C20", "2I", 1561.098e6),
        ("E02", "7Q", 1207.14e6),
        ("G03", "2L", 1227.60e6),
    ]:
        series = data.sel(sv=sv).isel(time=0)
        assert series["C" + code].item() == pytest.approx(70.5 * 299792.458)
        assert series["L" + code].item() == pytest.approx(0.0705 * freq)
        assert series["D" + code].item() == pytest.approx(218.2097 * freq / 299792458)
        assert series["S" + code].item() == 32.5
    output = rp.to_rinex_obs(data, tmp_path / "output.rnx")
    check = rp.load(output, useindicators=True)
    for key in data:
        np.testing.assert_allclose(check[key], data[key], rtol=0, atol=0.00051)
    part = rp.load_rtcm3(
        [wire[:30], wire[30:]],
        use="G",
        meas=["C2", "L2"],
        useindicators=False,
        tlim=("2018-11-28T23:46:38.99999999", "2018-11-28T23:46:39"),
        **opts,
    )
    assert part.sv.item() == "G03" and part.sizes["time"] == 1
    assert set(part) == {"C2L", "L2L"}


@pytest.mark.parametrize("seconds,first,last", [(5, 238, 258), (94, 251, 278), (209, 256, 274)])
def test_increasing_lock_indicators_can_still_show_a_loss(seconds, first, last):
    # Observed on G14 and G06 on 2018-11-28. The first lock interval
    # plus elapsed time cannot overlap the next despite increasing codes.
    data = _frame(1077, 1000, lock=first) + _frame(1077, 1000 + seconds * 1000, lock=last, half=1)
    ds = rp.load_rtcm3(data, reference_time="2018-11-25")
    np.testing.assert_equal(ds.L1Clli.values[:, 0], [np.nan, 3])


def test_mixed_locks_can_be_continuous_at_different_resolutions():
    data = (
        _frame(1077, 1000, lock=64)
        + _frame(1074, 2000, lock=6, half=1)
        + _frame(1077, 3000, lock=224)
    )
    ds = rp.load_rtcm3(data, reference_time="2018-11-25")
    np.testing.assert_equal(ds.L1Clli.values[:, 0], [np.nan, 2, np.nan])


def test_glonass_needs_a_known_channel_for_phase():
    data = _frame(1084, 10768000, lock=10)
    options = {"reference_time": "2012-10-14"}
    ds = rp.load_rtcm3(data, **options)
    assert ds.attrs["missing_glonass_channels"] == "R01"
    assert set(ds) == {"C1C", "S1C"}
    with pytest.raises(ValueError, match="missing GLONASS"):
        rp.load_rtcm3(data, strict=True, **options)
    assigned = rp.load_rtcm3(data, glonass_channels={"R01": 3}, strict=True, **options)
    assert assigned.L1C.item() == pytest.approx(0.0705 * (1602 + 3 * 0.5625) * 1e6)
    with pytest.raises(ValueError, match="inconsistent GLONASS"):
        rp.load_rtcm3(
            data + _frame(1087, 10769000, channel=-4), glonass_channels={"R01": 3}, **options
        )


def test_stations_duplicates_unsupported_signals_and_frame_errors():
    first = _frame(1077, 500)
    other = _frame(1077, 1500, station=23)
    options = {"reference_time": "2018-11-25"}
    with pytest.raises(ValueError, match="multiple RTCM stations"):
        rp.load_rtcm3(first + other, **options)
    chosen = rp.load_rtcm3(first + other, station_id=23, **options)
    assert chosen.time.values[0] == np.datetime64("2018-11-25T00:00:01.500")
    with pytest.raises(ValueError, match="duplicate"):
        rp.load_rtcm3(first + first, **options)
    unknown = _frame(1077, 500, signal=1)
    compact = _frame(1073, 500)
    for bad in [unknown, compact, first[:-3], first[:-1] + bytes([first[-1] ^ 255])]:
        with pytest.raises(ValueError):
            rp.load_rtcm3(bad, strict=True, **options)
        dataset = rp.load_rtcm3(bad, **options)
        assert not dataset.data_vars
        assert (
            sum(
                dataset.attrs[k]
                for k in (
                    "skipped_frames",
                    "skipped_signals",
                    "truncated_frames",
                    "checksum_errors",
                )
            )
            == 1
        )


@pytest.mark.parametrize("msg_id", [1005, 1006, 1020])
def test_malformed_station_metadata_before_valid_measurements(msg_id):
    from .test_rtcm3_framing import _frame as damaged

    source = damaged(msg_id) + _frame(1077, 3000)
    ds = rp.load_rtcm3(source, reference_time="2018-11-28")
    assert ds.attrs["skipped_frames"] == 1 and ds.attrs["checksum_errors"] == 0
    assert ds.sizes["time"] == 1 and np.isfinite(ds.C1C.item())
    with pytest.raises(ValueError, match=f"truncated RTCM message {msg_id}"):
        rp.load_rtcm3(source, reference_time="2018-11-28", strict=True)


def test_cli_rtcm3_selects_station_and_preserves_labels(tmp_path, caplog):
    from rinexpy.cli import main

    source = tmp_path / "base.rtcm3"
    source.write_bytes(
        _frame(1077, 344799000, station=22)
        + _frame(1084, 546851912, lock=4)
        + _frame(1077, 344799000, station=31)
    )
    path = tmp_path / "base.rnx.gz"
    args = ["rtcm3", str(source), "--reference-time", "2018-11-29", "-o", str(path)]
    assert main(args) == 1 and not path.exists()
    selection = [*args, "--station-id", "22", "--marker", "BASE", "--strict"]
    assert main(selection) == 1 and not path.exists()
    selection.extend(["--glonass-channel", "R01", "-4"])
    assert main([*selection, "--glonass-channel", "R01", "1"]) == 1 and not path.exists()
    assert main(selection) == 0
    data = rp.load(path)
    assert data.time.values[0] == np.datetime64("2018-11-28T23:46:39")
    assert data.attrs["marker_name"] == "BASE"
    np.testing.assert_array_equal(data.sv, ["G01", "R01"])
    assert np.isfinite(data.L1C.values).all()
    assert main(selection) == 1
    assert "already exists" in caplog.text


def test_cli_rtcm3_netcdf_and_missing_channels(tmp_path, capsys):
    pytest.importorskip("netCDF4")
    from rinexpy.cli import main

    source = tmp_path / "base.rtcm3"
    source.write_bytes(_frame(1084, 546851912, lock=4))
    path = tmp_path / "base.nc"
    args = ["rtcm3", str(source), "--reference-time", "2018-11-29", "-o", str(path)]
    assert main([*args, "-m", "L"]) == 1 and not path.exists()
    assert main(args) == 0
    assert "missing_glonass_channels=R01" in capsys.readouterr().err
    with rp.load(path) as data:
        assert data.attrs["station_id"] == 22 and "C1C" in data and "L1C" not in data


def test_filtered_tracks_keep_sorted_epochs_and_distinguish_unknown_signals():
    opts = {"reference_time": "2018-11-25", "meas": ["D2", "S2L"]}
    wire = _frame(1077, 3000, signal=16) + _frame(1077, 1000) + _frame(1077, 2000, signal=16)
    data = rp.load_rtcm3(wire, strict=True, **opts)
    assert set(data) == {"D2L", "S2L"}
    assert data.attrs["skipped_signals"] == 0
    np.testing.assert_equal(data.S2L.values[:, 0], [np.nan, 32.5, 32.5])
    extra = _frame(1077, 4000, signal=1)
    assert rp.load_rtcm3(wire + extra, **opts).attrs["skipped_signals"] == 1
    with pytest.raises(ValueError, match="unsupported RTCM signal 1 for G01"):
        rp.load_rtcm3(wire + extra, strict=True, **opts)


@pytest.mark.parametrize("meas", [None, ["S", "L1"], ["C2L"]])
def test_recording_paths_agree_across_signals_channels_and_selection(meas, monkeypatch):
    import xarray as xr

    from rinexpy import _native

    wire = b"".join(
        [
            _frame(1077, 1000, signal=32, sv=64),
            _frame(1077, 1000, signal=16, sv=4),
            _frame(1077, 2000, signal=16, sv=4, lock=705),
            _frame(1077, 3000, signal=16, sv=4, half=1),
            _frame(1077, 3000, signal=1),
            _frame(1107, 3000, sv=39),
            _frame(1107, 3000, sv=40),
            _frame(1087, 10786000, sv=6, channel=-7),
            _frame(1087, 10787000, sv=7, channel=6),
            _frame(1087, 10788000, sv=6, channel=6, station=26),
            _frame(1077, 7000, signal=16, sv=4),
        ]
    )
    opts = {
        "reference_time": "2018-11-25",
        "station_id": 22,
        "tlim": ("2018-11-25", "2018-11-25T00:00:05"),
        "meas": meas,
    }
    actual = rp.load_rtcm3([wire[i : i + 13] for i in range(0, len(wire), 13)], **opts)
    assert actual.attrs["skipped_signals"] == 2
    if meas is None:
        np.testing.assert_equal(actual.sv.values, ["G04", "G64", "R06", "R07", "S58"])
        assert actual.attrs["glonass_slot_freq"] == "  2 R06 -7 R07  6"
        with pytest.raises(ValueError, match="reserved phase lock indicator 705"):
            rp.load_rtcm3(wire, strict=True, **opts)
    with monkeypatch.context() as disabled:
        disabled.setattr(_native, "MsmTracks", None)
        xr.testing.assert_identical(actual, rp.load_rtcm3(wire, **opts))
        disabled.setattr(_native, "have_decode_msm", lambda: False)
        xr.testing.assert_identical(actual, rp.load_rtcm3(wire, **opts))


def test_native_track_builder_rejects_invalid_layout_and_stale_frames():
    from rinexpy import _native

    if _native.MsmTracks is None:
        pytest.skip("optional native RTCM track builder")
    for mask in ("", "0" * 223, "3" * 224):
        with pytest.raises(ValueError, match="selection"):
            _native.MsmTracks(mask, False)
    builder = _native.MsmTracks("2" * 224, False)
    valid = _frame(1077, 1000)[3:-3]
    with pytest.raises(ValueError, match="MSM4 through MSM7"):
        builder.stage(1073, valid)
    builder.stage(1077, valid)
    assert builder.stage(1077, valid[:10])["payload_truncated"]
    with pytest.raises(ValueError, match="staged"):
        builder.append(1000)
    builder.stage(1077, valid)
    assert builder.append(1000) == 0
    with pytest.raises(ValueError, match="staged"):
        builder.append(1000)
    assert len(builder.take()) == 1 and builder.take() == []
