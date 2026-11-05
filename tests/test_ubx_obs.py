"""RXM-RAWX measurements generated directly from UBX-23006991 field widths."""

import gzip
import struct
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy.ubx import fletcher_checksum


def row(
    gnss=0,
    sv=1,
    sig=0,
    freq=0,
    *,
    pr=21e6,
    cp=100e6,
    doppler=-12.25,
    lock=1000,
    cno=46,
    std=4,
    status=7,
):
    return struct.pack(
        "<ddfBBBBHBBBBBB", pr, cp, doppler, gnss, sv, sig, freq, lock, cno, 0, std, 0, status, 0
    )


def rawx(tow, *rows, week=2029, version=1, status=1, count=None):
    header = struct.pack(
        "<dHbBBB2x", tow, week, 18, len(rows) if count is None else count, status, version
    )
    payload = header + b"".join(rows)
    body = b"\x02\x15" + struct.pack("<H", len(payload)) + payload
    return b"\xb5b" + body + bytes(fletcher_checksum(body))


def test_rawx_mapping_round_trip(tmp_path):
    payload = rawx(
        344798.603,
        row(sv=21, cp=110123456.123, doppler=-0.0),
        row(0, 21, 3),
        row(0, 24, 4),
        row(1, 127),
        row(2, 16, 4),
        row(2, 16, 6),
        row(3, 8),
        row(3, 8, 7),
        row(5, 8, 5),
        row(6, 1, 0, 0),
        row(6, 11, 2, 13),
        row(7, 3),
        status=3,
    )
    ds = rp.load_ubx(payload, marker_name="ROVER", strict=True)
    assert ds.time.values[0] == np.datetime64("2018-11-28T23:46:38.603")
    assert ds.receiver_clock_reset.item()
    assert ds.attrs["marker_name"] == "ROVER"
    assert ds.attrs["glonass_slot_freq"] == "  2 R01 -7 R11  6"
    assert ds.L1C.attrs["systems"] == "GRS" and ds.C2L.attrs["systems"] == "GJ"
    assert ds.L1C.sel(sv="G21").item() == 110123456.123
    assert ds.D1C.sel(sv="G21").item() == 0
    for sv, code in (
        ("G21", "C2L"),
        ("G24", "C2S"),
        ("E16", "C5Q"),
        ("E16", "C7Q"),
        ("C08", "C2I"),
        ("C08", "C5P"),
        ("S27", "C1C"),
        ("J08", "C2L"),
        ("R11", "C2C"),
        ("I03", "C5A"),
    ):
        assert ds[code].sel(sv=sv).item() == 21e6
    dest = rp.to_rinex_obs(ds, tmp_path / "rover.rnx.gz")
    check = rp.load(dest, useindicators=True)
    assert check.attrs["marker_name"] == "ROVER"
    assert check.attrs["glonass_slot_freq"] == ds.attrs["glonass_slot_freq"]
    np.testing.assert_array_equal(check.sv, ds.sv)
    np.testing.assert_array_equal(check.time, ds.time)
    for key in ds.data_vars:
        if not key.endswith("lli"):
            np.testing.assert_array_equal(check[key], ds[key])


def test_phase_tracking_keeps_link_history_when_order_changes():
    data = b"".join(
        (
            rawx(0, row(), row(sv=2, status=15)),
            rawx(1, row(sv=2, status=15), row(lock=100, status=3)),
            rawx(2, row(lock=200, status=3), row(sv=2, std=0x1F)),
            rawx(3, row(lock=300, status=15)),
            rawx(4, row(sv=2, status=7), row(lock=400, status=15)),
            rawx(5, row(status=6, lock=0)),
            rawx(6, row(status=1)),
        )
    )
    ds = rp.load_ubx(data)
    nan = np.nan
    np.testing.assert_equal(ds.L1Clli.sel(sv="G01").values, [nan, 3, 2, 1, nan, 1, nan])
    np.testing.assert_equal(ds.L1Clli.sel(sv="G02").values, [nan, nan, nan, nan, 1, nan, nan])
    assert (
        np.isnan(ds.C1C.values[5, 0])
        and np.isnan(ds.L1C.values[-1, 0])
        and np.isnan(ds.L1C.values[2, 1])
    )
    assert ds.S1C.values[2, 1] == 46
    for size in (1, 2, 4, 99):
        source = (data[i : i + 3] for i in range(0, len(data), 3))
        parts = list(rp.iter_ubx_chunks(source, chunk_size=size))
        assert max(p.sizes["time"] for p in parts) <= size
        xr.testing.assert_equal(xr.concat(parts, dim="time", join="outer"), ds)


def test_file_stream_filters_and_ns_bounds(tmp_path):
    frames = rawx(2e-9, row(), row(2, 1, 3)) + rawx(1, row(), row(2, 1, 3))
    path = tmp_path / "compressed"
    path.write_bytes(gzip.compress(frames))
    stream = BytesIO(frames)
    xr.testing.assert_identical(rp.load_ubx(path), rp.load_ubx(stream))
    assert not stream.closed
    ds = rp.load_ubx(
        path,
        use="E",
        meas=["L5", "D"],
        useindicators=False,
        tlim=("2018-11-25T00:00:00.0000000015", "2018-11-25T00:00:00.000000002"),
    )
    assert set(ds) == {"L5I", "D5I"}
    assert ds.sv.item() == "E01"
    assert ds.time.values[0] == np.datetime64("2018-11-25T00:00:00.000000002")
    assert rp.load_ubx(path, use=["C", "R"]).sizes == {"time": 2, "sv": 0}


@pytest.mark.parametrize(
    "data",
    [
        rawx(0, row(), count=2),
        rawx(0, row(), version=2),
        rawx(0, row(), week=0),
        rawx(0, row(), week=65535),
        rawx(float("nan"), row()),
        rawx(-1, row()),
        rawx(604800, row()),
        rawx(0, row())[:-1],
        rawx(0, row())[:-2] + b"!!",
    ],
)
def test_bad_frames_are_reported_or_rejected(data):
    ds = rp.load_ubx(data)
    assert ds.sizes == {"time": 0, "sv": 0}
    assert sum(ds.attrs[k] for k in ("skipped_epochs", "checksum_errors", "truncated_frames")) == 1
    with pytest.raises(ValueError):
        rp.load_ubx(data, strict=True)


def test_startup_and_unknown_channels():
    data = rawx(0, week=0) + rawx(
        1, row(), row(6, 255), row(6, 3, 0, 14), row(0, 1, 255), row(99, 1), row(0, 33)
    )
    ds = rp.load_ubx(data)
    assert ds.sv.item() == "G01"
    assert ds.attrs["skipped_epochs"] == 1 and ds.attrs["skipped_measurements"] == 5
    with pytest.raises(ValueError, match="unsupported RAWX"):
        rp.load_ubx(data, strict=True)
    assert list(rp.iter_ubx_chunks(b"no measurements")) == []
    with pytest.raises(ValueError, match="chunk_size"):
        list(rp.iter_ubx_chunks(data, chunk_size=0))


def test_duplicate_and_unrepresentable_tracks():
    with pytest.raises(ValueError, match="duplicate"):
        rp.load_ubx(rawx(0, row(3, 5, 0), row(3, 5, 1)))
    data = rawx(0, row(6, 3, 0, 12)) + rawx(1, row(6, 3, 0, 10))
    with pytest.raises(ValueError, match="channel changed"):
        list(rp.iter_ubx_chunks(data, chunk_size=1))


def test_cli_ubx_filter(tmp_path, capsys):
    from rinexpy.cli import main

    source = tmp_path / "car.ubx"
    source.write_bytes(rawx(0, week=0) + rawx(1, row(), row(2, 4, 3)))
    path = tmp_path / "car.rnx.gz"
    args = [
        "ubx",
        str(source),
        "-o",
        str(path),
        "--use",
        "E",
        "--meas",
        "L",
        "--version",
        "4",
        "--marker",
        "CAR",
    ]
    assert main(args) == 0
    report = capsys.readouterr()
    assert "skipped_epochs=1" in report.err
    data = rp.load(path)
    assert data.attrs["version"] == 4.02 and data.attrs["marker_name"] == "CAR"
    assert data.sv.item() == "E04" and set(data.data_vars) == {"L5I"}
    assert main(args) == 1
    for bad in (source, tmp_path / "data.txt"):
        assert main(["ubx", str(source), "-o", str(bad)]) == 1
    assert main(["ubx", str(source), "-o", str(tmp_path / "other.rnx"), "-u", "S"]) == 1


def test_cli_ubx_precision_and_reset(tmp_path):
    pytest.importorskip("netCDF4")
    from rinexpy.cli import main

    source = tmp_path / "large.ubx"
    source.write_bytes(rawx(1, row(7, 5, cp=-1447627302.12345), status=3))
    nc = tmp_path / "large.nc"
    rnx = tmp_path / "large.rnx"
    assert main(["ubx", str(source), "-o", str(nc)]) == 0
    with rp.load(nc) as ds:
        assert ds.L5A.item() == -1447627302.12345
        assert ds.S5A.attrs["units"] == "dB-Hz"
        assert ds.receiver_clock_reset.item()
    assert main(["ubx", str(source), "-o", str(rnx)]) == 1
    assert main(["ubx", str(source), "-o", str(rnx), "--wrap-phase"]) == 0
    assert rp.load(rnx, useindicators=True).L5Alli.item() == 1


def test_cli_ubx_grid_correction(tmp_path):
    from rinexpy.cli import main

    path = tmp_path / "rover.ubx"
    path.write_bytes(rawx(344798.603, row()) + rawx(344798.803, row()))
    out = tmp_path / "aligned.rnx"
    args = ["ubx", str(path), "-o", str(out), "--align-clock", "0.2"]
    assert main([*args, "0.001"]) == 1
    assert not out.exists()
    assert main([*args, "0.005"]) == 0
    obs = rp.load(out)
    assert obs.time.values[0] == np.datetime64("2018-11-28T23:46:38.600")
    np.testing.assert_array_equal(obs.receiver_clock_offset, [0.003, 0.003])
    np.testing.assert_allclose(obs.C1C, 21e6 - 299792458 * 0.003, atol=0.0005, rtol=0)
    np.testing.assert_allclose(obs.L1C, 100e6 - 1575.42e6 * 0.003, atol=0.0005, rtol=0)
