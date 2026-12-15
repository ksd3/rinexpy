"""Tests for the rinexpy CLI."""

from __future__ import annotations

import pytest

from rinexpy.cli import build_parser, main

from .conftest import fixture


def test_build_parser_smoke():
    parser = build_parser()
    ns = parser.parse_args(["read", "x.10o"])
    assert ns.cmd == "read"
    assert ns.file == "x.10o"


def test_parser_times_subcommand():
    parser = build_parser()
    ns = parser.parse_args(["times", "x.10o"])
    assert ns.cmd == "times"


def test_parser_requires_subcommand():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_cli_times(capsys):
    fn = str(fixture("demo.10o"))
    rc = main(["times", fn])
    assert rc == 0
    out = capsys.readouterr().out
    assert "2 epochs" in out


def test_cli_info(capsys):
    fn = str(fixture("demo.10o"))
    rc = main(["info", fn])
    assert rc == 0
    out = capsys.readouterr().out
    assert "RINEX VERSION" in out or "rinextype" in out


def test_cli_read(capsys):
    fn = str(fixture("minimal2.10o"))
    rc = main(["read", fn])
    assert rc == 0
    out = capsys.readouterr().out
    assert "xarray" in out.lower() or "<xarray" in out


def test_cli_convert(tmp_path):
    pytest.importorskip("netCDF4")
    src = fixture("demo.10o")
    out_dir = tmp_path
    rc = main(["convert", str(src.parent), src.name, "--out", str(out_dir)])
    assert rc == 0
    # Output file should exist
    assert (out_dir / f"{src.name}.nc").is_file()


def test_cli_unknown_file_returns_error():
    rc = main(["read", "/no/such/file.10o"])
    assert rc == 1


@pytest.mark.parametrize("kind", ["source", "symlink", "hardlink", "archive"])
def test_decimate_protects_input_and_existing_products(tmp_path, kind):
    import rinexpy as rp

    pytest.importorskip("netCDF4")
    source = tmp_path / "original.10o"
    source.write_bytes(fixture("demo.10o").read_bytes())
    out = tmp_path / "out.nc"
    if kind == "source":
        out = source
    elif kind == "hardlink":
        out.hardlink_to(source)
    elif kind == "symlink":
        out.symlink_to(source)
    else:
        rp.load(fixture("demo.10n"), out=out)
        rp.load(fixture("demo.10o"), out=out)
    old = out.read_bytes()
    assert main(["decimate", str(source), "--interval", "60", "-o", str(out)]) == 1
    assert out.read_bytes() == old
    assert source.read_bytes() == fixture("demo.10o").read_bytes()


@pytest.mark.parametrize("archive", [False, True])
def test_decimate_writes_subset_from_rinex_or_mixed_archive(tmp_path, archive):
    import rinexpy as rp

    pytest.importorskip("netCDF4")
    source = fixture("demo.10o")
    if archive:
        rp.load(source, out=tmp_path / "original.nc", useindicators=True)
        source = tmp_path / "original.nc"
        rp.load(fixture("demo.10n"), out=source)
    out = tmp_path / "out.nc"
    assert main(["decimate", str(source), "--interval", "60", "-o", str(out)]) == 0
    with rp.load(out) as obs:
        assert obs.sizes["time"] == 1 and "L1lli" in obs
    if archive:
        assert set(rp.rinexinfo(source)["rinextype"]) == {"nav", "obs"}


@pytest.mark.parametrize("interval", ["-1", "0", "nan", "inf", "30"])
def test_decimate_invalid_source_or_interval(tmp_path, interval):
    out = tmp_path / "result.nc"
    name = "demo.10n" if interval == "30" else "demo.10o"
    assert main(["decimate", str(fixture(name)), "--interval", interval, "-o", str(out)]) == 1
    assert not out.exists()


def test_convert_reports_missing_or_empty_directory(tmp_path):
    target = tmp_path / "out"
    assert main(["convert", str(tmp_path / "missing"), "-o", str(target)]) == 1
    assert main(["convert", str(tmp_path), "*.rnx", "-o", str(target)]) == 1


def test_convert_reports_partial_success_and_keeps_valid_results(tmp_path):
    pytest.importorskip("netCDF4")
    (tmp_path / "ok.10o").write_bytes(fixture("demo.10o").read_bytes())
    (tmp_path / "bad.10o").write_text("not valid rinex")
    target = tmp_path / "out"
    assert main(["convert", str(tmp_path), "*.10o", "-o", str(target), "-j", "2"]) == 1
    assert (target / "ok.10o.nc").is_file()
    assert not (target / "bad.10o.nc").exists()


def test_splice_preserves_observations_and_never_writes_partial_results(tmp_path):
    import rinexpy as rp

    pytest.importorskip("netCDF4")
    source = str(fixture("demo.10o"))
    out = tmp_path / "merged.nc"
    assert main(["splice", source, str(tmp_path / "missing"), "-o", str(out)]) == 1
    assert main(["splice", source, str(fixture("demo.10n")), "-o", str(out)]) == 1
    assert not out.exists()
    assert main(["splice", source, source, "-o", str(out)]) == 0
    with rp.load(out) as merged:
        assert merged.equals(rp.load(source, useindicators=True))
    original = out.read_bytes()
    assert main(["splice", source, "-o", str(out)]) == 1
    assert original == out.read_bytes()


def test_spp_prints_real_fix_and_selected_satellites(capsys):
    args = ["spp", str(fixture("14601736.18o")), str(fixture("14601736.18n"))]
    assert main([*args, "--raim"]) == 0
    output = capsys.readouterr().out
    assert "5 satellites  G03 G07 G09 G23 G30" in output
    assert "position ECEF (m)" in output and "RAIM exclusions  none" in output
    assert "2018-06-22T06:17:30" in output
    assert main([*args, "--dual-frequency", "--epoch", "-1"]) == 0
    assert "2018-06-22T06:18:00" in capsys.readouterr().out


def test_spp_reports_unsolved_or_unsupported_requests(capsys):
    args = ["spp", str(fixture("14601736.18o")), str(fixture("14601736.18n"))]
    for options in (["-t", "3"], ["-u", "E"], ["--elevation-mask", "89"]):
        assert main([*args, *options]) == 1
        assert "position ECEF" not in capsys.readouterr().out


def test_spp_troposphere_option_and_effective_cutoff(capsys):
    args = ["spp", str(fixture("14601736.18o")), str(fixture("14601736.18n"))]
    assert main([*args, "--tropo-mapping", "niell", "--elevation-mask", "1"]) == 0
    output = capsys.readouterr().out
    assert "troposphere  niell  minimum elevation  3 deg (requested 1 deg)" in output
    assert main([*args, "--tropo-mapping", "none", "--elevation-mask", "1"]) == 0
    output = capsys.readouterr().out
    assert "troposphere  none  minimum elevation  1 deg" in output
    assert "requested" not in output


def test_ppp_on_archive_of_matched_products(tmp_path, capsys, caplog):
    pytest.importorskip("netCDF4")
    from rinexpy.netcdf import write_dataset

    from .test_otl import SAMPLE_BLQ
    from .test_polar_motion import _pole_file
    from .test_ppp_driver import _synth_session

    obs, orbit, clk, truth = _synth_session(n_epochs=24)
    archive = tmp_path / "session.nc"
    obs.attrs["position"] = truth
    for name, data in [("OBS", obs), ("SP3", orbit), ("CLK", clk)]:
        write_dataset(data, archive, group=name)
    args = ["ppp", str(archive), str(archive), str(archive)]
    assert main([*args, "--n-epochs", "20", "--estimate-zwd", "--adaptive-slips"]) == 0
    result = capsys.readouterr().out
    assert "20 epochs" in result and "zenith wet delay" in result
    assert "position ECEF" in result
    assert main([*args, "--n-epochs", "0"]) == 1
    assert main([*args, "--max-gf-step-m", "0.5"]) == 1
    assert main([*args, "--max-code-residual-m", "0"]) == 1
    assert main([*args, "--no-code-screen"]) == 0
    assert main([*args, "--satellite-antenna"]) == 1
    assert "requires --antex" in caplog.text
    stations = tmp_path / "station.blq"
    stations.write_text(SAMPLE_BLQ)
    assert main([*args, "--blq", str(stations), "OSLO", "--solid-tides"]) == 0
    assert "ocean loading for OSLO with 11 constituents" in capsys.readouterr().out
    assert main([*args, "--blq", str(stations), "ALIC"]) == 1
    assert "missing BLQ station ALIC" in caplog.text
    assert main([*args, "--ocean-constituents", "342"]) == 1
    assert "requires --blq" in caplog.text
    eop = tmp_path / "eop.txt"
    grid = tmp_path / "pole.txt"
    grid.write_text(_pole_file().read())
    suffix = " 0.15 0.39 0.1 0.0001 0.002 0.001 0 0 0 0 0 0"
    eop.write_text(f"2023 12 31 60309{suffix}\n2024 1 1 60310{suffix}\n2024 1 2 60311{suffix}\n")
    assert main([*args, "--ocean-pole-grid", str(grid)]) == 1
    assert "requires --pole-eop" in caplog.text
    assert main([*args, "--pole-eop", str(eop), "--ocean-pole-grid", str(grid)]) == 0
    assert "IERS 2018 pole tide and ocean pole load" in capsys.readouterr().out


def test_rtk_reports_float_fixed_and_failure(capsys, caplog):
    import rinexpy as rp

    obs = str(fixture("14601736.18o"))
    nav = str(fixture("14601736.18n"))
    args = ["rtk", obs, obs, nav]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert "float, 5 satellites" in first and "approximate base position" in first
    assert "receiver clock" not in first

    xyz = rp.rinexobs(obs).attrs["position"]
    calibrated = [
        *args,
        "-t",
        "-1",
        "--sigma-pr",
        "0.01",
        "--sigma-phase",
        "0.001",
        "--base-pos",
        *map(str, xyz),
    ]
    assert main(calibrated) == 0
    last = capsys.readouterr().out
    assert "fixed, 5 satellites" in last and "4 fixed ambiguities" in last
    assert "rover minus base ECEF (m)" in last and "approximate base position" not in last
    for options in (["--epoch", "3"], ["--elevation-mask", "89"], ["--code", "C2W"]):
        assert main([*args, *options]) == 1
        assert "position ECEF" not in capsys.readouterr().out
    assert "insufficient_satellites" in caplog.text
    assert rp.rtk_from_rinex(obs, obs, nav, epoch=0).status.item() == "float"


def test_clock_stability_csv_keeps_counts_and_blank_estimates(capsys, tmp_path):
    import csv

    path = tmp_path / "pair.clk"
    header = f"{'3.04                 C                    M':65}RINEX VERSION / TYPE\n"
    header += f"{'   GPS':65}TIME SYSTEM ID\n{'':65}END OF HEADER\n"
    path.write_text(
        header
        + "".join(
            f"AR {name} 2024 04 09 00 00 {t:09.6f} 1 {bias:.14E}\n"
            for t in range(6)
            for name, bias in [("ST01", (t // 3) * 1e-3), ("ST02", 0)]
        )
    )
    cmd = ["stability", str(path), "ST01", "ST02", "--tau", "1", "2"]
    assert main([*cmd, "--max-step", "0.0005"]) == 0
    first, second = csv.DictReader(capsys.readouterr().out.splitlines())
    assert first["n_oadev"] == first["n_mdev"] == "2"
    assert first["n_ohdev"] == "0" and first["ohdev"] == ""
    assert second["tdev_s"] == "" and second["n_mdev"] == "0"
    assert main(cmd) == 0
    first = next(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert first["n_oadev"] == "4" and float(first["oadev"]) > 0
    assert main(["stability", str(path), "ST01", "UNKNOWN"]) == 1


@pytest.mark.parametrize("command", ["spp", "rtk"])
def test_archive_screen_summary(command, capsys):
    obs = str(fixture("14601736.18o"))
    inputs = [obs, obs] if command == "rtk" else [obs]
    args = [command, *inputs, str(fixture("14601736.18n"))]
    assert main([*args, "--exclude-lnav-conflicts"]) == 0
    assert "LNAV archive  0 conflicting issues, 0 shared orbits" in capsys.readouterr().err
    assert main(args) == 0
    assert "LNAV archive" not in capsys.readouterr().err


def test_tdcp_csv_has_exact_status_and_velocity(capsys):
    import csv

    import rinexpy as rp

    obs, nav = str(fixture("14601736.18o")), str(fixture("14601736.18n"))
    args = ["tdcp", obs, nav, "--exclude-lnav-conflicts"]
    assert main(args) == 0
    result = capsys.readouterr()
    assert "LNAV archive" in result.err
    rows = list(csv.DictReader(result.out.splitlines()))
    assert len(rows) == 3
    assert rows[0]["end_gpst"] == "2018-06-22T06:17:30.000000000"
    assert rows[0]["status"] == "no_previous_epoch"
    assert rows[0]["interval_s"] == rows[0]["east_m_s"] == ""
    expected = rp.tdcp_from_rinex(obs, nav, exclude_lnav_conflicts=True)
    assert rows[1]["status"] == "ok" and rows[1]["n_used"] == "5"
    assert float(rows[1]["east_m_s"]) == expected.velocity_enu_m_s.values[1, 0]
    assert float(rows[1]["dz_m"]) == expected.displacement_m.values[1, 2]
    assert float(rows[1]["clock_change_s"]) == expected.clock_change_s.values[1]
    assert main([*args, "--lag", "2"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert rows[1]["status"] == "no_previous_epoch"
    assert float(rows[2]["interval_s"]) == 30
    assert main([*args, "--max-gap", "10"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert rows[2]["status"] == "gap" and rows[2]["dz_m"] == ""
    assert main([*args, "--lag", "0"]) == 1
    assert capsys.readouterr().out == ""


def test_tdcp_csv_keeps_picoseconds(monkeypatch, capsys):
    import rinexpy.tdcp as module

    track = module.tdcp_from_rinex(fixture("14601736.18o"), fixture("14601736.18n"))
    track.coords["time_residual_ps"] = ("time", [2, 20, 919])
    monkeypatch.setattr(module, "tdcp_from_rinex", lambda *args, **kwargs: track)
    assert main(["tdcp", "obs", "nav"]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert rows[1].startswith("2018-06-22T06:17:30.000000000002,")
    assert rows[3].startswith("2018-06-22T06:18:00.000000000919,")


@pytest.mark.parametrize("command", ["spp", "rtk", "tdcp"])
def test_cli_health_policy(command, capsys):
    obs = str(fixture("14601736.18o"))
    inputs = [obs, obs] if command == "rtk" else [obs]
    args = [command, *inputs, str(fixture("14601736.18n")), "--respect-health-updates"]
    assert main(args) == 1
    assert capsys.readouterr().out == ""
    assert main([*args, "--selection", "available"]) == 0
    assert "GPS health updates applied" in capsys.readouterr().err


def test_program_version_is_separate_from_rinex_version(capsys):
    import rinexpy as rp

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"rinexpy {rp.__version__}"
    args = build_parser().parse_args(["ubx", "file.ubx", "-o", "obs.rnx", "--version", "4"])
    assert args.version == 4


@pytest.mark.parametrize(
    ("native", "jit", "expected"),
    [(False, False, "numpy"), (True, True, "native"), (False, True, "numba")],
)
def test_backends_reports_compatible_kernels(capsys, monkeypatch, native, jit, expected):
    import json

    import numpy as np

    import rinexpy as rp
    from rinexpy import _jit, _native

    monkeypatch.setattr(_native, "_HAVE_NATIVE", native)
    monkeypatch.setattr(_native, "rotate_enu", None)
    monkeypatch.setattr(_native, "decode_sp3_fields", object())
    monkeypatch.setenv("RINEXPY_USE_NATIVE", "yes")
    monkeypatch.setattr(_jit, "is_enabled", lambda: jit)
    assert main(["backends"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rinexpy"] == rp.__version__
    assert result["packages"]["numpy"] == np.__version__
    assert result["gzip_reader"].endswith("File")
    assert result["fixed_width_observations"] == expected
    assert result["native_kernels"]["observations"] == native
    assert not result["native_kernels"]["enu"]
    assert result["native_kernels"]["sp3_read"]
