"""Argparse-based CLI: ``rinexpy <subcommand>``.

Subcommands:

- ``backends`` — show active readers and installed accelerators as JSON.
- ``read``    — read a single file and print/save the dataset.
- ``ubx``     — convert receiver observations to RINEX or NetCDF.
- ``rtcm3``   — convert a station recording to RINEX or NetCDF.
- ``times``   — print just the epoch timestamps.
- ``info``    — print the parsed header.
- ``convert`` — batch-convert a directory to NetCDF.
- ``stability`` — compare two receivers in a RINEX clock product.
- ``ppp``     — estimate a static GPS position from SP3 and CLK products.
- ``rtk``     — solve a short GPS L1 baseline from a pair of stations.
- ``spp``     — solve a GPS fix from observations and broadcast navigation.
- ``tdcp``    — export GPS phase displacement and velocity as CSV.
- ``splice`` and ``decimate`` — join or downsample observations.

The CLI is intentionally argparse-based so we have zero runtime deps beyond
NumPy/xarray; users wanting fancier UX can wrap a Typer/Click frontend
around the importable functions in :mod:`rinexpy.api`.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

from . import __version__

log = logging.getLogger(__name__)


def _receiver_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("file", help="binary recording, optionally gzip compressed")
    parser.add_argument(
        "-o", "--out", required=True, help="new .rnx, .crx, .rnx.gz, .crx.gz or .nc file"
    )
    parser.add_argument("--marker", help="station name to include in the output")
    parser.add_argument("-u", "--use", nargs="+", choices=list("CEGIJRS"), help="constellations")
    parser.add_argument("-m", "--meas", nargs="+", help="measurement prefixes such as C1 L1")
    parser.add_argument("-t", "--tlim", nargs=2, metavar=("START", "STOP"), help="GPS time bounds")
    parser.add_argument(
        "--version", type=int, choices=(3, 4), help="RINEX major version (default 3)"
    )
    parser.add_argument(
        "--strict", action="store_true", help="fail on damaged or unsupported measurements"
    )
    parser.add_argument(
        "--wrap-phase",
        action="store_true",
        help="shift overflowing phases by whole cycles in RINEX and mark discontinuities",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with subcommands.

    Returns
    -------
    argparse.ArgumentParser
        Fully-configured parser. Tested at unit-test level by
        ``tests/test_cli.py``.
    """
    parser = argparse.ArgumentParser(prog="rinexpy", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--verbose", "-v", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "backends",
        help="show default readers, package versions and available native kernels as JSON",
        description="Print a reproducible environment summary. The fixed-width reader is the "
        "default for plain observations. Compact RINEX and other products can use separate "
        "native kernels automatically. Per-call overrides and input formats can change the path.",
    )
    p_read = sub.add_parser("read", help="read a file and print the dataset")
    p_read.add_argument("file")
    p_read.add_argument("-o", "--out", help="write NetCDF to PATH (dir or .nc)")
    p_read.add_argument(
        "-u",
        "--use",
        nargs="+",
        help="restrict to these GNSS systems",
        choices=list("CEGIJRS"),
    )
    p_read.add_argument("-m", "--meas", nargs="+", help="restrict to these measurement labels")
    p_read.add_argument(
        "-t",
        "--tlim",
        nargs=2,
        metavar=("START", "STOP"),
        help="restrict to this time window (ISO 8601)",
    )
    p_read.add_argument("--useindicators", action="store_true", help="include LLI/SSI columns")
    p_read.add_argument(
        "--strict",
        action="store_false",
        dest="fast",
        help="disable speculative preallocation",
    )
    p_read.add_argument(
        "--interval", type=float, help="decimate to this many seconds between epochs"
    )

    ubx = sub.add_parser("ubx", help="convert UBX-RXM-RAWX to RINEX or NetCDF observations")
    _receiver_options(ubx)
    ubx.add_argument(
        "--align-clock",
        type=float,
        nargs=2,
        metavar=("INTERVAL_S", "MAX_OFFSET_S"),
        help="correct clock offsets from a known sampling grid, in seconds",
    )

    rtcm = sub.add_parser("rtcm3", help="convert RTCM3 MSM4-7 to RINEX or NetCDF observations")
    _receiver_options(rtcm)
    rtcm.add_argument(
        "--reference-time",
        required=True,
        metavar="GPST",
        help="GPS calendar date or timestamp within half a week of the first observation",
    )
    rtcm.add_argument("--station-id", type=int, help="choose one station ID (0 to 4095)")
    rtcm.add_argument(
        "--glonass-channel",
        action="append",
        nargs=2,
        metavar=("SV", "CHANNEL"),
        help="supply a missing channel, e.g. --glonass-channel R06 -4 (repeatable)",
    )
    rtcm.add_argument(
        "--beidou-time",
        choices=("BDT", "GPS"),
        default="BDT",
        help="time scale of BeiDou counters, GPS for some early recordings",
    )

    stability = sub.add_parser("stability", help="compare two receiver clocks as a CSV table")
    stability.add_argument("file", help="RINEX CLK analysis file")
    stability.add_argument("station_a", help="exact first station ID (A minus B)")
    stability.add_argument("station_b", help="exact second station ID")
    stability.add_argument("--tau", nargs="+", type=float, help="averaging times in seconds")
    stability.add_argument("--interval", type=float, help="nominal sample interval in seconds")
    stability.add_argument("--max-step", type=float, help="split on changes larger than N seconds")

    p_times = sub.add_parser("times", help="print just the epoch timestamps")
    p_times.add_argument("file")

    p_info = sub.add_parser("info", help="print the parsed header")
    p_info.add_argument("file")

    p_conv = sub.add_parser("convert", help="batch convert a directory to NetCDF")
    p_conv.add_argument("indir", help="directory containing RINEX files")
    p_conv.add_argument("glob", help="filename glob pattern", default="*", nargs="?")
    p_conv.add_argument("-o", "--out", required=True, help="output directory")
    p_conv.add_argument("-u", "--use", nargs="+", choices=list("CEGIJRS"))
    p_conv.add_argument("-m", "--meas", nargs="+")
    p_conv.add_argument("--useindicators", action="store_true")
    p_conv.add_argument("--strict", action="store_false", dest="fast")
    p_conv.add_argument(
        "-j",
        "--workers",
        type=int,
        default=None,
        help="number of parallel worker processes (0 = all CPUs)",
    )

    # SPP: solve a single-point position from one epoch of OBS+NAV.
    p_spp = sub.add_parser("spp", help="GPS single-point positioning fix from OBS + NAV")
    p_spp.add_argument("obs", help="OBS file")
    p_spp.add_argument("nav", help="NAV file")
    p_spp.add_argument("-t", "--epoch", type=int, default=0, help="epoch index to fix (default 0)")
    p_spp.add_argument("-u", "--use", nargs="+", choices=list("CEGIJRS"), default=["G"])

    p_spp.add_argument(
        "--dual-frequency", action="store_true", help="Use ionosphere-free L1/L2 code"
    )
    p_spp.add_argument("--raim", action="store_true", help="Test and exclude faulty ranges")
    p_spp.add_argument("--sigma-pr", type=float, default=5.0, help="Range noise in metres for RAIM")
    p_spp.add_argument(
        "--elevation-mask",
        type=float,
        default=7.0,
        help="Minimum elevation in degrees (default 7, at least 3 with tropospheric modelling)",
    )
    p_spp.add_argument(
        "--tropo-mapping",
        choices=["saastamoinen", "niell", "none"],
        default="saastamoinen",
        help="Standard-atmosphere slant model, or none to leave delays uncorrected",
    )
    p_spp.add_argument("--selection", choices=["nearest", "available"], default="nearest")

    # RTK: fix a rover position with a base receiver.
    p_rtk = sub.add_parser("rtk", help="RTK fix from rover + base OBS + NAV")
    p_rtk.add_argument("rover", help="rover OBS file")
    p_rtk.add_argument("base", help="base OBS file")
    p_rtk.add_argument("nav", help="NAV file")
    p_rtk.add_argument(
        "--base-pos",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="known base ECEF coordinates in metres",
    )
    p_rtk.add_argument(
        "-t",
        "--epoch",
        type=int,
        default=0,
        help="Rover index after processing earlier pairs for lock (-1 for last, default 0)",
    )
    p_rtk.add_argument("--antex", help="Receiver antenna and radome calibrations for both sites")
    p_rtk.add_argument("--code", help="Common GPS L1 tracking code, e.g. C1C")
    p_rtk.add_argument("--selection", choices=["nearest", "available"], default="nearest")
    p_rtk.add_argument("--elevation-mask", type=float, default=10.0, help="Minimum degrees")
    p_rtk.add_argument("--sigma-pr", type=float, default=0.5, help="Code noise per receiver (m)")
    p_rtk.add_argument("--sigma-phase", type=float, default=0.005, help="Phase noise (m)")
    p_rtk.add_argument("--ratio-threshold", type=float, default=3.0, help="Integer ratio test")
    p_rtk.add_argument("--min-likelihood-ratio", type=float, default=10_000.0)
    p_rtk.add_argument("--max-gap", type=float, help="Break lock after this gap (s)")
    p_tdcp = sub.add_parser(
        "tdcp",
        help="export GPS L1 phase displacement and velocity as CSV",
        description="Write one row per observation epoch to stdout. Each GPST time ends an "
        "interval. Blank estimates indicate missing or rejected solutions. Check status.",
    )
    p_tdcp.add_argument("obs", help="OBS file")
    p_tdcp.add_argument("nav", help="NAV file")
    p_tdcp.add_argument("--code", help="GPS L1 code to pair with phase, e.g. C1C")
    p_tdcp.add_argument("--lag", type=int, default=1, help="Interval length in samples (default 1)")
    p_tdcp.add_argument("--max-gap", type=float, help="Largest adjacent step in seconds")
    p_tdcp.add_argument("--elevation-mask", type=float, default=10.0, help="Minimum degrees")
    p_tdcp.add_argument("--max-residual", type=float, default=0.10, help="Residual limit in metres")
    p_tdcp.add_argument("--selection", choices=["nearest", "available"], default="nearest")
    p_tdcp.add_argument(
        "--station-xyz",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Approximate fixed ECEF position in metres, for stationary receivers only",
    )
    for command in (p_spp, p_rtk, p_tdcp):
        command.add_argument(
            "--respect-health-updates",
            action="store_true",
            help="Retire models after a health warning (requires --selection available)",
        )
        command.add_argument(
            "--exclude-lnav-conflicts",
            action="store_true",
            help="Remove disputed LNAV issues using the entire archive, including later messages",
        )

    # PPP: solve precise point position with IGS SP3 + CLK.
    p_ppp = sub.add_parser("ppp", help="PPP solve using SP3 + CLK precise products")
    p_ppp.add_argument("obs", help="OBS file")
    p_ppp.add_argument("sp3", help="precise SP3 ephemeris")
    p_ppp.add_argument("clk", help="precise clock products")
    p_ppp.add_argument(
        "--n-epochs",
        type=int,
        default=None,
        help="cap the number of epochs processed (default all)",
    )

    screen = p_ppp.add_mutually_exclusive_group()
    screen.add_argument(
        "--max-code-residual-m",
        type=float,
        default=1000.0,
        help="Reject gross range outliers beyond this distance from the median (m)",
    )
    screen.add_argument(
        "--no-code-screen",
        dest="max_code_residual_m",
        action="store_const",
        const=None,
        help="Disable gross range rejection",
    )
    p_ppp.add_argument("--no-prior", action="store_true", help="Initialize from measured code")
    p_ppp.add_argument(
        "--satellite-antenna", action="store_true", help="Apply GPS calibrations from --antex"
    )
    p_ppp.add_argument("--solid-tides", action="store_true", help="Model solid-Earth displacements")
    p_ppp.add_argument(
        "--blq",
        nargs=2,
        metavar=("FILE", "SITE"),
        help="Apply ocean loading for an explicit BLQ site, e.g. --blq stations.blq ALIC",
    )
    p_ppp.add_argument(
        "--ocean-constituents",
        type=int,
        choices=(11, 342),
        help="Use 11 direct tides (default) or 342 with the ocean extra",
    )
    p_ppp.add_argument("--pole-eop", help="Apply solid pole tide from an IERS C04 file")
    p_ppp.add_argument("--ocean-pole-grid", help="Add Desai ocean pole loading using --pole-eop")
    p_ppp.add_argument("--pole-convention", choices=("2010", "2018"), default="2018")
    p_ppp.add_argument("--wind-up", action="store_true", help="Correct carrier phase wind-up")
    p_ppp.add_argument("--estimate-zwd", action="store_true", help="Estimate zenith wet delay")
    p_ppp.add_argument("--antex", help="ANTEX calibrations for the receiver antenna")
    p_ppp.add_argument("--marker", action="store_true", help="Apply antenna-to-marker offsets")
    p_ppp.add_argument("--adaptive-slips", action="store_true", help="Check for unreported slips")
    p_ppp.add_argument("--max-gf-step-m", type=float, help="Optional geometry-free step guard")
    p_ppp.add_argument(
        "--elevation-mask", type=float, default=7.0, help="Minimum elevation in degrees"
    )

    # Splice: concatenate two or more files along the time axis.
    p_splice = sub.add_parser("splice", help="concatenate OBS files along time")
    p_splice.add_argument("files", nargs="+", help="input files (sorted by epoch)")
    p_splice.add_argument("-o", "--out", required=True, help="new NetCDF path (.nc)")

    # Decimate: down-sample to a coarser cadence.
    p_dec = sub.add_parser("decimate", help="down-sample OBS file to a coarser cadence")
    p_dec.add_argument("file")
    p_dec.add_argument("-o", "--out", required=True, help="output NetCDF path")
    p_dec.add_argument(
        "--interval", type=float, required=True, help="target seconds between epochs"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Top-level entry point for ``python -m rinexpy`` / installed script.

    Parameters
    ----------
    argv:
        Optional argument list (for testing). Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code: 0 on success, 1 on error.
    """
    parser = build_parser()
    ns = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if ns.verbose else logging.WARNING)

    try:
        if ns.cmd == "backends":
            return _cmd_backends()
        if ns.cmd == "read":
            return _cmd_read(ns)
        if ns.cmd in ("ubx", "rtcm3"):
            return _cmd_receiver(ns)
        if ns.cmd == "stability":
            return _cmd_stability(ns)
        if ns.cmd == "times":
            return _cmd_times(ns)
        if ns.cmd == "info":
            return _cmd_info(ns)
        if ns.cmd == "convert":
            return _cmd_convert(ns)
        if ns.cmd == "spp":
            return _cmd_spp(ns)
        if ns.cmd == "tdcp":
            return _cmd_tdcp(ns)
        if ns.cmd == "rtk":
            return _cmd_rtk(ns)
        if ns.cmd == "ppp":
            return _cmd_ppp(ns)
        if ns.cmd == "splice":
            return _cmd_splice(ns)
        if ns.cmd == "decimate":
            return _cmd_decimate(ns)
    except (ValueError, LookupError, OSError, ImportError) as e:
        log.error("%s", e)
        return 1
    return 0


def _cmd_backends() -> int:
    """Show reader choices without timing imports or disclosing local file paths."""
    import json
    import platform
    from importlib.metadata import PackageNotFoundError, version

    from . import _jit, _native
    from ._io import _gzip_backend
    from .crinex import _has_native_decoder

    versions: dict[str, str | None] = {}
    for name in (
        "numpy",
        "xarray",
        "pandas",
        "rinexpy-native",
        "numba",
        "isal",
        "hatanaka",
        "ncompress",
        "dask",
        "zarr",
        "netCDF4",
        "h5netcdf",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    decoder = "numpy"
    if _native.is_enabled():
        decoder = "native"
    elif _jit.is_enabled():
        decoder = "numba"
    gzip_reader, _ = _gzip_backend()
    report = {
        "rinexpy": __version__,
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "packages": versions,
        "fixed_width_observations": decoder,
        "gzip_reader": f"{gzip_reader.__module__}.{gzip_reader.__name__}",
        "native_kernels": {
            "observations": _native.is_available(),
            "crinex": _has_native_decoder(),
            "sp3_read": _native.decode_sp3_fields is not None,
            "sp3_interpolation": _native.have_interpolate_sp3(),
            "clk_read": _native.decode_clk_fields is not None,
            "rtcm_msm": _native.have_decode_msm(),
            "spp": _native.have_spp_solve(),
            "kalman_epoch": _native.have_kalman_epoch_update(),
            "enu": _native.rotate_enu is not None,
            "lambda": _native.have_lambda_ils(),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_read(ns: argparse.Namespace) -> int:
    """Implement ``rinexpy read``."""
    from .api import load

    data = load(
        ns.file,
        ns.out,
        use=ns.use,
        tlim=tuple(ns.tlim) if ns.tlim else None,
        meas=ns.meas,
        useindicators=ns.useindicators,
        fast=ns.fast,
        interval=ns.interval,
        verbose=ns.verbose,
    )
    try:
        print(data)
    finally:
        for ds in data.values() if isinstance(data, dict) else [data]:
            ds.close()
    return 0


def _cmd_receiver(ns: argparse.Namespace) -> int:
    """Export one receiver recording, preserving full precision for NetCDF."""
    from .netcdf import check_destination, write_dataset
    from .rtcm_obs import load_rtcm3
    from .ubx_obs import load_ubx
    from .writer import to_rinex_obs

    out = Path(ns.out).expanduser()
    check_destination(ns.file, out)
    if out.exists() or out.is_symlink():
        raise ValueError(f"{out} already exists. Choose a new output file")
    netcdf = out.suffix.lower() == ".nc"
    if netcdf and (ns.version is not None or ns.wrap_phase):
        raise ValueError("--version and --wrap-phase apply only to RINEX output")
    name = out.with_suffix("") if out.suffix.lower() in {".gz", ".bz2", ".zip"} else out
    if not netcdf and name.suffix.lower() not in {".rnx", ".crx"}:
        raise ValueError("choose .rnx or .crx with optional compression, or .nc")
    bounds = tuple(ns.tlim) if ns.tlim else None
    if ns.cmd == "rtcm3":
        channels: dict[str, int] = {}
        for sv, value in ns.glonass_channel or ():
            channel = int(value)
            if channels.setdefault(sv, channel) != channel:
                raise ValueError(f"conflicting frequency channels for {sv}")
        data = load_rtcm3(
            ns.file,
            reference_time=ns.reference_time,
            station_id=ns.station_id,
            use=ns.use,
            meas=ns.meas,
            tlim=bounds,
            marker_name=ns.marker,
            beidou_time=ns.beidou_time,
            glonass_channels=channels,
            strict=ns.strict,
        )
    else:
        data = load_ubx(
            ns.file, use=ns.use, meas=ns.meas, marker_name=ns.marker, tlim=bounds, strict=ns.strict
        )
        if ns.align_clock:
            from .receiver_clock import align_receiver_clock

            interval, limit = ns.align_clock
            data = align_receiver_clock(data, interval, max_offset_s=limit)
    if not data.data_vars:
        source = "RTCM3 MSM" if ns.cmd == "rtcm3" else "RXM-RAWX"
        raise ValueError(f"no supported {source} measurements in the requested selection")
    if netcdf:
        write_dataset(data, out, group="OBS")
    else:
        to_rinex_obs(data, out, version=ns.version, wrap_phase=ns.wrap_phase)
    print(f"wrote {out} from {data.sizes['time']} epochs and {data.sizes['sv']} satellites")
    for key in (
        "skipped_epochs",
        "skipped_measurements",
        "skipped_frames",
        "skipped_signals",
        "missing_glonass_channels",
        "checksum_errors",
        "truncated_frames",
    ):
        if count := data.attrs.get(key):
            print(f"{key}={count}", file=sys.stderr)
    return 0


def _cmd_stability(ns: argparse.Namespace) -> int:
    """Write a machine-readable stability table, leaving unsupported windows blank."""
    import csv

    from .clk import load_receiver_clocks
    from .stability import clock_stability
    from .time_transfer import receiver_clock_difference

    data = load_receiver_clocks(ns.file, stations=[ns.station_a, ns.station_b], types=["AR", "DR"])
    difference = receiver_clock_difference(data, ns.station_a, ns.station_b, max_step_s=ns.max_step)
    result = clock_stability(difference, ns.tau, sample_interval_s=ns.interval)
    if ns.verbose:
        log.info(
            "%s minus %s, %d shared epochs, %d breaks, %.9g s nominal interval",
            ns.station_a,
            ns.station_b,
            difference.size,
            difference.clock_break.values.sum(),
            result.attrs["sample_interval_s"],
        )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    names = ["oadev", "mdev", "tdev", "ohdev", "n_oadev", "n_mdev", "n_ohdev"]
    writer.writerow(["tau_s", *("tdev_s" if k == "tdev" else k for k in names)])
    for row in zip(result.tau.values, *(result[k].values for k in names), strict=True):
        writer.writerow([value if math.isfinite(value) else "" for value in row])
    return 0


def _cmd_times(ns: argparse.Namespace) -> int:
    """Implement ``rinexpy times``."""
    from .api import gettime

    arr = gettime(ns.file)
    print(f"{ns.file}: {arr.size} epochs")
    if arr.size:
        print(f"first: {arr[0]}")
        print(f"last:  {arr[-1]}")
    return 0


def _cmd_info(ns: argparse.Namespace) -> int:
    """Implement ``rinexpy info``."""
    from .headers import rinexheader

    hdr = rinexheader(ns.file)
    for k, v in hdr.items():
        print(f"{k}: {v!r}")
    return 0


def _cmd_convert(ns: argparse.Namespace) -> int:
    """Implement ``rinexpy convert``."""
    from .api import batch_convert

    written = batch_convert(
        ns.indir,
        ns.glob,
        ns.out,
        use=ns.use,
        meas=ns.meas,
        useindicators=ns.useindicators,
        fast=ns.fast,
        verbose=ns.verbose,
        workers=ns.workers,
        raise_on_error=True,
    )
    print(f"wrote {len(set(written))} file(s)")
    return 0


def _print_position(xyz, lla, clock_s: float | None = None) -> None:
    """Print the frame, coordinate order and units alongside a receiver fix."""
    print(f"position ECEF (m)  {xyz[0]:.4f}  {xyz[1]:.4f}  {xyz[2]:.4f}")
    print(f"lat / lon / height  {lla[0]:.8f} deg / {lla[1]:.8f} deg / {lla[2]:.3f} m")
    if clock_s is not None:
        print(f"receiver clock bias  {clock_s * 1e9:.2f} ns")


def _print_lnav_audit(attrs: dict) -> None:
    if attrs.get("respect_health_updates"):
        print("GPS health updates applied", file=sys.stderr)
    if "lnav_conflicts" in attrs:
        print(
            f"LNAV archive  {attrs['lnav_conflicts']} conflicting issues, "
            f"{attrs['lnav_orbit_collisions']} shared orbits, "
            f"{attrs['lnav_unchecked_count']} unchecked rows",
            file=sys.stderr,
        )


def _cmd_spp(ns: argparse.Namespace) -> int:
    """Solve one GPS observation epoch using its applicable broadcasts."""
    from .spp import spp_from_rinex

    if set(ns.use) != {"G"}:
        raise ValueError("spp currently supports GPS only (-u G)")
    track = spp_from_rinex(
        ns.obs,
        ns.nav,
        epoch=ns.epoch,
        dual_frequency=ns.dual_frequency,
        raim=ns.raim,
        sigma_pr=ns.sigma_pr,
        elevation_mask_deg=ns.elevation_mask,
        apply_tropo=ns.tropo_mapping != "none",
        tropo_mapping="niell" if ns.tropo_mapping == "niell" else "saastamoinen",
        selection=ns.selection,
        exclude_lnav_conflicts=ns.exclude_lnav_conflicts,
        respect_health_updates=ns.respect_health_updates,
    )
    _print_lnav_audit(track.attrs)
    fix = track.isel(time=0)
    cutoff = fix.attrs["effective_elevation_mask_deg"]
    if fix.status.item() != "ok":
        raise ValueError(
            f"no GPS fix at epoch {ns.epoch} ({fix.status.item()}, minimum elevation {cutoff:g} deg)"
        )
    used = fix.sv.values[fix.used.values]
    print(f"{fix.time.values} GPS, {used.size} satellites  {' '.join(used)}")
    requested = f" (requested {ns.elevation_mask:g} deg)" if cutoff != ns.elevation_mask else ""
    print(
        f"troposphere  {fix.attrs['tropo_mapping']}  minimum elevation  {cutoff:g} deg{requested}"
    )
    _print_position(
        fix.position.values,
        (fix.latitude_deg.item(), fix.longitude_deg.item(), fix.height_m.item()),
        fix.clock_bias_s.item(),
    )
    print(f"PDOP  {fix.PDOP.item():.2f}")
    if ns.raim:
        rejected = fix.sv.values[fix.excluded.values]
        print(f"RAIM exclusions  {' '.join(rejected) if rejected.size else 'none'}")
    return 0


def _cmd_tdcp(ns: argparse.Namespace) -> int:
    """Keep missing intervals and precise GPS time tags in a velocity export."""
    import csv

    import numpy as np

    from .tdcp import tdcp_from_rinex

    track = tdcp_from_rinex(
        ns.obs,
        ns.nav,
        receiver_ecef_m=ns.station_xyz,
        lag=ns.lag,
        code=ns.code,
        max_gap_s=ns.max_gap,
        selection=ns.selection,
        elevation_mask_deg=ns.elevation_mask,
        max_residual_m=ns.max_residual,
        exclude_lnav_conflicts=ns.exclude_lnav_conflicts,
        respect_health_updates=ns.respect_health_updates,
    )
    _print_lnav_audit(track.attrs)
    stamps = track.time.values.astype("datetime64[ns]").astype(str)
    extra = track.coords.get("time_residual_ps")
    if extra is not None:
        stamps = np.char.add(stamps, np.char.mod("%03d", extra.values))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "end_gpst",
            "status",
            "n_used",
            "n_excluded",
            "interval_s",
            "dx_m",
            "dy_m",
            "dz_m",
            "east_m_s",
            "north_m_s",
            "up_m_s",
            "clock_change_s",
        )
    )
    columns = (
        stamps,
        track.status.values,
        track.n_used.values,
        track.excluded.values.sum(axis=1),
        track.interval_s.values,
        *track.displacement_m.values.T,
        *track.velocity_enu_m_s.values.T,
        track.clock_change_s.values,
    )
    for stamp, status, used, excluded, *values in zip(*columns, strict=True):
        fields = [x if math.isfinite(x) else "" for x in values]
        writer.writerow((stamp, status, used, excluded, *fields))
    return 0


def _cmd_rtk(ns: argparse.Namespace) -> int:
    """Report a GPS L1 solution with an explicit ambiguity status."""
    from .rtk_rinex import rtk_from_rinex

    track = rtk_from_rinex(
        ns.rover,
        ns.base,
        ns.nav,
        base_position_ecef=ns.base_pos,
        epoch=ns.epoch,
        antex=ns.antex,
        code=ns.code,
        selection=ns.selection,
        exclude_lnav_conflicts=ns.exclude_lnav_conflicts,
        respect_health_updates=ns.respect_health_updates,
        elevation_mask_deg=ns.elevation_mask,
        sigma_pr=ns.sigma_pr,
        sigma_phase=ns.sigma_phase,
        ratio_threshold=ns.ratio_threshold,
        min_likelihood_ratio=ns.min_likelihood_ratio,
        max_gap_s=ns.max_gap,
    )
    _print_lnav_audit(track.attrs)
    fix = track.isel(time=0)
    status = fix.status.item()
    if status not in ("float", "partial", "fixed"):
        raise ValueError(f"no RTK solution at epoch {ns.epoch} ({status})")
    print(f"{fix.time.values} GPS, {status}, {fix.n_used.item()} satellites")
    if ns.base_pos is None:
        print("Using approximate base position from the observation header")
    _print_position(
        fix.position.values,
        (fix.latitude_deg.item(), fix.longitude_deg.item(), fix.height_m.item()),
    )
    x, y, z = fix.baseline.values
    print(f"rover minus base ECEF (m)  {x:.4f}  {y:.4f}  {z:.4f}")
    print(
        f"reference {fix.reference_sv.item()}, {fix.n_fixed.item()} fixed ambiguities, "
        f"{fix.carry_over_count.item()} carried over"
    )
    return 0


def _cmd_ppp(ns: argparse.Namespace) -> int:
    """Estimate a static GPS position and optionally the zenith wet delay."""
    from contextlib import ExitStack

    from .antex import load_antex, receiver_antenna
    from .api import rinexobs
    from .clk import load_clk
    from .eop import load_eop
    from .netcdf import open_product
    from .ppp import ppp_solve
    from .qc import detect_slips
    from .sp3 import load_sp3
    from .tides import load_ocean_pole_grid

    if ns.n_epochs is not None and ns.n_epochs < 1:
        raise ValueError("--n-epochs must be positive")
    ocean = None
    if ns.blq:
        from .otl import read_blq

        path, site = ns.blq
        ocean = read_blq(path).get(site)
        if ocean is None:
            raise ValueError(f"missing BLQ station {site} in {path}")
    elif ns.ocean_constituents is not None:
        raise ValueError("--ocean-constituents requires --blq FILE SITE")
    if ns.ocean_pole_grid and not ns.pole_eop:
        raise ValueError("--ocean-pole-grid requires --pole-eop")
    if ns.satellite_antenna and not ns.antex:
        raise ValueError("--satellite-antenna requires --antex")
    if ns.max_gf_step_m is not None and not ns.adaptive_slips:
        raise ValueError("--max-gf-step-m requires --adaptive-slips")
    with ExitStack() as stack:
        obs = stack.enter_context(rinexobs(ns.obs, use="G", useindicators=True))
        orbit = (
            stack.enter_context(open_product(Path(ns.sp3).expanduser(), "SP3"))
            if Path(ns.sp3).suffix.lower() == ".nc"
            else load_sp3(ns.sp3, mask_missing=True)
        )
        clocks = (
            stack.enter_context(open_product(Path(ns.clk).expanduser(), "CLK"))
            if Path(ns.clk).suffix.lower() == ".nc"
            else load_clk(ns.clk, use="G")
        )
        antenna = None
        calibrations = None
        if ns.antex:
            calibrations = load_antex(ns.antex)
            antenna = receiver_antenna(calibrations, obs)
            if antenna is None:
                raise ValueError("no matching receiver antenna in calibration file")
        masks = None
        if ns.adaptive_slips:
            masks = detect_slips(
                obs, bands=(1, 2), adaptive=True, as_mask=True, max_gf_step_m=ns.max_gf_step_m
            )["slips_by_sv"]
        fix = ppp_solve(
            obs,
            orbit,
            clocks,
            initial_position_ecef=(0.0, 0.0, 0.0) if ns.no_prior else None,
            elevation_mask_deg=ns.elevation_mask,
            max_epochs=ns.n_epochs,
            max_code_residual_m=ns.max_code_residual_m,
            estimate_zwd=ns.estimate_zwd,
            antenna=antenna,
            apply_marker_offset=ns.marker,
            apply_wind_up=ns.wind_up,
            apply_solid_tides=ns.solid_tides,
            ocean_loading=ocean,
            ocean_constituents=ns.ocean_constituents or 11,
            pole_eop=load_eop(ns.pole_eop) if ns.pole_eop else None,
            ocean_pole_grid=load_ocean_pole_grid(ns.ocean_pole_grid)
            if ns.ocean_pole_grid
            else None,
            pole_convention=ns.pole_convention,
            satellite_antennas=calibrations if ns.satellite_antenna else None,
            slip_masks=masks,
        )
    print(f"static GPS estimate from {fix['n_epochs']} epochs")
    if ns.blq:
        print(f"ocean loading for {ns.blq[1]} with {ns.ocean_constituents or 11} constituents")
    if ns.pole_eop:
        loading = " and ocean pole load" if ns.ocean_pole_grid else ""
        print(f"IERS {ns.pole_convention} pole tide{loading}")
    excluded = sum(len(row["code_outliers"]) for row in fix["trace"])
    if excluded:
        print(f"excluded {excluded} satellite observations with gross range errors")
    _print_position(fix["position"], fix["lla"], fix["clock_bias_s"])
    if ns.estimate_zwd:
        print(f"final zenith wet delay  {fix['zwd_m']:.4f} m")
        print(f"final zenith total delay  {fix['ztd_m']:.4f} m")
    return 0


def _cmd_splice(ns: argparse.Namespace) -> int:
    """Implement ``rinexpy splice`` — concatenate OBS files along time."""
    from .netcdf import write_dataset
    from .tools import concat_files

    out = _new_observation_output(ns.files, ns.out)
    ds = concat_files(ns.files, strict=True, useindicators=True, product="obs")
    write_dataset(ds, out, group="OBS")
    print(f"wrote {out} ({ds.sizes['time']} epochs)")
    return 0


def _new_observation_output(inputs: list[str], output: str) -> Path:
    """Require a new destination, protecting all sources and prior results."""
    from .netcdf import check_destination

    path = Path(output).expanduser()
    for source in inputs:
        check_destination(source, path)
    if path.exists() or path.is_symlink():
        raise ValueError(f"{path} already exists. Choose a new output file")
    if path.suffix.lower() != ".nc":
        raise ValueError("choose a NetCDF output ending in .nc")
    return path


def _cmd_decimate(ns: argparse.Namespace) -> int:
    """Downsample OBS without replacing an input, archive, or unrelated output."""
    from .api import load, rinexobs
    from .netcdf import write_dataset

    if not math.isfinite(ns.interval) or ns.interval <= 0:
        raise ValueError("decimation interval must be finite and positive")
    out = _new_observation_output([ns.file], ns.out)
    archive = Path(ns.file).suffix.lower() == ".nc"
    reader = rinexobs if archive else load
    with reader(ns.file, interval=ns.interval, useindicators=True) as ds:
        if not archive and ds.attrs.get("rinextype") != "obs":
            raise ValueError("decimate requires observation data")
        write_dataset(ds, out, group="OBS")
        print(f"wrote {out} ({ds.sizes.get('time', 0)} epochs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
