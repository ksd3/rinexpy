"""Public, format-agnostic entry points: ``load``, ``rinexnav``, ``rinexobs``.

These are the functions most users will call. They auto-detect the file type
and dispatch to the right version-specific reader, mirroring
``georinex.load`` / ``georinex.rinexnav`` / ``georinex.rinexobs``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path

import xarray as xr

from ._io import opener, probe_source  # noqa: F401  (re-exported for advanced users)
from ._time import normalize_tlim
from ._types import FileLike, MeasSelection, SystemSelection, TimeLimit
from .clk import load_clk
from .headers import rinexinfo
from .nav2 import rinexnav2
from .nav3 import rinexnav3
from .nav4 import rinexnav4
from .netcdf import check_destination, read_selected, select_product, write_dataset
from .obs2 import rinexobs2
from .obs3 import rinexobs3
from .sp3 import load_sp3

log = logging.getLogger(__name__)


def load(
    rinexfn: FileLike,
    out: Path | str | None = None,
    *,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    overwrite: bool = False,
    fast: bool = True,
    interval: float | int | timedelta | None = None,
    records: bool = False,
    message_types: Iterable[str] | None = None,
):
    """Auto-detect the type of ``rinexfn`` and dispatch to the right reader.

    Supports RINEX 2/3/4 NAV and OBS, RINEX clocks, SP3-a/c/d, and pre-converted ``.nc``
    files. NetCDF products may occupy an identified root dataset or
    named OBS, NAV, SP3 and CLK groups. Multiple products are returned
    as a dict keyed by lower-case product name. Close each NetCDF
    dataset when finished, or use a context manager for a single product.
    NetCDF subsets preserve stored indicators, apply observation prefixes
    and decimation to OBS, and select time and satellites where available.
    A NetCDF output contains the resulting named product groups.

    Parameters
    ----------
    rinexfn:
        Path or open text stream of any supported file.
    out:
        Optional output. May be a directory (the basename + ``.nc`` is used)
        or a ``.nc`` file path.
    use, tlim, useindicators, meas, verbose, fast, interval:
        Forwarded to the underlying readers; see their docstrings.
    overwrite:
        If True, allow ``out`` to be overwritten.
    records:
        For text navigation products, return one row per broadcast in
        file order. See :func:`rinexnav` for the compact layout.
    message_types:
        RINEX 4 navigation message types to retain, e.g. ``"INAV"`` or
        ``["LNAV", "FDMA"]``. Use :func:`load_nav4` for non-ephemeris messages.

    Returns
    -------
    xarray.Dataset | dict
        The parsed dataset or a dict of datasets in a multi-product NetCDF file.

    Raises
    ------
    ValueError
        For unrecognized file types or invalid arguments.
    """
    if verbose:
        logging.basicConfig(level=logging.INFO)

    if isinstance(rinexfn, (str, Path)):
        rinexfn = Path(rinexfn).expanduser()

    outfn = _resolve_outfn(rinexfn, out)
    check_destination(rinexfn, outfn)
    tlim = normalize_tlim(tlim)

    if isinstance(rinexfn, Path) and rinexfn.suffix.lower() == ".nc":
        if records or message_types is not None:
            raise ValueError("records and message_types require a text navigation file")
        return read_selected(
            rinexfn,
            outfn,
            use=_normalize_use(use),
            tlim=tlim,
            overwrite=overwrite,
            meas=meas,
            interval=interval,
        )

    with probe_source(rinexfn) as rinexfn:
        info = rinexinfo(rinexfn)
        rinex_type = info["rinextype"]

        if rinex_type != "nav":
            if message_types is not None:
                raise ValueError("message_types requires a RINEX 4 navigation file")
            if records:
                raise ValueError("records=True requires a RINEX navigation file")
        if rinex_type == "obs":
            data = _read_obs(
                rinexfn,
                int(info["version"]),
                use=use,
                tlim=tlim,
                useindicators=useindicators,
                meas=meas,
                verbose=verbose,
                fast=fast,
                interval=interval,
            )
        elif rinex_type == "nav":
            data = _read_nav(
                rinexfn,
                int(info["version"]),
                use=use,
                tlim=tlim,
                records=records,
                message_types=message_types,
            )
        elif rinex_type == "clk":
            data = load_clk(rinexfn, use=use, tlim=tlim)
        elif rinex_type == "sp3":
            data = select_product(load_sp3(rinexfn), "sp3", use=_normalize_use(use), tlim=tlim)
            if outfn is not None:
                write_dataset(data, outfn, group=None, overwrite=overwrite)
            return data
        else:
            raise ValueError(f"unknown RINEX/SP3 file: {rinexfn}")

    if outfn is not None:
        write_dataset(data, outfn, group=rinex_type.upper(), overwrite=overwrite)
    return data


def _read_nav(
    fn: FileLike,
    version: int,
    *,
    use: SystemSelection,
    tlim: TimeLimit,
    records: bool,
    message_types: Iterable[str] | None,
) -> xr.Dataset:
    if version != 4 and message_types is not None:
        raise ValueError("message_types requires a RINEX 4 navigation file")
    if version == 2:
        return rinexnav2(fn, tlim=tlim, records=records)
    if version == 3:
        return rinexnav3(fn, use=_normalize_use(use), tlim=tlim, records=records)
    if version == 4:
        return rinexnav4(
            fn, use=_normalize_use(use), tlim=tlim, records=records, message_types=message_types
        )
    raise LookupError(f"unsupported RINEX navigation version: {version}")


def rinexnav(
    fn: FileLike,
    outfn: Path | None = None,
    *,
    use: SystemSelection = None,
    group: str = "NAV",
    tlim: TimeLimit = None,
    overwrite: bool = False,
    records: bool = False,
    message_types: Iterable[str] | None = None,
) -> xr.Dataset:
    """Read a RINEX 2, 3 or 4 NAV file (or open a ``.nc`` group).

    Parameters
    ----------
    fn:
        Path or stream of a NAV file or NetCDF file.
    outfn:
        Optional ``.nc`` path to also write to.
    use:
        Optional system-letter set passed to the RINEX 3 or 4 reader
        (RINEX-2 NAV is single-system per file, so this is ignored there).
    group:
        HDF5 group to read from when given a ``.nc`` file. Default ``"NAV"``.
    tlim, overwrite: see :func:`load`.
    records:
        For text inputs, keep a single ``record`` dimension with ``time``
        and ``sv`` coordinates. This preserves repeated broadcasts and
        their original PRNs. Select e.g. ``nav.where(nav.sv == "E04", drop=True)``.
        The default dense grid is suitable for positioning solvers.
    message_types:
        Select RINEX 4 broadcast message types, e.g. ``"FNAV"`` or
        ``["INAV", "FNAV"]``.

    Returns
    -------
    xarray.Dataset
    """
    tlim = normalize_tlim(tlim)
    outfn = Path(outfn).expanduser() if outfn is not None else None
    check_destination(fn, outfn)
    if isinstance(fn, (str, Path)):
        fn = Path(fn).expanduser()
        if fn.suffix.lower() == ".nc":
            if message_types is not None:
                raise ValueError("message_types requires a RINEX 4 navigation file")
            if records:
                raise ValueError("records=True requires a RINEX navigation file")
            product = read_selected(
                fn,
                outfn,
                group=group,
                use=_normalize_use(use),
                tlim=tlim,
                overwrite=overwrite,
            )
            assert isinstance(product, xr.Dataset)
            return product

    with probe_source(fn) as fn:
        info = rinexinfo(fn)
        nav = _read_nav(
            fn,
            int(info["version"]),
            use=use,
            tlim=tlim,
            records=records,
            message_types=message_types,
        )

    if outfn is not None:
        write_dataset(nav, Path(outfn), group=group, overwrite=overwrite)
    return nav


def _read_obs(
    fn: FileLike,
    version: int,
    *,
    use: SystemSelection,
    tlim: TimeLimit,
    useindicators: bool,
    meas: MeasSelection,
    verbose: bool,
    fast: bool,
    interval: float | int | timedelta | None,
) -> xr.Dataset:
    if version not in {1, 2, 3, 4}:
        raise ValueError(f"unsupported RINEX observation version: {version}")
    reader = rinexobs2 if version in {1, 2} else rinexobs3
    return reader(
        fn,
        _normalize_use(use),
        tlim=tlim,
        useindicators=useindicators,
        meas=meas,
        verbose=verbose,
        fast=fast,
        interval=interval,
    )


def rinexobs(
    fn: FileLike,
    outfn: Path | None = None,
    *,
    use: SystemSelection = None,
    group: str = "OBS",
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    overwrite: bool = False,
    fast: bool = True,
    interval: float | int | timedelta | None = None,
) -> xr.Dataset:
    """Read any RINEX 2, 3 or 4 OBS file (or open a ``.nc`` group).

    Parameters mirror :func:`rinexnav` plus the OBS-specific switches
    documented on :func:`rinexpy.obs2.rinexsystem2` and
    :func:`rinexpy.obs3.rinexobs3`.
    """
    tlim = normalize_tlim(tlim)
    outfn = Path(outfn).expanduser() if outfn is not None else None
    check_destination(fn, outfn)
    if isinstance(fn, (str, Path)):
        fn = Path(fn).expanduser()
        if fn.suffix.lower() == ".nc":
            product = read_selected(
                fn,
                outfn,
                group=group,
                use=_normalize_use(use),
                tlim=tlim,
                overwrite=overwrite,
                meas=meas,
                interval=interval,
            )
            assert isinstance(product, xr.Dataset)
            return product

    with probe_source(fn) as fn:
        info = rinexinfo(fn)
        obs = _read_obs(
            fn,
            int(info["version"]),
            use=use,
            tlim=tlim,
            useindicators=useindicators,
            meas=meas,
            verbose=verbose,
            fast=fast,
            interval=interval,
        )

    if outfn is not None:
        write_dataset(obs, Path(outfn), group=group, overwrite=overwrite)
    return obs


def gettime(fn: FileLike, *, precise: bool = False):
    """Extract just the timestamp axis from a RINEX file.

    Parameters
    ----------
    fn:
        Path or open stream of a RINEX OBS, NAV or clock file.
    precise:
        Return a time-indexed DataArray with nanosecond timestamps and,
        when supplied in RINEX 4.02 observations, a ``time_residual_ps``
        coordinate containing the additional picoseconds.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        By default, ``datetime64[ms]`` (NAV) or ``datetime64[us]`` (OBS or clocks).
        Navigation times are unique. Observation epochs retain file order.
    """
    from .nav2 import navtime2
    from .nav3 import navtime3
    from .nav4 import navtime4
    from .obs2 import obstime2
    from .obs3 import obstime3

    with probe_source(fn) as fn:
        info = rinexinfo(fn)
        version = int(info["version"])
        rinex_type = info["rinextype"]
        if rinex_type == "obs":
            reader = obstime2 if version in {1, 2} else obstime3
            return reader(fn, precise=precise)
        if rinex_type == "clk":
            clock_times = load_clk(fn).time
            return clock_times if precise else clock_times.values.astype("datetime64[us]")
        if rinex_type == "nav":
            times = {1: navtime2, 2: navtime2, 3: navtime3, 4: navtime4}[version](fn)
            if precise:
                times = times.astype("datetime64[ns]")
                return xr.DataArray(times, dims="time", coords={"time": times}, name="time")
            return times
        raise ValueError(f"per-epoch times not defined for {info}")


def batch_convert(
    path: Path | str,
    glob: str,
    out: Path | str,
    *,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    useindicators: bool = False,
    meas: MeasSelection = None,
    verbose: bool = False,
    fast: bool = True,
    workers: int | None = None,
) -> list[Path]:
    """Convert every file in ``path`` matching ``glob`` to NetCDF in ``out``.

    Errors on individual files are logged and the conversion continues with
    the next file. The list of successfully converted output paths is
    returned.

    Parameters
    ----------
    path:
        Directory to scan.
    glob:
        Filename glob pattern (e.g. ``"*o"`` or ``"*.rnx.gz"``).
    out:
        Output directory or single output file. If a directory, each input's
        basename + ``.nc`` is used.
    use, tlim, useindicators, meas, verbose, fast:
        Forwarded to :func:`load`.
    workers:
        Number of worker processes. ``None`` (default) or ``1`` runs serially
        in this process. ``> 1`` spawns a ``multiprocessing.Pool`` and
        converts files concurrently. ``0`` or negative means "use all CPUs".

    Returns
    -------
    list[Path]
        Paths that were written, in input order. Files that errored are
        omitted (and the error is logged).
    """
    path = Path(path).expanduser()
    out_p = Path(out).expanduser()
    files = sorted(f for f in path.glob(glob) if f.is_file())

    if workers is None or workers == 1:
        return _batch_serial(
            files,
            out_p,
            use=use,
            tlim=tlim,
            useindicators=useindicators,
            meas=meas,
            verbose=verbose,
            fast=fast,
        )
    return _batch_parallel(
        files,
        out_p,
        workers=workers,
        use=use,
        tlim=tlim,
        useindicators=useindicators,
        meas=meas,
        verbose=verbose,
        fast=fast,
    )


def _batch_serial(
    files: list[Path],
    out_p: Path,
    *,
    use,
    tlim,
    useindicators,
    meas,
    verbose,
    fast,
) -> list[Path]:
    """Convert ``files`` to NetCDF one after another in this process.

    Used by :func:`batch_convert` when ``workers in {None, 1}``.
    """
    written: list[Path] = []
    for fn in files:
        result = _convert_one(
            fn,
            out_p,
            use=use,
            tlim=tlim,
            useindicators=useindicators,
            meas=meas,
            verbose=verbose,
            fast=fast,
        )
        if result is not None:
            written.append(result)
    return written


def _batch_parallel(
    files: list[Path],
    out_p: Path,
    *,
    workers: int,
    use,
    tlim,
    useindicators,
    meas,
    verbose,
    fast,
) -> list[Path]:
    """Convert ``files`` in a ``multiprocessing.Pool`` of ``workers`` procs.

    A ``workers`` value <= 0 maps to ``os.cpu_count()``. The worker
    function is :func:`_convert_one`, which is module-level so it can be
    pickled by ``multiprocessing.Pool.imap``.
    """
    import multiprocessing as mp
    import os

    if workers <= 0:
        workers = os.cpu_count() or 1
    if not files:
        return []

    # Build the per-file argument tuple once; the kwargs are shared.
    job_args = [
        (
            fn,
            out_p,
            use,
            tlim,
            useindicators,
            meas,
            verbose,
            fast,
        )
        for fn in files
    ]

    written: list[Path] = []
    with mp.Pool(processes=min(workers, len(files))) as pool:
        for result in pool.imap(_convert_one_unpacked, job_args):
            if result is not None:
                written.append(result)
    return written


def _convert_one(
    fn: Path,
    out_p: Path,
    *,
    use,
    tlim,
    useindicators,
    meas,
    verbose,
    fast,
) -> Path | None:
    """Convert a single ``fn`` to NetCDF in ``out_p``; log + swallow errors.

    Returns the path of the written NetCDF, or ``None`` on error. Used as
    the unit of work for both the serial and parallel batch paths.
    """
    try:
        load(
            fn,
            out_p,
            use=use,
            tlim=tlim,
            useindicators=useindicators,
            meas=meas,
            verbose=verbose,
            fast=fast,
        )
    except (ValueError, OSError) as e:
        log.error("%s: %s", fn.name, e)
        return None
    return out_p / (fn.name + ".nc") if out_p.is_dir() else out_p


def _convert_one_unpacked(args: tuple) -> Path | None:
    """Adapter that unpacks a positional tuple into ``_convert_one`` kwargs.

    ``multiprocessing.Pool.imap`` only takes a single argument, so we
    bundle the per-job tuple in :func:`_batch_parallel` and unpack here.
    """
    fn, out_p, use, tlim, useindicators, meas, verbose, fast = args
    return _convert_one(
        fn,
        out_p,
        use=use,
        tlim=tlim,
        useindicators=useindicators,
        meas=meas,
        verbose=verbose,
        fast=fast,
    )


def _resolve_outfn(rinexfn: FileLike, out: Path | str | None) -> Path | None:
    """Translate the user-friendly ``out`` arg to a concrete output path.

    - ``None`` → ``None`` (no write).
    - directory → ``directory / "<input.basename>.nc"``.
    - ``*.nc`` → returned as-is.
    """
    if out is None:
        return None
    out_p = Path(out).expanduser()
    if out_p.is_dir():
        if not isinstance(rinexfn, Path):
            raise ValueError("cannot infer output filename for in-memory input")
        return out_p / (rinexfn.name if rinexfn.suffix.lower() == ".nc" else rinexfn.name + ".nc")
    if out_p.suffix.lower() == ".nc":
        return out_p
    raise ValueError(f"don't know how to handle out={out!r}")


def _normalize_use(use: SystemSelection) -> set[str] | None:
    """Coerce a system-selection argument into a `set[str]` or `None`."""
    if use is None:
        return None
    if isinstance(use, str):
        return {use}
    return set(use)


__all__ = [
    "batch_convert",
    "gettime",
    "load",
    "rinexnav",
    "rinexobs",
]
