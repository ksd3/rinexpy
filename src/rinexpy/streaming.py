"""Stream observation files as bounded xarray datasets."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from itertools import islice

import numpy as np
import xarray as xr

from . import _jit, _native
from ._crinex_io import numeric_rows
from ._io import opener, probe_source
from ._time import normalize_interval, normalize_tlim
from ._types import FileLike, MeasSelection, SystemSelection, TimeLimit
from .headers import obsheader3, rinexinfo
from .obs2 import _iter_obs2_chunks
from .obs3 import _assemble_obs3, _attach_obs3_attrs, _can_pack_rows, _iter_obs3_epochs


def _iter_obs3_chunks(
    fn: FileLike,
    *,
    chunk_size: int,
    use: SystemSelection,
    tlim: TimeLimit,
    interval: float | int | timedelta | None,
    meas: MeasSelection,
    useindicators: bool,
) -> Iterator[xr.Dataset]:
    systems = {use} if isinstance(use, str) else (set(use) if use is not None else None)
    native = _native.is_enabled()
    jit = not native and _jit.is_enabled()
    with opener(fn) as f:
        hdr = obsheader3(f, use=systems, meas=meas)
        if hdr["rinextype"] != "obs" or int(hdr["version"]) not in (3, 4):
            raise ValueError("expected a RINEX 3 or 4 observation file")
        compact = numeric_rows(f, fn, hdr["fields"], useindicators) if not jit else None
        epochs = _iter_obs3_epochs(
            f,
            hdr,
            tlim=normalize_tlim(tlim),
            interval=normalize_interval(interval),
            compact=compact,
            buffered=chunk_size > 1
            and _can_pack_rows(
                fn, f, hdr, native, compact, portable=chunk_size >= 128 and interval is None
            ),
        )
        while True:
            # One iterator owns the decimation state for the entire file.
            chunk = _assemble_obs3(
                islice(epochs, chunk_size),
                hdr,
                useindicators=useindicators,
                use_native=native,
                use_jit=jit,
                numeric=compact is not None,
            )
            count = chunk.sizes["time"]
            if count:
                _attach_obs3_attrs(chunk, hdr, fn=fn)
                yield chunk
            if count < chunk_size:
                return


def _epoch_coordinates(ds: xr.Dataset) -> None:
    """Keep metadata aligned even if a flag occurs only in a later chunk."""
    n = ds.sizes["time"]
    coords: dict[str, tuple] = {}
    offsets = ds.attrs.pop("time_offset", None)
    if "receiver_clock_offset" not in ds.coords:
        if offsets is None:
            offsets = np.full(n, np.nan)
        coords["receiver_clock_offset"] = ("time", offsets, {"units": "s"})
    if "epoch_flag" not in ds.coords:
        coords["epoch_flag"] = ("time", np.zeros(n, dtype=np.int8))
    if ds.attrs["version"] >= 4.02 and "time_residual_ps" not in ds.coords:
        coords["time_residual_ps"] = ("time", np.zeros(n, dtype=np.int16), {"units": "ps"})
    if coords:
        ds.coords.update(coords)


def iter_obs_chunks(
    fn: FileLike,
    *,
    chunk_size: int = 256,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    interval: float | int | timedelta | None = None,
    meas: MeasSelection = None,
    useindicators: bool = False,
) -> Iterator[xr.Dataset]:
    """Read RINEX 2, 3 or 4 observations in independent time blocks.

    Parameters
    ----------
    fn:
        Observation path or text stream, including a one-way pipe. Plain
        text, Hatanaka, ZIP, gzip and bzip2 inputs stream directly. The
        LZW decoder may materialize its payload before the first yield.
    chunk_size:
        Maximum number of selected epochs per block, default 256.
    use, tlim, interval, meas, useindicators:
        Same selection and indicator options as :func:`rinexpy.rinexobs`.
        Time bounds are inclusive. Decimation spans block boundaries.

    Yields
    ------
    xarray.Dataset
        A time block with only the satellites seen in that block. Receiver
        clock offsets in seconds and epoch flags are time coordinates, so
        ``xr.concat(blocks, dim="time", join="outer")`` preserves metadata.
        Missing offsets are NaN. A normal epoch has flag zero.

    Raises
    ------
    ValueError
        If the file is not an observation file, the chunk size is not a
        positive integer or the supplied time bounds are invalid.

    Examples
    --------
    >>> counts = [part.sizes["time"] for part in iter_obs_chunks(
    ...     "tests/data/demo.10o", chunk_size=1, meas="C1"
    ... )]
    >>> counts
    [1, 1]
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    with probe_source(fn) as fn:
        info = rinexinfo(fn)
        if info["rinextype"] != "obs" or int(info["version"]) not in (1, 2, 3, 4):
            raise ValueError("expected a RINEX observation file")
        reader = _iter_obs2_chunks if int(info["version"]) < 3 else _iter_obs3_chunks
        for chunk in reader(
            fn,
            chunk_size=chunk_size,
            use=use,
            meas=meas,
            useindicators=useindicators,
            tlim=normalize_tlim(tlim),
            interval=interval,
        ):
            _epoch_coordinates(chunk)
            yield chunk


def iter_obs3_epochs(
    fn: FileLike,
    *,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    interval: float | int | timedelta | None = None,
    meas: MeasSelection = None,
    useindicators: bool = False,
) -> Iterator[tuple[datetime, xr.Dataset]]:
    """Stream one RINEX 3 or 4 observation epoch at a time.

    Parameters
    ----------
    fn:
        Observation file or text stream, including one-way input.
    use, tlim, interval, meas, useindicators:
        Same selection options as :func:`iter_obs_chunks`.

    Yields
    ------
    tuple
        A Python datetime and a one-epoch dataset. The dataset retains
        sub-microsecond timing. Epochs without selected satellites are
        skipped. For higher throughput use :func:`iter_obs_chunks`.

    Raises
    ------
    ValueError
        If the input has the wrong type or the time limits are invalid.
    """
    for chunk in _iter_obs3_chunks(
        fn,
        chunk_size=1,
        use=use,
        tlim=tlim,
        interval=interval,
        meas=meas,
        useindicators=useindicators,
    ):
        if chunk.sizes["sv"]:
            yield chunk.time.values[0].astype("datetime64[us]").item(), chunk


__all__ = ["iter_obs3_epochs", "iter_obs_chunks"]
