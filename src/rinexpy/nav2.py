"""RINEX-2 navigation message reader."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from ._common import fortran_float
from ._io import opener
from ._nav import NavBatch, nav_blocks, nav_dataset, nav_times, pack_nav
from ._time import normalize_tlim, parse_nav2_epoch
from ._types import FileLike, TimeLimit
from .headers import navheader2

log = logging.getLogger(__name__)

# Number of additional SV-data lines after the epoch line, per system letter.
_NL_BY_SYS: dict[str, int] = {"G": 7, "R": 3, "E": 7}

#: Per-system NAV field names. The order is **load-bearing**: the values are
#: positionally extracted from the raw ``D``-exponent stream.
_FIELDS_BY_SYS: dict[str, list[str]] = {
    "G": [
        "SVclockBias",
        "SVclockDrift",
        "SVclockDriftRate",
        "IODE",
        "Crs",
        "DeltaN",
        "M0",
        "Cuc",
        "Eccentricity",
        "Cus",
        "sqrtA",
        "Toe",
        "Cic",
        "Omega0",
        "Cis",
        "Io",
        "Crc",
        "omega",
        "OmegaDot",
        "IDOT",
        "CodesL2",
        "GPSWeek",
        "L2Pflag",
        "SVacc",
        "health",
        "TGD",
        "IODC",
        "TransTime",
        "FitIntvl",
    ],
    "R": [
        "SVclockBias",
        "SVrelFreqBias",
        "MessageFrameTime",
        "X",
        "dX",
        "dX2",
        "health",
        "Y",
        "dY",
        "dY2",
        "FreqNum",
        "Z",
        "dZ",
        "dZ2",
        "AgeOpInfo",
    ],
    "E": [
        "SVclockBias",
        "SVclockDrift",
        "SVclockDriftRate",
        "IODnav",
        "Crs",
        "DeltaN",
        "M0",
        "Cuc",
        "Eccentricity",
        "Cus",
        "sqrtA",
        "Toe",
        "Cic",
        "Omega0",
        "Cis",
        "Io",
        "Crc",
        "omega",
        "OmegaDot",
        "IDOT",
        "DataSrc",
        "GALWeek",
        "SISA",
        "health",
        "BGDe5a",
        "BGDe5b",
        "TransTime",
    ],
}

#: File-type letter -> system letter for RINEX 2 NAV.
_FILETYPE_TO_SYS: dict[str, str] = {"N": "G", "G": "R", "E": "E"}


def rinexnav2(
    fn: FileLike,
    *,
    tlim: TimeLimit = None,
    records: bool = False,
) -> xr.Dataset:
    """Read a RINEX-2 navigation file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of a RINEX-2 NAV file (any compression
        recognized by :func:`rinexpy._io.opener` is fine).
    tlim:
        Inclusive clock-epoch bounds as datetimes, NumPy datetime64 values
        or ISO strings. Explicit offsets are converted to UTC clock readings.
        No adjustment for GPS/UTC leap seconds is made.
    records:
        If True, return one row per broadcast in file order. Both
        ``time`` and ``sv`` are coordinates on the ``record`` dimension.
        Repeated PRNs keep their original labels. Use e.g.
        ``nav.where(nav.sv == "G01", drop=True)`` to select a satellite.
        Keep the default False for solvers that expect a (time, sv) grid.

    Returns
    -------
    xarray.Dataset
        Coords ``time`` (``datetime64[ns]``) and ``sv`` (string). One data
        variable per Keplerian/orbital field for the file's system. GLONASS
        positions/velocities/accelerations are converted to meters.
        Missing and malformed numeric cells remain NaN. Corrupt cells
        are logged once per file.
        In the default layout, duplicate broadcasts for one satellite and epoch are assigned
        suffixes (e.g. ``G06_1``, ``G06_2``) in file order, as in NAV 3.

        Clock epochs retain their native time scales. The ``time_system``
        coordinate follows ``sv`` or ``record`` (e.g. ``GPS`` for GPS and
        ``GLO`` for GLONASS in UTC hours). A global ``time_system`` attribute
        is present when one scale applies to the entire dataset.

    Raises
    ------
    NotImplementedError
        If the file contains a RINEX-2 NAV system other than ``G``, ``R``,
        or ``E``.
    """
    tlim = normalize_tlim(tlim)
    if isinstance(fn, (str, Path)):
        fn = Path(fn).expanduser()

    with opener(fn) as f:
        header = navheader2(f)

        try:
            sv_letter = _FILETYPE_TO_SYS[header["filetype"]]
        except KeyError as e:
            raise NotImplementedError(
                f"unhandled RINEX-2 NAV system {header.get('systems')} ({fn})"
            ) from e
        batch = NavBatch(_FIELDS_BY_SYS[sv_letter])
        nl_extra = _NL_BY_SYS[sv_letter]

        epoch_cache: dict[str, datetime] = {}
        for line, body in nav_blocks(f):
            key = line[2:22]
            t = epoch_cache.get(key)
            if t is None:
                try:
                    t = parse_nav2_epoch(line)
                except ValueError:
                    continue
                epoch_cache[key] = t

            # NAV files can be ordered by satellite or transmission time,
            # so an epoch beyond the window does not end the search.
            if tlim is not None and not tlim[0] <= t <= tlim[1]:
                continue

            if len(body) < nl_extra:
                log.warning("skipping truncated NAV 2 record at %s for PRN %s", t, line[:2])
                continue
            raw = pack_nav(line, body, 3)
            if sv_letter == "E":
                # The Galileo layout here has no spare after GALWeek.
                # Discard a padded fourth slot on broadcast line 5.
                raw = raw[: 22 * 19] + raw[23 * 19 :]
            sv = sv_letter + line[:2].replace(" ", "0")
            batch.add(sv, t, raw, record=len(batch.times) if records else None)

    nav = nav_dataset({sv_letter: batch}, records=records)

    nav.attrs["version"] = header["version"]
    nav.attrs["svtype"] = [sv_letter]
    nav.attrs["rinextype"] = "nav"
    if isinstance(fn, Path):
        nav.attrs["filename"] = fn.name

    if "ION ALPHA" in header and "ION BETA" in header:
        alpha = header["ION ALPHA"]
        beta = header["ION BETA"]
        a_coef = [fortran_float(alpha[2 + i * 12 : 2 + (i + 1) * 12]) for i in range(4)]
        b_coef = [fortran_float(beta[2 + i * 12 : 2 + (i + 1) * 12]) for i in range(4)]
        nav.attrs["ionospheric_corr_GPS"] = np.hstack((a_coef, b_coef))

    return nav


def navtime2(fn: FileLike) -> np.ndarray:
    """Return all unique epoch timestamps in a RINEX-2 NAV file.

    Parameters
    ----------
    fn:
        Path or open text stream.

    Returns
    -------
    numpy.ndarray
        Sorted, unique ``datetime64[ms]`` array of epoch times.
    """
    with opener(fn) as f:
        header = navheader2(f)
        try:
            sv_letter = _FILETYPE_TO_SYS[header["filetype"]]
        except KeyError as e:
            raise NotImplementedError(
                f"unhandled RINEX-2 NAV system {header.get('systems')} ({fn})"
            ) from e
        nl_extra = _NL_BY_SYS[sv_letter]

        heads = (line for line, body in nav_blocks(f) if len(body) >= nl_extra)
        return nav_times(heads, version=2)


__all__ = ["navtime2", "rinexnav2"]
