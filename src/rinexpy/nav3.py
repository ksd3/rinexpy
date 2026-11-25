"""RINEX-3 navigation message reader.

Batch the fixed-width cells for each constellation. Preserve duplicate
broadcasts for the same satellite and epoch with georinex-style labels
such as ``"E04_1"``, ``"E04_2"``.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from ._io import opener
from ._nav import (
    CLOCK_FIELDS,
    KEPLERIAN_FIELDS,
    KM_FIELDS,
    NavBatch,
    nav_blocks,
    nav_dataset,
    nav_times,
    pack_nav,
)
from ._time import normalize_tlim, parse_nav3_epoch
from ._types import FileLike, TimeLimit
from .headers import navheader3

log = logging.getLogger(__name__)

# Lines per SV record (after the epoch line) per system letter.
_NL_BY_SYS: dict[str, int] = {"C": 7, "E": 7, "G": 7, "J": 7, "R": 3, "S": 3, "I": 7}

#: Per-system field tables. Lengths matter (31 for full Keplerian-style; 15
#: for GLONASS/SBAS), the last few entries are RINEX 3.04 "spare" slots.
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
        "spare0",
        "spare1",
    ],
    "C": [
        "SVclockBias",
        "SVclockDrift",
        "SVclockDriftRate",
        "AODE",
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
        "spare0",
        "BDTWeek",
        "spare1",
        "SVacc",
        "SatH1",
        "TGD1",
        "TGD2",
        "TransTime",
        "AODC",
        "spare2",
        "spare3",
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
    "S": [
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
        "URA",
        "Z",
        "dZ",
        "dZ2",
        "IODN",
    ],
    "J": [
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
        "spare0",
        "spare1",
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
        "spare0",
        "SISA",
        "health",
        "BGDe5a",
        "BGDe5b",
        "TransTime",
        "spare1",
        "spare2",
        "spare3",
    ],
    "I": [
        "SVclockBias",
        "SVclockDrift",
        "SVclockDriftRate",
        "IODEC",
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
        "spare0",
        "IRNWeek",
        "spare1",
        "URA",
        "health",
        "TGD",
        "spare2",
        "TransTime",
        "spare3",
        "spare4",
        "spare5",
    ],
}


# IGS RINEX 3.05 Table A10 adds a fourth GLONASS broadcast orbit line.
_GLONASS_EXTRA = ["StatusFlags", "DeltaTauN", "URAI", "HealthFlags"]


def _system_fields(system: str, version: float) -> list[str]:
    fields = _FIELDS_BY_SYS[system]
    if system == "R" and version >= 3.05:
        return fields + _GLONASS_EXTRA
    return fields


_NULLABLE = frozenset(
    {
        *CLOCK_FIELDS,
        *KEPLERIAN_FIELDS,
        *KM_FIELDS,
        "SVrelFreqBias",
        "Toe",
        "GPSWeek",
        "GALWeek",
        "BDTWeek",
        "IRNWeek",
        "health",
        "SatH1",
        "TransTime",
        "MessageFrameTime",
        "TGD",
        "TGD1",
        "TGD2",
        "BGDe5a",
        "BGDe5b",
        "DataSrc",
    }
)


def _nullable_fields(system: str) -> frozenset[str]:
    if system == "R":
        return frozenset(_system_fields("R", 3.05))
    if system == "G":
        # GPS LNAV issue numbers can legitimately be zero. Missing
        # fields must not identify an upload as issue zero.
        return _NULLABLE | {"IODE", "IODC"}
    return _NULLABLE


def rinexnav3(
    fn: FileLike,
    *,
    use: set[str] | None = None,
    tlim: TimeLimit = None,
    records: bool = False,
) -> xr.Dataset:
    """Read a RINEX-3 navigation file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of a RINEX-3 NAV file.
    use:
        Optional set of single-letter system codes to keep. Records for
        other systems are skipped without parsing.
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
        Dataset with ``time`` and ``sv`` coords. By default, duplicate SV records at the
        same epoch are split into ``Sxx``, ``Sxx_1``, ``Sxx_2`` etc. (matching
        georinex's behavior).

        Clock epochs retain their native time scales. The ``time_system``
        coordinate follows ``sv`` or ``record`` (e.g. ``GPS`` for GPS and
        ``GLO`` for GLONASS in UTC hours). A global ``time_system`` attribute
        is present when one scale applies to the entire dataset.

    Notes
    -----
    Missing or malformed orbit elements, reference epochs, Cartesian
    states and clock coefficients remain NaN. This prevents a blank
    coefficient from being used as an actual zero in orbit propagation.
    The same applies to health, transmission time, group delays and
    Galileo data-source bits. Numeric unknown codes are retained verbatim.
    Missing optional trailing fields
    such as GPS ``FitIntvl`` retain the historical zero default.

    RINEX 3.05 adds GLONASS ``StatusFlags``, ``DeltaTauN`` (seconds),
    ``URAI`` and ``HealthFlags``. Missing or malformed GLONASS FDMA fields
    remain NaN.
    """
    tlim = normalize_tlim(tlim)
    if isinstance(fn, (str, Path)):
        fn = Path(fn).expanduser()

    if isinstance(use, str):
        use = {use}

    with opener(fn) as f:
        header = navheader3(f)
        if int(header["version"]) == 4:
            # Older documentation recommended passing NAV 4 files here.
            # Read their record headers before selecting the field layout.
            from .nav4 import _read_nav4

            return _read_nav4(f, header, fn, use=use, tlim=tlim, records=records)
        return _read_ephemerides(nav_blocks(f), header, fn, use=use, tlim=tlim, records=records)


def _read_ephemerides(
    blocks: Iterable[tuple[str, list[str]]],
    header: dict[Hashable, Any],
    fn: FileLike,
    *,
    use: set[str] | None,
    tlim: tuple[datetime, datetime] | None,
    records: bool,
) -> xr.Dataset:
    """Read NAV 3 broadcast ephemerides."""
    batches: dict[str, NavBatch] = {}
    epoch_cache: dict[str, datetime] = {}

    n_records = 0
    for line, body in blocks:
        system = line[0]
        if system not in _NL_BY_SYS or (use is not None and system not in use):
            continue
        key = line[4:23]
        t = epoch_cache.get(key)
        if t is None:
            try:
                t = parse_nav3_epoch(line)
            except ValueError:
                continue
            epoch_cache[key] = t
        if tlim is not None and not tlim[0] <= t <= tlim[1]:
            continue
        sv = line[:3].replace(" ", "0")
        n_lines = _NL_BY_SYS[system]
        if len(body) < n_lines:
            log.warning("skipping truncated NAV record at %s for %s", t, sv)
            continue
        if system not in batches:
            fields = _system_fields(system, header["version"])
            batches[system] = NavBatch(fields, zero_missing=True, nullable=_nullable_fields(system))
        batch = batches[system]
        # Some BeiDou writers omit the spare *before* BDTWeek as
        # well as the trailing one on line 5. Restore its column before
        # parsing, independently of how many fields are present on line 7.
        if system == "C" and len(body[4].rstrip()) == 42:
            body[4] = body[4][:23] + "\0" * 19 + body[4][23:]
        raw = pack_nav(line, body, 4)

        batch.add(sv, t, raw, record=n_records if records else None)
        n_records += 1

    nav = nav_dataset(batches, records=records)

    if "IONOSPHERIC CORR" in header:
        corr = header["IONOSPHERIC CORR"]
        if "GPSA" in corr and "GPSB" in corr:
            nav.attrs["ionospheric_corr_GPS"] = np.hstack((corr["GPSA"], corr["GPSB"]))
        if "GAL" in corr:
            nav.attrs["ionospheric_corr_GAL"] = corr["GAL"]
        if "QZSA" in corr and "QZSB" in corr:
            nav.attrs["ionospheric_corr_QZS"] = np.hstack((corr["QZSA"], corr["QZSB"]))
        if "BDSA" in corr and "BDSB" in corr:
            nav.attrs["ionospheric_corr_BDS"] = np.hstack((corr["BDSA"], corr["BDSB"]))
        if "IRNA" in corr and "IRNB" in corr:
            nav.attrs["ionospheric_corr_IRN"] = np.hstack((corr["IRNA"], corr["IRNB"]))

    nav.attrs["version"] = header["version"]
    nav.attrs["svtype"] = list(batches)  # Constellations in first-broadcast order.
    nav.attrs["rinextype"] = "nav"
    if isinstance(fn, Path):
        nav.attrs["filename"] = fn.name

    return nav


def navtime3(fn: FileLike) -> np.ndarray:
    """Return all unique epoch timestamps in a RINEX-3 NAV file."""
    with opener(fn) as f:
        header = navheader3(f)
        if int(header["version"]) == 4:
            from .nav4 import _navtime4

            return _navtime4(f)
        heads = (
            line
            for line, body in nav_blocks(f)
            if line[0] in _NL_BY_SYS and len(body) >= _NL_BY_SYS[line[0]]
        )
        return nav_times(heads, version=3)


__all__ = ["navtime3", "rinexnav3"]
