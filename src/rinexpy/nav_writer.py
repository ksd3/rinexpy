"""Write RINEX 3 broadcast ephemerides from a dense or compact dataset."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import xarray as xr

from ._nav import KM_FIELDS, NAV_LABEL, glonass_frame_offset, utc_week_seconds
from .nav3 import _FIELDS_BY_SYS, _GLONASS_EXTRA, _nullable_fields, _system_fields

_BLANK = " " * 19
_FORMAT = "% 19.12E"
_TIME_SEPARATORS = str.maketrans("-T:", "   ")


def _prn(label: str) -> tuple[str, int]:
    """Return the physical PRN and numeric duplicate number."""
    match = NAV_LABEL.fullmatch(label)
    if not match or label[0] not in _FIELDS_BY_SYS:
        raise ValueError(f"unsupported NAV satellite label {label!r}")
    return match[1], int(match[2] or 0)


def _rows(
    labels: list[str],
    stamps: list[str],
    present: np.ndarray | None,
) -> Iterator[tuple[str, str, int | tuple[int, int]]]:
    """Yield only occupied grid slots, or compact records in original order."""
    if present is None:
        for i, label in enumerate(labels):
            yield _prn(label)[0], stamps[i], i
    else:
        # Sort _10 after _9 so reading the emitted PRNs regenerates the
        # original duplicate suffixes, even on a reordered dataset.
        prns = [_prn(label) for label in labels]
        for j in sorted(range(len(labels)), key=prns.__getitem__):
            for index in np.flatnonzero(present[:, j]):
                i = int(index)
                yield prns[j][0], stamps[i], (i, j)


def _blocks(ds: xr.Dataset, version: float) -> Iterator[str]:
    compact = "record" in ds.dims
    dims = ("record",) if compact else ("time", "sv")
    if "time" not in ds.coords or "sv" not in ds.coords:
        raise ValueError("NAV datasets require time and sv coordinates")
    if ds.time.dims != dims[:1] or ds.sv.dims != dims[-1:]:
        raise ValueError("expected (time, sv) or (record,) NAV layout")

    times = ds.time.values
    if times.dtype.kind != "M" or not np.array_equal(times, times.astype("datetime64[s]")):
        raise ValueError("NAV epochs must be valid whole-second datetimes")
    stamps = [
        t.translate(_TIME_SEPARATORS) for t in np.datetime_as_string(times, unit="s").tolist()
    ]
    labels = ds.sv.values.astype(str).tolist()
    shape = tuple(ds.sizes[dim] for dim in dims)
    # A compact row explicitly denotes a broadcast. On a sparse grid,
    # an absent clock bias does not imply that the orbit is absent.
    present = None if compact else np.zeros(shape, dtype=bool)

    # Resolve each xarray variable and field layout once. Keep absent
    # orbit, clock and status inputs blank. Legacy auxiliary fields
    # retain their historical zero defaults.
    source_version = float(ds.attrs.get("version", 3.04))
    layouts = {}
    zero = np.broadcast_to(0.0, shape)
    blank = np.broadcast_to(np.nan, shape)
    for system in {label[0] for label in labels if label}:
        if system not in _FIELDS_BY_SYS:
            raise ValueError(f"unsupported NAV satellite system {system!r}")
        fields = _system_fields(system, version)
        nullable = _nullable_fields(system)
        if present is not None:
            members = [j for j, label in enumerate(labels) if label.startswith(system)]
            # Reader-produced grids group each system's satellites together.
            # Slice that block without copying, but also allow reordered grids.
            selected = (
                slice(members[0], members[-1] + 1)
                if members[-1] - members[0] + 1 == len(members)
                else members
            )
            occupied = np.zeros((len(times), len(members)), dtype=bool)
        columns = []
        for name in fields:
            if name in ds.data_vars:
                values = ds.variables[name].transpose(*dims).values
                if present is not None and not name.startswith("spare"):
                    occupied |= ~np.isnan(values[:, selected])
            else:
                values = blank if name.startswith("spare") or name in nullable else zero
            if system == "R" and name == "MessageFrameTime" and source_version < 3:
                tow = utc_week_seconds(times if compact else times[:, None])
                delta = glonass_frame_offset(tow, values, version=source_version)
                # Preserve blank fields and out-of-range sentinel values.
                values = np.where(np.isfinite(delta), (tow + delta) % 604800, values)
            scale = 0.001 if system in {"R", "S"} and name in KM_FIELDS else 1.0
            columns.append((values, scale))
        if present is not None:
            present[:, selected] = occupied
        n_lines = (len(fields) - 3) // 4
        template = _FORMAT * 3 + ("\n    " + _FORMAT * 4) * n_lines
        layouts[system] = template, 57 + n_lines * 81, columns

    for sv, stamp, index in _rows(labels, stamps, present):
        template, width, columns = layouts[sv[0]]
        data = template % tuple(float(values[index]) * scale for values, scale in columns)
        # A three-digit exponent would push the following field out of
        # alignment. Reject it even if rounding caused the overflow.
        if len(data) != width or "INF" in data:
            raise ValueError(f"{sv} {stamp} contains a value outside the RINEX D19.12 range")
        data = data.replace("E", "D").replace("                NAN", _BLANK)
        yield f"{sv} {stamp}{data}\n"


def write_nav3(ds: xr.Dataset, outpath: Path | str) -> Path:
    """Write RINEX 3 broadcast records for all seven supported systems.

    Parameters
    ----------
    ds:
        The dense ``(time, sv)`` or compact ``(record,)`` layout from
        :func:`rinexpy.nav3.rinexnav3`. GLONASS and SBAS coordinates use SI
        units in memory. Every compact record is written. A grid slot
        is written when at least one non-spare field for that constellation
        is present. Missing clock coefficients stay blank. Duplicate
        satellite suffixes are converted back to repeated PRNs. RINEX 2
        GLONASS frame times are converted from seconds of the UTC day
        to seconds of the UTC week using the dataset's version attribute.
    outpath:
        Destination for the uncompressed ASCII file. Only replaced after
        the complete file has been formatted successfully.

    Returns
    -------
    pathlib.Path
        The output path. The writer emits RINEX 3.05 if GLONASS extension
        fields are present or the source is 3.05 or newer, otherwise 3.04.

    Raises
    ------
    ValueError
        For invalid labels or dimensions, incomplete or fractional epochs,
        infinity, values wider than a D19.12 field, or message types
        that cannot be expressed in RINEX 3.

    Notes
    -----
    This writes a minimal header. Use the compact layout to preserve file
    order. Dense datasets are written in satellite order.
    """
    if "message_type" in ds.coords:
        from .nav4 import _LEGACY

        allowed = {msg for messages in _LEGACY.values() for msg in messages}
        unsupported = set(ds.message_type.values.flat) - allowed - {""}
        if unsupported:
            raise ValueError(f"RINEX 3 cannot represent these message types: {unsupported}")
    out = Path(outpath).expanduser()
    extended = float(ds.attrs.get("version", 3.04)) >= 3.05 or any(
        name in ds.data_vars for name in _GLONASS_EXTRA
    )
    version = 3.05 if extended else 3.04
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="ascii", newline="\n", dir=out.parent, delete=False
        ) as temp:
            tmp = Path(temp.name)
            temp.write(
                f"{version:9.2f}           NAVIGATION DATA     M (MIXED)           "
                "RINEX VERSION / TYPE\n"
                f"{'rinexpy.nav_writer':60s}PGM / RUN BY / DATE\n"
                f"{'':60s}END OF HEADER\n"
            )
            temp.writelines(_blocks(ds, version))
        tmp.replace(out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return out


__all__ = ["write_nav3"]
