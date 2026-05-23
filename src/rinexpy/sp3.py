"""SP3-a / SP3-c / SP3-d ephemeris file reader.

The SP3 format is a precise-orbit text format published by the IGS:

- SP3-a / SP3-c / SP3-d: https://files.igs.org/pub/data/format/

Each epoch starts with ``*`` and contains satellite positions (``P``) and
optional velocities (``V``). Numeric fields are decoded in bulk. Complete
epochs follow the satellite order in the header. For partial products,
the record identifiers place each measurement on its own satellite.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import xarray as xr

from ._io import opener
from ._types import FileLike
from ._version import first_nonblank_line

log = logging.getLogger(__name__)

# Only the first 60 columns are needed. Keeping the tag lets us verify
# the satellite order without a Python string lookup for every record.
_RECORD = np.dtype([("tag", "S4"), ("fields", "S14", 4)])
_UNIX_DAY = date(1970, 1, 1).toordinal()


def _orbit_records(
    stream: Iterable[str], times: list[int], offsets: list[int]
) -> Iterator[str]:
    """Yield P/V records, tracking the start of each epoch in the packed array."""
    count = 0
    for line in stream:
        head = line[0]
        if head in ("P", "V"):
            count += 1
            yield line
        elif head == "*":
            times.append(_parse_sp3_ns(line))
            offsets.append(count)
        elif line.startswith("EOF"):
            break
        elif not line.startswith(("EP", "EV", "   *")) and line.strip():
            log.info("unknown SP3 line: %r", line[:80])
    offsets.append(count)


def _decode_orbits(
    rows: np.ndarray, offsets: list[int], svs: list[str], has_velocity: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode F14.6 columns and assign position and velocity records by ID."""
    n_time, n_sv = len(offsets) - 1, len(svs)
    kinds = ("P", "V") if has_velocity else ("P",)
    tags = np.asarray([f"{kind}{sv:>3}" for sv in svs for kind in kinds], dtype="S4")
    try:
        values = rows["fields"].astype(float)
    except ValueError:
        # A short record may end at the Z coordinate, leaving a blank clock.
        # Keep malformed nonblank numbers as errors.
        fields = rows["fields"]
        fields[np.char.strip(fields) == b""] = b"nan"
        values = fields.astype(float)

    stride = tags.size
    if offsets == list(range(0, (n_time + 1) * stride, stride)) and np.all(
        rows["tag"].reshape(n_time, stride) == tags
    ):
        # IGS products already have exactly the desired order.
        ordered = values.reshape(n_time, n_sv, len(kinds), 4)
    else:
        # A missing middle record must not move the remaining values to
        # the wrong satellites. Some abbreviated SP3-a samples omit whole
        # ranges of PRNs, and a truncated product can end partway through.
        index = {sv: j for j, sv in enumerate(svs)}
        has_velocity = has_velocity or any(tag.startswith(b"V") for tag in rows["tag"])
        ordered = np.full((n_time, n_sv, 2 if has_velocity else 1, 4), np.nan)
        for t, (start, stop) in enumerate(pairwise(offsets)):
            seen: set[tuple[int, int]] = set()
            for i in range(start, stop):
                tag = rows["tag"][i].decode("ascii")
                sv = tag[1:].replace(" ", "")
                if sv not in index:
                    raise ValueError(f"SP3 record for undeclared satellite {sv!r}")
                j, k = index[sv], int(tag[0] == "V")
                if (j, k) in seen:
                    raise ValueError(f"duplicate SP3 record {tag!r} at epoch {t}")
                seen.add((j, k))
                ordered[t, j, k] = values[i]

    # Keep the interpolation input contiguous even though the clock is
    # interleaved on disk.
    position = np.ascontiguousarray(ordered[:, :, 0, :3])
    clock = np.ascontiguousarray(ordered[:, :, 0, 3])
    if has_velocity:
        velocity = np.ascontiguousarray(ordered[:, :, 1, :3])
        dclock = np.ascontiguousarray(ordered[:, :, 1, 3])
    else:
        velocity = np.full_like(position, np.nan)
        dclock = np.full_like(clock, np.nan)
    return position, clock, velocity, dclock


def load_sp3(
    fn: FileLike, outfn: Path | str | None = None, *, overwrite: bool = False
) -> xr.Dataset:
    """Read an SP3-a/c/d file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of an SP3 file.
    outfn:
        Optional output path; if provided the dataset is also written to disk
        as NetCDF4 with light zlib compression.
    overwrite:
        Allow an existing NetCDF file to be replaced. Defaults to False.

    Returns
    -------
    xarray.Dataset
        Coords: ``time`` (datetime64[ns]), ``sv`` (string), ``ECEF`` (``["x","y","z"]``).
        Epochs retain all eight fractional digits and stay in the time
        system of the file, available in ``attrs["time_system"]`` when given.
        Data variables: ``position``, ``velocity`` (both ``(time, sv, ECEF)``),
        ``clock``, ``dclock`` (both ``(time, sv)``), ``t0`` (scalar).
        Each series carries its SP3 units. Positions are in km, velocities
        in dm/s, clocks in microseconds, and rates in 1e-4 microseconds/s.
        Absent records and blank fields are NaN.

    Raises
    ------
    ValueError
        If the file's first line is not a valid SP3 header, the SV header
        block is missing, the file is otherwise badly malformed, or the
        NetCDF output already exists and ``overwrite=False``.
    """
    if isinstance(fn, (str, Path)):
        fn = Path(fn).expanduser()

    if outfn is not None:
        outfn = Path(outfn).expanduser()
        if not overwrite and outfn.exists():
            raise ValueError(f"{outfn} already exists; pass overwrite=True to replace")

    with opener(fn) as f:
        line = first_nonblank_line(f)
        if not line.startswith(("#a", "#c", "#d")) or line[2:3] not in {"P", "V"}:
            raise ValueError(f"{fn}: invalid SP3 header")
        has_velocity = line[2] == "V"
        t0 = _parse_sp3_ns(line)
        attrs = {
            "rinextype": "sp3",
            "version": line[1],
            "Nepoch": int(line[32:39]),
            "data_used": line[40:45],
            "coord_sys": line[46:51],
            "orbit_type": line[52:55],
            "agency": line[56:60],
        }

        f.readline()  # second header line (gpsweek/gpssec/...)
        line = f.readline()
        if not line.startswith("+ "):
            raise ValueError(f"{fn}: SV header block missing")
        n_sv = int(line[3:6])
        svs = _parse_sv_chunk(line, n_sv)
        for unread in range(n_sv - 17, 0, -17):
            svs.extend(_parse_sv_chunk(f.readline(), unread))
        if n_sv < 1 or len(set(svs)) != n_sv or "" in svs or "0" in svs:
            raise ValueError(f"{fn}: incomplete or duplicate SP3 satellite identifiers")

        for line in f:
            if line.startswith("*"):
                break
            if line.startswith("%c") and "time_system" not in attrs:
                time_system = line[9:12].strip()
                if time_system and time_system.lower() != "ccc":
                    attrs["time_system"] = time_system
        else:
            raise ValueError(f"{fn}: no epoch lines found")

        # The header count can be wrong (igs19362.sp3c declares 2 epochs
        # but contains 96). Grow one packed array from the actual records.
        times = [_parse_sp3_ns(line)]
        offsets = [0]
        rows = np.fromiter(_orbit_records(f, times, offsets), dtype="S60").view(_RECORD)

    position, clock, velocity, dclock = _decode_orbits(rows, offsets, svs, has_velocity)
    ds = xr.Dataset(
        coords={
            "time": np.asarray(times, dtype="datetime64[ns]"),
            "sv": svs,
            "ECEF": ["x", "y", "z"],
        },
        data_vars={
            "position": (("time", "sv", "ECEF"), position, {"units": "km"}),
            "clock": (("time", "sv"), clock, {"units": "us"}),
            "velocity": (("time", "sv", "ECEF"), velocity, {"units": "dm/s"}),
            "dclock": (("time", "sv"), dclock, {"units": "1e-4 us/s"}),
            "t0": np.datetime64(t0, "ns"),
        },
        attrs=attrs,
    )

    if outfn is not None:
        enc = {k: {"zlib": True, "complevel": 1, "fletcher32": True} for k in ds.data_vars}
        ds.to_netcdf(outfn, mode="w", encoding=enc, format="NETCDF4")
    return ds


def _parse_sp3_ns(line: str) -> int:
    """Parse F11.8 seconds without rounding through a Python datetime.

    A few products use hour 24, minute 60 or second 60 during a rollover.
    Adding those fields as a duration preserves the carry.
    """
    day = date(int(line[3:7]), int(line[8:10]), int(line[11:13])).toordinal() - _UNIX_DAY
    hour, minute = int(line[14:16]), int(line[17:19])
    sec, _, fraction = line[20:31].strip().partition(".")
    second = int(sec)
    if not (0 <= hour <= 24 and 0 <= minute <= 60 and 0 <= second <= 60):
        raise ValueError(f"invalid SP3 time: {line[3:31]!r}")
    if fraction and (len(fraction) > 8 or not fraction.isdigit()):
        raise ValueError(f"invalid SP3 seconds: {line[20:31]!r}")
    seconds = day * 86400 + hour * 3600 + minute * 60 + second
    ns = seconds * 1_000_000_000 + int(fraction.ljust(9, "0"))
    if not -(1 << 63) < ns < (1 << 63):
        raise ValueError(f"SP3 time outside datetime64[ns] range: {line[3:31]!r}")
    return ns


def _parse_sv_chunk(line: str, n_sv: int) -> list[str]:
    """Parse up to 17 SV labels from a single ``+`` SP3 header line."""
    if not line.startswith("+ "):
        return []
    out: list[str] = []
    for i in range(min(n_sv, 17)):
        out.append(line[9 + i * 3 : 12 + i * 3].strip().replace(" ", ""))
    return out


def write_sp3(ds: xr.Dataset, outpath, *, version: str = "c") -> Path:
    """Write an SP3 dataset back to disk in SP3-c or SP3-d format.

    Round-trip companion to :func:`load_sp3`. The output mimics IGS
    conventions: a 22-line header followed by per-epoch ``*`` time
    lines and per-SV ``P`` records.
    """
    out = Path(outpath).expanduser()
    times = ds.time.values.astype("datetime64[us]")
    n_t = times.size
    sv_list = list(ds.sv.values)
    n_sv = len(sv_list)
    pos = ds.position.values
    clock = (ds["clock"].values if "clock" in ds.data_vars
             else np.full((n_t, n_sv), 999999.999999))

    t0 = times[0].astype("datetime64[us]").tolist()
    if t0.tzinfo is not None:
        t0 = t0.replace(tzinfo=None)
    gps_epoch = datetime(1980, 1, 6)
    total_sec = (t0 - gps_epoch).total_seconds()
    gps_week = int(total_sec // (7 * 86400))
    sow = total_sec - gps_week * 7 * 86400

    with out.open("w") as f:
        f.write(
            f"#{version}P{t0.year:4d} {t0.month:2d} {t0.day:2d} "
            f"{t0.hour:2d} {t0.minute:2d} {t0.second + t0.microsecond*1e-6:11.8f}"
            f" {n_t:7d} ORBIT IGS14 FIT  IGS\n"
        )
        f.write(
            f"## {gps_week:4d} {sow:15.8f} {0:14.8f} {0:5d} {0:15.13f}\n"
        )
        sv_ids_per_line = 17
        for li in range(5):
            start = li * sv_ids_per_line
            chunk = sv_list[start:start + sv_ids_per_line]
            ids = "".join(str(s).rjust(3) for s in chunk)
            ids = ids.ljust(sv_ids_per_line * 3)
            prefix = f"+   {n_sv:2d}   " if li == 0 else "+         "
            f.write(f"{prefix}{ids}\n")
        for li in range(5):
            ids = "".join(" 00" for _ in range(sv_ids_per_line))
            f.write(f"++         {ids}\n")
        f.write("%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n")
        f.write("%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n")
        f.write("%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n")
        f.write("%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n")
        f.write("%i    0    0    0    0      0      0      0      0         0\n")
        f.write("%i    0    0    0    0      0      0      0      0         0\n")
        for _ in range(4):
            f.write("/* Generated by rinexpy.sp3.write_sp3\n")
        for ti in range(n_t):
            t = times[ti].astype("datetime64[us]").tolist()
            if t.tzinfo is not None:
                t = t.replace(tzinfo=None)
            f.write(
                f"*  {t.year:4d} {t.month:2d} {t.day:2d} "
                f"{t.hour:2d} {t.minute:2d} "
                f"{t.second + t.microsecond * 1e-6:11.8f}\n"
            )
            for si, sv in enumerate(sv_list):
                px, py, pz = pos[ti, si]
                if not np.isfinite(px):
                    px = py = pz = 0.0
                clk = clock[ti, si] if clock is not None else 999999.999999
                if not np.isfinite(clk):
                    clk = 999999.999999
                f.write(
                    f"P{str(sv):>3s}{px:14.6f}{py:14.6f}{pz:14.6f}"
                    f"{clk:14.6f}\n"
                )
        f.write("EOF\n")
    return out


def stitch_sp3(*paths) -> xr.Dataset:
    """Load and concatenate consecutive daily SP3 files along time.

    IGS daily SP3 products include the first epoch of the next day for
    interpolation continuity, so naive concatenation produces duplicate
    time stamps at every day boundary. This helper concatenates with
    ``xarray.concat`` and then drops duplicate epochs, keeping the
    first occurrence. The SV axis is the union across all inputs (an
    SV missing on one day shows up as NaN there).

    Parameters
    ----------
    *paths:
        One or more SP3 file paths. Order doesn't matter; epochs are
        sorted before duplicate removal.

    Returns
    -------
    xarray.Dataset
        Same data variables as :func:`load_sp3`. Concatenated along
        ``time``; sorted; duplicate times dropped.

    Raises
    ------
    ValueError
        If no paths are provided.
    """
    if not paths:
        raise ValueError("stitch_sp3 needs at least one path")
    parts = [load_sp3(p) for p in paths]
    if len(parts) == 1:
        return parts[0]
    combined = xr.concat(parts, dim="time", join="outer", data_vars="all")
    combined = combined.sortby("time")
    _, unique_idx = np.unique(combined.time.values, return_index=True)
    combined = combined.isel(time=np.sort(unique_idx))
    return combined


__all__ = ["load_sp3", "stitch_sp3"]
