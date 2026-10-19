"""SP3-a / SP3-b / SP3-c / SP3-d ephemeris file reader.

The SP3 format is a precise-orbit text format published by the IGS:

- SP3-a / SP3-b / SP3-c / SP3-d: https://files.igs.org/pub/data/format/

Each epoch starts with ``*`` and contains satellite positions (``P``) and
optional velocities (``V``). Numeric fields are decoded in bulk. Complete
epochs follow the satellite order in the header. For partial products,
the record identifiers place each measurement on its own satellite.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import IO, TypeVar

import numpy as np
import xarray as xr

from . import _native, _sp3_accuracy
from ._io import opener
from ._time import normalize_tlim, observation_bounds
from ._types import FileLike, SystemSelection, TimeLimit
from ._version import _SP3_PREFIXES, first_nonblank_line
from .netcdf import check_destination, write_dataset

log = logging.getLogger(__name__)

# Keeping the tag lets us check satellite order even when data are missing.
_RECORD = np.dtype([("tag", "S4"), ("fields", "S14", 4)])
_FLAGGED_RECORD = np.dtype([*_RECORD.descr, ("accuracy", "S14"), ("flags", "S1", 6)])
_DETAILED_RECORD = np.dtype([*_FLAGGED_RECORD.descr, ("detail", "S80")])
# Positions relative to column 75 in the six-byte flag suffix (IGS SP3-d, p. 16).
_FLAGS = {
    "clock_event": (0, b"E"),
    "clock_predicted": (1, b"P"),
    "orbit_maneuver": (4, b"M"),
    "orbit_predicted": (5, b"P"),
}
_UNIX_DAY = date(1970, 1, 1).toordinal()
_GPS_DAY = date(1980, 1, 6).toordinal() - _UNIX_DAY
_TICKS_PER_SECOND = 100_000_000  # SP3 F11.8 timestamps
_MISSING_CLOCK = 999999.999999


def _irregular_records(
    bodies: list[str], record: np.dtype, details: bool
) -> tuple[np.ndarray, list[int]]:
    """Collect mixed-width and annotated epochs, retaining empty epochs."""
    lines: list[str] = []
    offsets = [0]
    for text in bodies:
        lines.extend(text.splitlines())
        offsets.append(len(lines))
    packed = np.asarray(lines, dtype=f"S{record.itemsize}")
    head = packed.view("u1").reshape(-1, record.itemsize)[:, 0]
    orbit = (head == ord("P")) | (head == ord("V"))
    if not orbit.all():
        starts = set(offsets)
        extra = []
        for i in np.flatnonzero(~orbit):
            line = lines[i]
            if line.startswith(("EP", "EV")):
                if details:
                    if i in starts or not lines[i - 1].startswith(line[1]):
                        raise ValueError(f"orphan SP3 {line[:2]} correlation record")
                    extra.append(i)
            elif not line.startswith("   *") and line.strip():
                log.info("unknown SP3 line: %r", line[:80])
        prefix = np.r_[0, np.cumsum(orbit)]
        offsets = prefix[offsets].tolist()
        if extra:
            # Pair before reordering or selecting satellites. Only
            # annotated blocks pay for the extra 80 columns.
            rows = np.zeros(offsets[-1], _DETAILED_RECORD)
            rows.view("S80").reshape(-1, 2)[:, 0] = packed[orbit]
            rows["detail"][prefix[extra] - 1] = packed[extra]
            return rows, offsets
        packed = packed[orbit]
    return packed.view(record), offsets


def _packed_records(
    bodies: list[str],
    record: np.dtype,
    svs: list[str],
    has_velocity: bool,
    base: int,
    details: bool,
) -> np.ndarray:
    """View fixed-size records directly in the byte buffer where possible."""
    width = bodies[0].find("\n") + 1 if bodies else 0
    if width >= 61 and all(len(b) % width == 0 for b in bodies):
        raw = "".join(bodies).encode("ascii")
        # Rows may end after the clock or include flags through column
        # 80. Verify every boundary before viewing the fixed fields.
        chars = np.frombuffer(raw, "u1").reshape(-1, width)
        if (
            np.all(chars[:, -1] == 10)
            and np.count_nonzero(chars == 10) == len(chars)
            and np.all((chars[:, 0] == ord("P")) | (chars[:, 0] == ord("V")))
        ):
            if width >= record.itemsize:
                rows = np.ndarray(len(chars), record, buffer=raw, strides=(width,))
            else:
                # A short P row has no flags and is padded with zero bytes.
                rows = np.frombuffer(raw, f"S{width}").astype(f"S{record.itemsize}").view(record)
            offsets = np.cumsum([0, *(len(b) // width for b in bodies)]).tolist()
            return _order_records(rows, offsets, svs, has_velocity, base)

    rows, offsets = _irregular_records(bodies, record, details)
    return _order_records(rows, offsets, svs, has_velocity, base)


def _order_records(
    rows: np.ndarray, offsets: list[int], svs: list[str], has_velocity: bool, base: int
) -> np.ndarray:
    """Assign position and velocity records by ID, including the flag columns."""
    n_time, n_sv = len(offsets) - 1, len(svs)
    kinds = ("P", "V") if has_velocity else ("P",)
    tags = np.asarray([f"{kind}{sv:>3}" for sv in svs for kind in kinds], dtype="S4")
    stride = tags.size
    if offsets == list(range(0, (n_time + 1) * stride, stride)) and np.all(
        rows["tag"].reshape(n_time, stride) == tags
    ):
        # IGS products already have exactly the desired order.
        return rows.reshape(n_time, n_sv, len(kinds))

    # A missing middle record must not move the remaining values to
    # the wrong satellites. Some abbreviated SP3-a samples omit whole
    # ranges of PRNs, and a truncated product can end partway through.
    # Decode each distinct tag once. Integer comparison of the same four
    # bytes avoids sorting fixed-width strings for every orbit sample.
    codes, inverse = np.unique(rows["tag"].view("u4"), return_inverse=True)
    labels = [code.decode("ascii") for code in codes.view("S4")]
    nkind = 2 if has_velocity or any(code.startswith("V") for code in labels) else 1
    stride = n_sv * nkind
    index = {sv: j for j, sv in enumerate(svs)}
    slots = np.empty(len(labels), dtype=np.intp)
    for i, tag in enumerate(labels):
        sv = tag[1:].replace(" ", "")
        if sv not in index:
            raise ValueError(f"SP3 record for undeclared satellite {sv!r}")
        slots[i] = nkind * index[sv] + int(tag[0] == "V")

    epoch = np.repeat(np.arange(n_time), np.diff(offsets))
    dest = epoch * stride + slots[inverse]
    ordered_indices = np.sort(dest)
    duplicates = np.flatnonzero(ordered_indices[1:] == ordered_indices[:-1])
    if duplicates.size:
        bad = ordered_indices[duplicates[0]]
        tag = labels[inverse[np.argmax(dest == bad)]]
        raise ValueError(f"duplicate SP3 record {tag!r} at epoch {base + bad // stride}")

    ordered = np.zeros((n_time, n_sv, nkind), dtype=rows.dtype)
    ordered["fields"].fill(b"nan")
    ordered.reshape(-1)[dest] = rows
    return ordered


def _orbit_numbers(fields: np.ndarray) -> np.ndarray:
    """Decode regular records natively when installed, with NumPy fallback."""
    if _native.decode_sp3_fields is not None and fields.size:
        raw = fields.view("u1").reshape(-1, 56)
        try:
            return _native.decode_sp3_fields(raw).reshape(fields.shape)
        except ValueError:
            # Short fields, unusual precision and scientific notation still
            # follow the portable parser's validation and error semantics.
            pass
    try:
        return fields.astype(float)
    except ValueError:
        # A short record may end at the Z coordinate, leaving a blank clock.
        # Keep malformed nonblank numbers as errors.
        padded = fields.copy()
        padded[np.char.strip(fields) == b""] = b"nan"
        return padded.astype(float)


def _decode_orbits(rows: np.ndarray, include_flags: bool) -> dict[str, np.ndarray]:
    """Decode the four F14.6 columns of each record."""
    values = _orbit_numbers(rows["fields"])

    # Keep the interpolation input contiguous even though the clock is
    # interleaved on disk.
    position = np.ascontiguousarray(values[:, :, 0, :3])
    clock = np.ascontiguousarray(values[:, :, 0, 3])
    if rows.shape[2] == 2:
        velocity = np.ascontiguousarray(values[:, :, 1, :3])
        dclock = np.ascontiguousarray(values[:, :, 1, 3])
    else:
        velocity = np.full_like(position, np.nan)
        dclock = np.full_like(clock, np.nan)
    block = {"position": position, "clock": clock, "velocity": velocity, "dclock": dclock}
    if include_flags:
        flags = rows["flags"][:, :, 0]
        for name, (offset, marker) in _FLAGS.items():
            block[name] = flags[:, :, offset] == marker
    return block


_SP3_CHUNK_SIZE = 1 << 19


def _sp3_start(stream: IO[str]) -> str:
    first = first_nonblank_line(stream)
    if not first.startswith(_SP3_PREFIXES) or first[2:3] not in {"P", "V"}:
        raise ValueError(f"invalid SP3 header: {first[:60]!r}")
    return first


def _sp3_chunks(stream: IO[str], *, scanning: bool = False) -> Iterator[str]:
    """Read whole lines in bounded blocks and stop at the first EOF marker."""
    # Selective reads and time scans retain little orbit data. Keep the
    # temporary input buffers small for these workloads.
    size = min(1 << 17, _SP3_CHUNK_SIZE) if scanning else _SP3_CHUNK_SIZE
    while text := stream.read(size):
        if not text.endswith("\n"):
            text += stream.readline()
        if text.startswith("EOF"):
            break
        # A single-character guard skips a slower substring search in
        # ordinary blocks consisting only of numeric P/V rows.
        if "F" in text:
            end = text.find("\nEOF")
            if end >= 0:
                yield text[: end + 1]
                break
        yield text


def _epoch_offsets(text: str) -> Iterator[int]:
    start = 0
    while (pos := text.find("*", start)) >= 0:
        if pos == 0 or text[pos - 1] == "\n":
            yield pos
        start = pos + 1


def _orbit_bodies(
    first: str, stream: IO[str], bounds: tuple[int, int] | None
) -> Iterator[tuple[int, str]]:
    """Collect the selected records between consecutive epoch markers."""
    epoch = _parse_sp3_ns(first)
    keep = bounds is None or bounds[0] <= epoch <= bounds[1]
    carry: list[str] = []
    for text in _sp3_chunks(stream, scanning=bounds is not None):
        start = 0
        for pos in _epoch_offsets(text):
            if keep:
                carry.append(text[start:pos])
                yield epoch, "".join(carry)
                carry.clear()
            end = text.find("\n", pos)
            start = len(text) if end < 0 else end + 1
            epoch = _parse_sp3_ns(text[pos:start])
            keep = bounds is None or bounds[0] <= epoch <= bounds[1]
        if keep and start < len(text):
            carry.append(text[start:])
    if keep:
        yield epoch, "".join(carry)


def _orbit_batches(
    first: str, stream: IO[str], times: list[int], bounds: tuple[int, int] | None
) -> Iterator[list[str]]:
    # The header count can be wrong (igs19362.sp3c declares 2 epochs
    # but contains 96). Size each batch from the records actually seen.
    bodies: list[str] = []
    size = 0
    for epoch, text in _orbit_bodies(first, stream, bounds):
        times.append(epoch)
        bodies.append(text)
        size += len(text)
        if size >= _SP3_CHUNK_SIZE or len(bodies) >= 1024:
            yield bodies
            size = 0
            bodies = []
    if bodies or not times:
        yield bodies


def sp3time(fn: FileLike) -> np.ndarray:
    """Read SP3 epochs without decoding any satellite measurements.

    Returns a one-dimensional datetime64[ns] array in the file's native
    time system and order, including duplicated timestamps. The header
    signature and epoch markers are checked. Satellite lists and numeric
    orbit records are not validated. Use :func:`load_sp3` to validate
    those records as well.
    """
    times = []
    with opener(fn) as stream:
        _sp3_start(stream)
        for text in _sp3_chunks(stream, scanning=True):
            for pos in _epoch_offsets(text):
                end = text.find("\n", pos, pos + 31)
                times.append(_parse_sp3_ns(text[pos : end if end >= 0 else pos + 31]))
    if not times:
        raise ValueError("no SP3 epoch lines found")
    return np.asarray(times, dtype="datetime64[ns]")


def load_sp3(
    fn: FileLike,
    outfn: Path | str | None = None,
    *,
    overwrite: bool = False,
    mask_missing: bool = False,
    include_flags: bool = False,
    include_accuracy: bool = False,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
) -> xr.Dataset:
    """Read an SP3-a/b/c/d file into an ``xarray.Dataset``.

    Parameters
    ----------
    fn:
        Path or open text stream of an SP3 file. When installed, the
        optional native decoder accelerates standard F14.6 fields.
    outfn:
        Optional output path; if provided the dataset is also written to disk
        as NetCDF4 with light zlib compression.
    overwrite:
        Allow an existing NetCDF file to be replaced. Defaults to False.
    mask_missing:
        Convert SP3 missing-value codes to NaN. This masks all-zero
        position and velocity vectors, plus clock and clock-rate values
        whose integer part is 999999. The default preserves raw values
        for compatibility with GeoRinex.
    include_flags:
        Include boolean ``clock_event``, ``clock_predicted``,
        ``orbit_maneuver`` and ``orbit_predicted`` arrays of shape
        ``(time, sv)``. True marks an explicit flag on the P record.
        False includes blank flags and missing records.
    include_accuracy:
        Read the file-wide ``orbit_accuracy(sv)`` and per-epoch
        ``position_sigma``, ``clock_sigma``, ``velocity_sigma`` and
        ``dclock_sigma`` with the same axes as their measurements. These
        standard deviations are in SI units (m, s, m/s and s/s), unlike
        the raw position and clock fields. Unreported, unreadable and
        saturated fields remain NaN. A file-wide estimate is never
        substituted for a missing per-epoch value. A valid exponent base
        from the ``%f`` header is recorded as ``sp3_exponent_base`` on each
        corresponding sigma variable for re-export.

        EP/EV standard deviations take precedence over P/V exponents
        where supplied. The dimensionless ``position_clock_correlation``
        and ``velocity_dclock_correlation`` arrays use the coordinate
        ``correlation_pair`` in the order xy, xz, xc, yz, yc, zc. The
        letter c refers to the clock correction or its rate, respectively.
        A correlation record without its matching preceding P or V in the
        same epoch raises ValueError when this option is enabled.
    use:
        Constellation letters to keep. SP3-a numeric identifiers count as GPS.
    tlim:
        Inclusive bounds in the product's native time system. Selection
        preserves the epoch order and the original header values of
        ``t0`` and ``Nepoch``. Numeric fields outside the selection are
        not decoded or validated.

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
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    if isinstance(fn, (str, Path)):
        fn = Path(fn).expanduser()

    if outfn is not None:
        outfn = Path(outfn).expanduser()
        check_destination(fn, outfn)
        if not overwrite and outfn.exists():
            raise ValueError(f"{outfn} already exists; pass overwrite=True to replace")

    with opener(fn) as f:
        line = _sp3_start(f)
        has_velocity = line[2] == "V"
        t0 = _parse_sp3_ns(line)
        attrs = {
            "rinextype": "sp3",
            "version": line[1],
            "position_velocity_flag": line[2],
            "Nepoch": int(line[32:39]),
            "data_used": line[40:45],
            "coord_sys": line[46:51],
            "orbit_type": line[52:55],
            "agency": line[56:60],
        }

        interval = f.readline()[24:38].strip()
        if interval:
            try:
                attrs["interval"] = float(interval)
            except ValueError:
                log.debug("invalid SP3 interval: %r", interval)
        line = f.readline()
        if not line.startswith("+ "):
            raise ValueError(f"{fn}: SV header block missing")
        n_sv = int(line[3:6])
        svs = _parse_sv_chunk(line, n_sv)
        for unread in range(n_sv - 17, 0, -17):
            svs.extend(_parse_sv_chunk(f.readline(), unread))
        if n_sv < 1 or len(set(svs)) != n_sv or "" in svs or "0" in svs:
            raise ValueError(f"{fn}: incomplete or duplicate SP3 satellite identifiers")

        accuracy_lines: list[str] = []
        bases = None
        for line in f:
            if line.startswith("*"):
                break
            if include_accuracy:
                if line.startswith("++"):
                    accuracy_lines.append(line)
                elif line.startswith("%f") and bases is None:
                    bases = (
                        _sp3_accuracy.parse_base(line[3:13]),
                        _sp3_accuracy.parse_base(line[14:26]),
                    )
            if line.startswith("%c") and "time_system" not in attrs:
                time_system = line[9:12].strip()
                if time_system and time_system.lower() != "ccc":
                    attrs["time_system"] = time_system
        else:
            raise ValueError(f"{fn}: no epoch lines found")

        labels = np.asarray(svs)
        selected = None
        if use:
            systems = set(use)
            selected = np.array(
                [(sv.isdigit() and "G" in systems) or sv[:1] in systems for sv in svs]
            )
            labels = labels[selected]

        times: list[int] = []
        record = _FLAGGED_RECORD if include_flags or include_accuracy else _RECORD
        blocks: list[dict[str, np.ndarray]] = []
        for bodies in _orbit_batches(line, f, times, bounds):
            rows = _packed_records(
                bodies, record, svs, has_velocity, len(times) - len(bodies), include_accuracy
            )
            if selected is not None:
                rows = rows[:, selected]
            block = _decode_orbits(rows, include_flags)
            if include_accuracy:
                block.update(_sp3_accuracy.decode_samples(rows, bases))
            blocks.append(block)

    # Join one field at a time so a second complete product never coexists
    # with the decoded blocks.
    arrays = (
        blocks[0]
        if len(blocks) == 1
        else {name: np.concatenate([part.pop(name) for part in blocks]) for name in list(blocks[0])}
    )
    position, clock = arrays["position"], arrays["clock"]
    velocity, dclock = arrays["velocity"], arrays["dclock"]
    if mask_missing:
        # A single zero coordinate is valid, for example at an equator
        # crossing. SP3-d, pp. 16-18, uses the zero vector for missing data.
        for vector in (position, velocity):
            vector[(vector == 0).all(axis=-1)] = np.nan
        for series in (clock, dclock):
            series[(series >= 999999) & (series < 1000000)] = np.nan

    ds = xr.Dataset(
        coords={
            "time": np.asarray(times, dtype="datetime64[ns]"),
            "sv": labels,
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
    if include_flags:
        for name in _FLAGS:
            ds[name] = (("time", "sv"), arrays[name])
    if include_accuracy:
        accuracy = _sp3_accuracy.decode_header(accuracy_lines, n_sv)
        if selected is not None:
            accuracy = accuracy[selected]
        ds["orbit_accuracy"] = ("sv", accuracy, {"units": "m"})
        for source, units in _sp3_accuracy.SIGMA_UNITS.items():
            name = source + "_sigma"
            if mask_missing:
                arrays[name][~np.isfinite(arrays[source])] = np.nan
            ds[name] = (ds[source].dims, arrays[name], {"units": units})
            if bases is not None:
                base = bases[1 if source in {"clock", "dclock"} else 0]
                if np.isfinite(base):
                    ds[name].attrs["sp3_exponent_base"] = base
        ds.coords["correlation_pair"] = list(_sp3_accuracy.PAIRS)
        for vector_name, scalar_name in (("position", "clock"), ("velocity", "dclock")):
            key = f"{vector_name}_{scalar_name}_correlation"
            if mask_missing:
                valid = np.isfinite(np.dstack((arrays[vector_name], arrays[scalar_name])))
                for i, pair in enumerate(_sp3_accuracy.PAIRS):
                    a, b = map("xyzc".index, pair)
                    arrays[key][..., i][~valid[..., a] | ~valid[..., b]] = np.nan
            ds[key] = (("time", "sv", "correlation_pair"), arrays[key], {"units": "1"})

    if outfn is not None:
        write_dataset(ds, outfn, group=None, overwrite=overwrite)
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


def _format_time(ticks: int) -> str:
    """Format one 10 ns epoch without losing time to floating-point rounding."""
    sec, fraction = divmod(ticks, _TICKS_PER_SECOND)
    t = datetime(1970, 1, 1) + timedelta(seconds=sec)
    return (
        f"{t.year:4d} {t.month:2d} {t.day:2d} {t.hour:2d} {t.minute:2d} "
        f"{t.second:2d}.{fraction:08d}"
    )


def _satellite_id(label: str) -> str:
    """SP3-c/d identifiers require a constellation and two PRN digits."""
    sv = label.strip()
    if sv.isdigit():  # Numeric SP3-a IDs identify GPS satellites.
        sv = "G" + sv
    if (
        not 2 <= len(sv) <= 3
        or not sv.isascii()
        or not sv[0].isalpha()
        or not sv[1:].isdigit()
        or int(sv[1:]) == 0
    ):
        raise ValueError(f"invalid SP3 satellite ID: {label!r}")
    return sv[0].upper() + sv[1:].zfill(2)


def _format_header(
    ds: xr.Dataset,
    version: str,
    mode: str,
    svs: list[str],
    ticks: list[int],
    bases: tuple[float, float],
) -> str:
    """Build the SP3-c/d header from the actual output axes."""
    # Compute the Gregorian date, week and MJD in the same time system.
    days, day_fraction = divmod(ticks[0], 86400 * _TICKS_PER_SECOND)
    week, weekday = divmod(days - _GPS_DAY, 7)
    sow = weekday * 86400 + day_fraction / _TICKS_PER_SECOND
    mjd = 44244 + days - _GPS_DAY
    fraction = day_fraction / (86400 * _TICKS_PER_SECOND)
    if len(ticks) > 1:
        interval = (ticks[1] - ticks[0]) / _TICKS_PER_SECOND
    else:
        interval = float(ds.attrs.get("interval", 0.0))
    if not (0 <= interval < 100000 and 0 <= week <= 9999 and mjd <= 99999):
        raise ValueError("SP3 epoch or interval does not fit the header")

    def field(key: str, default: str, width: int) -> str:
        value = str(ds.attrs.get(key, default))
        if len(value) > width or not value.isascii() or not value.isprintable():
            raise ValueError(f"invalid SP3 {key}: {value!r}")
        return value.rjust(width)

    data_used = field("data_used", "ORBIT", 5)
    coord_sys = field("coord_sys", "IGS14", 5)
    orbit_type = field("orbit_type", "FIT", 3)
    agency = field("agency", "IGS", 4)
    time_system = field("time_system", "GPS", 3)
    systems = {sv[0] for sv in svs}
    system = systems.pop() if len(systems) == 1 else "M"
    lines = [
        f"#{version}{mode}{_format_time(ticks[0])} {len(ticks):7d} "
        f"{data_used} {coord_sys} {orbit_type} {agency}\n",
        f"## {week:4d} {sow:15.8f} {interval:14.8f} {mjd:5d} {fraction:15.13f}\n",
    ]

    # The first identifier on every line begins in column 10. SP3-d
    # extends both blocks beyond five lines for more than 85 satellites.
    n_lines = max(5, (len(svs) + 16) // 17)
    padded = svs + ["  0"] * (n_lines * 17 - len(svs))
    for start in range(0, len(padded), 17):
        prefix = f"+  {len(svs):3d}   " if start == 0 else "+        "
        lines.append(prefix + "".join(padded[start : start + 17]) + "\n")
    lines.extend(_sp3_accuracy.encode_header(ds, n_lines))
    lines.extend(
        [
            f"%c {system}  cc {time_system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n",
            "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n",
            f"%f {bases[0]:10.7f} {bases[1]:12.9f}  0.00000000000  0.000000000000000\n",
            "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n",
            "%i    0    0    0    0      0      0      0      0         0\n" * 2,
            "/* Generated by rinexpy\n",
            "/* \n" * 3,
        ]
    )
    return "".join(lines)


_Cartesian = TypeVar("_Cartesian", xr.Dataset, xr.DataArray)


def _xyz_order(ds: _Cartesian) -> _Cartesian:
    """Put labelled coordinates into Cartesian order before using raw arrays."""
    if "ECEF" in ds.coords:
        axes = [str(axis).lower() for axis in ds.ECEF.values]
        if axes != list("xyz"):
            if sorted(axes) != list("xyz"):
                raise ValueError("SP3 requires x, y and z coordinates")
            ds = ds.isel(ECEF=[axes.index(axis) for axis in "xyz"])
    return ds


def _range_receiver(
    sp3: xr.Dataset, receiver: tuple[float, float, float] | np.ndarray | xr.DataArray
) -> np.ndarray:
    """Align a fixed station or receiver trajectory without interpolating."""
    if isinstance(receiver, xr.DataArray):
        if receiver.attrs.get("units", "m") != "m":
            raise ValueError("receiver_ecef_m must use meters")
        if set(receiver.dims) not in ({"ECEF"}, {"time", "ECEF"}):
            raise ValueError("receiver_ecef_m requires ECEF or time and ECEF dimensions")
        frame = str(sp3.attrs.get("coord_sys", "")).strip().upper()
        station_frame = str(receiver.attrs.get("coord_sys", "")).strip().upper()
        if station_frame and frame and station_frame != frame:
            raise ValueError("receiver_ecef_m has a different coord_sys from the SP3 product")
        if "time" in receiver.dims and "time" in receiver.coords:
            index = receiver.get_index("time")
            if not index.is_unique:
                raise ValueError("receiver_ecef_m requires unique time labels")
            rows = index.get_indexer(sp3.get_index("time"))
            if np.any(rows < 0):
                raise ValueError("receiver_ecef_m must cover all SP3 epochs")
            receiver = receiver.isel(time=rows)
        if "time" in receiver.dims:
            if "time_residual_ps" in receiver.coords and np.any(receiver.time_residual_ps.values):
                raise ValueError("receiver_ecef_m has sub-nanosecond offsets from the SP3 epochs")
            aliases = {"G": "GPS", "GPST": "GPS"}
            expected = str(sp3.attrs.get("time_system", "")).strip().upper()
            system = receiver.attrs.get("time_system", receiver.time.attrs.get("time_system", ""))
            actual = str(system).strip().upper()
            if (
                actual
                and expected
                and aliases.get(actual, actual) != aliases.get(expected, expected)
            ):
                raise ValueError("receiver_ecef_m has a different time_system from the SP3 product")
        aligned = _xyz_order(receiver)
        receiver = aligned.transpose("time", "ECEF") if "time" in aligned.dims else aligned

    values = np.asarray(receiver, dtype=float)
    if values.shape == (3,):
        if not np.isfinite(values).all() or not values.any():
            raise ValueError("receiver_ecef_m must be a nonzero finite station position")
        return values[None, :]
    if values.shape != (sp3.sizes["time"], 3):
        raise ValueError("receiver_ecef_m must have shape (3,) or (time, 3)")
    return values


def sp3_range_sigma(
    sp3: xr.Dataset,
    receiver_ecef_m: tuple[float, float, float] | np.ndarray | xr.DataArray,
    *,
    include_clock: bool = True,
    assume_independent: bool = False,
) -> xr.DataArray:
    """Project SP3 orbit and clock uncertainties onto the receiver's line of sight.

    Parameters
    ----------
    sp3:
        Dataset from :func:`load_sp3` with ``include_accuracy=True``.
        Positions can be in km or m (untagged custom positions assume m).
        Standard deviations use SI units. The file-wide orbit accuracy
        cannot replace missing component estimates.
    receiver_ecef_m:
        A finite nonzero XYZ vector in meters in the SP3 frame or a
        trajectory of shape (time, 3). Labelled DataArrays use the ECEF
        dimension and may supply a unique time label for each SP3 epoch.
        No receiver position interpolation or time conversion is applied.
    include_clock:
        Include satellite clock uncertainty. Set False for geometry only.
    assume_independent:
        Supply zero only for missing correlation coefficients. By default,
        an absent coefficient makes the estimate unknown. Reported values
        always contribute, including correlations with the satellite clock.

    Returns
    -------
    xarray.DataArray
        Formal one-sigma range error in meters on (time, sv). NaN indicates
        missing inputs, invalid geometry, a missing correlation under the
        default policy, or an invalid correlation matrix.

    Raises
    ------
    ValueError
        If required variables or axes are absent, receiver labels conflict
        with the product, or the fixed receiver position is invalid.

    Notes
    -----
    Let ``u`` point from receiver to satellite. The first-order gradient
    of geometric range minus light speed times satellite clock bias is
    ``[u_x, u_y, u_z, -c]``. The result is the square root of the gradient
    projected through the XYZ and clock covariance from the SP3 EP record.
    This is the satellite product contribution at the supplied epochs.
    It excludes interpolation, light-time rotation, receiver uncertainty,
    atmosphere, measurement noise and antenna corrections.

    See the `IGS SP3-c EP fields <https://files.igs.org/pub/data/format/sp3c.txt>`_
    and the `ESA pseudorange equation <https://gssc.esa.int/navipedia/index.php/GNSS_Basic_Observables>`_.

    Examples
    --------
    Evaluate the bundled IGS example at an illustrative fixed ECEF station.
    This product supplies standard deviations but lacks EP correlations.

    >>> orbit = load_sp3("tests/data/igs19362.sp3c", include_accuracy=True)
    >>> station = (4789028.4701, 176610.0133, 4195017.0310)
    >>> sp3_range_sigma(orbit, station).isnull().all().item()
    True
    >>> sigma = sp3_range_sigma(orbit, station, assume_independent=True)
    >>> sigma.sel(sv="G01").notnull().any().item()
    True
    """
    if (
        not isinstance(sp3, xr.Dataset)
        or "position" not in sp3
        or set(sp3.position.dims) != {"time", "sv", "ECEF"}
        or sp3.sizes.get("ECEF") != 3
        or not {"time", "sv"} <= set(sp3.coords)
    ):
        raise ValueError("SP3 requires time, sv and three ECEF position components")
    if "position_sigma" not in sp3 or (
        include_clock and ("clock" not in sp3 or "clock_sigma" not in sp3)
    ):
        raise ValueError("load SP3 with include_accuracy=True to supply per-epoch uncertainties")
    receiver = _range_receiver(sp3, receiver_ecef_m)
    values = _sp3_accuracy.range_sigma(_xyz_order(sp3), receiver, include_clock, assume_independent)
    attrs = {
        "units": "m",
        "clock_term": "included" if include_clock else "omitted",
        "missing_correlations": "zero" if assume_independent else "mask",
    }
    for key in ("time_system", "coord_sys"):
        if key in sp3.attrs:
            attrs[key] = sp3.attrs[key]
    return xr.DataArray(
        values,
        dims=("time", "sv"),
        coords={"time": sp3.time, "sv": sp3.sv},
        name="range_sigma",
        attrs=attrs,
    )


def _pack_records(ds: xr.Dataset) -> np.ndarray:
    """Pack P and optional V records in satellite-major order."""
    pairs = [("position", "clock")]
    if any(
        name in ds
        and (ds.attrs.get("position_velocity_flag") == "V" or np.isfinite(ds[name].values).any())
        for name in ("velocity", "dclock")
    ):
        pairs.append(("velocity", "dclock"))
    records = np.empty((ds.sizes["time"], ds.sizes["sv"], len(pairs), 4))
    for i, (vector, series) in enumerate(pairs):
        xyz = records[:, :, i, :3]
        if vector in ds:
            xyz[:] = ds[vector].transpose("time", "sv", "ECEF").values
            xyz[~np.isfinite(xyz).all(axis=-1)] = 0.0
        else:
            xyz.fill(0.0)
        clocks = records[:, :, i, 3]
        if series in ds:
            clocks[:] = ds[series].transpose("time", "sv").values
            clocks[~np.isfinite(clocks)] = _MISSING_CLOCK
        else:
            clocks.fill(_MISSING_CLOCK)
    if any(len(f"{value:.6f}") > 14 for value in (records.min(), records.max())):
        raise ValueError("SP3 value exceeds F14.6 field width, check orbit and clock units")
    return records


def _pack_flags(ds: xr.Dataset) -> np.ndarray | None:
    """Encode marked P records only, allowing ordinary files to skip this work."""
    if not any(name in ds for name in _FLAGS):
        return None
    suffix = np.full((ds.sizes["time"], ds.sizes["sv"], 6), b" ", dtype="S1")
    for name, (offset, marker) in _FLAGS.items():
        if name in ds:
            values = ds[name].transpose("time", "sv").values
            if values.dtype.kind != "b":
                raise ValueError(f"SP3 flag {name} must be boolean")
            suffix[:, :, offset][values] = marker
    return suffix.view("S6")[:, :, 0]


def write_sp3(ds: xr.Dataset, outpath: Path | str, *, version: str = "c") -> Path:
    """Write an SP3-c or SP3-d orbit product.

    Parameters
    ----------
    ds:
        Dataset with time and satellite coordinates and position vectors
        in km, as returned by :func:`load_sp3`. Clocks are in microseconds.
        Optional velocity vectors are in dm/s and clock rates in 1e-4
        microseconds/s. Missing vectors are encoded as all zeroes and
        missing clocks or rates as 999999.999999.
        Boolean event and prediction flags from ``include_flags=True``
        are preserved when present. File-wide ``orbit_accuracy`` in
        meters is written in the header. Each known value must equal
        ``2**n`` mm with a nonzero three-column integer exponent. For
        stitched files this estimate must be constant over time for each
        satellite. Split the product or drop that variable otherwise.

        Per-epoch uncertainties and correlations from
        ``include_accuracy=True`` are preserved in P/V exponents and
        optional EP/EV records. Standard deviations use the SI units of
        :func:`load_sp3` and must be representable by an exponent or
        by an integer detailed field. NaN denotes an unknown value.
        Correlations require seven-decimal resolution and magnitude
        below one. Drop unwanted uncertainty variables before export.

        Time tags are rounded to the nearest 10 ns. Numeric SP3-a labels
        are written with the GPS prefix. The header preserves the frame,
        orbit type, agency and time system (GPS when unspecified).
    outpath:
        Text file to create or replace.
    version:
        Use ``"c"`` for up to 85 satellites or ``"d"`` for up to 999.

    Returns
    -------
    pathlib.Path
        The path written.

    Raises
    ------
    ValueError
        For invalid or duplicate identifiers, unsupported versions,
        non-increasing times or values that cannot be represented by
        the SP3 fields.
    """
    if version not in {"c", "d"}:
        raise ValueError(f"unsupported SP3 version {version!r}")
    limit = 85 if version == "c" else 999
    if not 1 <= ds.sizes.get("sv", 0) <= limit:
        raise ValueError(f"SP3-{version} requires 1 to {limit} satellites")
    if not 1 <= ds.sizes.get("time", 0) <= 9_999_999:
        raise ValueError("SP3 requires 1 to 9999999 epochs")
    if "position" not in ds or ds.sizes.get("ECEF") != 3:
        raise ValueError("SP3 requires three position components per satellite and epoch")
    svs = [_satellite_id(str(sv)) for sv in ds.sv.values]
    if len(set(svs)) != len(svs):
        raise ValueError("duplicate SP3 satellite IDs")
    times = ds.time.values
    if times.dtype.kind != "M" or np.isnat(times).any():
        raise ValueError("SP3 requires finite datetime epochs")
    ns_times = times.astype("datetime64[ns]", copy=False)
    if times.dtype != ns_times.dtype and not np.array_equal(ns_times.astype(times.dtype), times):
        raise ValueError("SP3 time outside datetime64[ns] range")
    ns = ns_times.view(np.int64)
    ticks = ns // 10 + (ns % 10 >= 5)
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("SP3 epochs must be strictly increasing at 10 ns precision")
    tick_list = ticks.tolist()
    ds = _xyz_order(ds)
    records = _pack_records(ds)
    flags = _pack_flags(ds)
    kinds = "PV" if records.shape[2] == 2 else "P"
    bases = _sp3_accuracy.output_bases(ds)
    header = _format_header(ds, version, kinds[-1], svs, tick_list, bases)
    suffix, detail = _sp3_accuracy.encode_samples(ds, len(kinds), bases)

    # Format and write one epoch at a time. All IDs have been validated.
    pattern = "".join(f"{kind}{sv}" + "%14.6f" * 4 + "\n" for sv in svs for kind in kinds)
    out = Path(outpath).expanduser()
    with out.open("w", encoding="ascii") as f:
        f.write(header)
        for i, (tick, block) in enumerate(zip(tick_list, records)):
            f.write(f"*  {_format_time(tick)}\n")
            text = pattern % tuple(block.ravel().tolist())
            flagged = np.flatnonzero(flags[i] != b"      ") if flags is not None else None
            if suffix is not None or detail is not None or (flagged is not None and flagged.size):
                lines = text.splitlines()
                if suffix is not None:
                    for j, fields in enumerate(suffix[i].ravel().tolist()):
                        if fields != b" " * 14:
                            lines[j] += fields[:13].decode("ascii")
                if flags is not None and flagged is not None:
                    for sv_index in flagged:
                        row = len(kinds) * sv_index
                        lines[row] = lines[row].ljust(74) + flags[i, sv_index].decode("ascii")
                if detail is not None:
                    for j, fields in enumerate(detail[i].ravel().tolist()):
                        if fields != b" " * 80:
                            tag = "E" + kinds[j % len(kinds)]
                            lines[j] += "\n" + tag + fields[2:].decode("ascii")
                text = "\n".join(lines) + "\n"
            f.write(text)
        f.write("EOF\n")
    return out


def stitch_sp3(
    *paths: FileLike,
    mask_missing: bool = False,
    include_flags: bool = False,
    include_accuracy: bool = False,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
) -> xr.Dataset:
    """Load and concatenate consecutive daily SP3 files along time.

    IGS daily SP3 products include the first epoch of the next day for
    interpolation continuity, so naive concatenation produces duplicate
    time stamps at every day boundary. At a shared epoch the first
    available record for each satellite wins. The SV axis is the union
    across all inputs, with NaN for satellites missing on one day.

    Parameters
    ----------
    *paths:
        One or more SP3 files, in order of precedence for overlaps.
    mask_missing, include_flags, include_accuracy, use, tlim:
        Forwarded to :func:`load_sp3` for each product. The stitched
        ``t0`` is the first retained epoch or NaT for an empty window.
        With multiple inputs, ``orbit_accuracy(time, sv)`` retains the
        file-wide estimate from the source of each winning record.

    Returns
    -------
    xarray.Dataset
        Same data variables as :func:`load_sp3`. Concatenated along
        ``time``; sorted; duplicate times dropped.

    Raises
    ------
    ValueError
        If no paths are provided, or the products specify conflicting
        time systems or coordinate frames.
    """
    if not paths:
        raise ValueError("stitch_sp3 needs at least one path")
    parts = [
        load_sp3(
            p,
            mask_missing=mask_missing,
            include_flags=include_flags,
            include_accuracy=include_accuracy,
            use=use,
            tlim=tlim,
        )
        for p in paths
    ]
    for key in ("time_system", "coord_sys"):
        labels = {part.attrs.get(key, "").strip() for part in parts} - {""}
        if len(labels) > 1:
            raise ValueError(f"incompatible SP3 {key}: {sorted(labels)}")

    if include_accuracy and len(parts) > 1:
        for part in parts:
            part["orbit_accuracy"] = part.orbit_accuracy.broadcast_like(part.clock)

    # Keep the scalar t0 off the concatenation axis and use only one
    # indexing pass for sorting and deduplication.
    combined = (
        parts[0]
        if len(parts) == 1
        else xr.concat(
            parts,
            dim="time",
            join="outer",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            combine_attrs="drop_conflicts",
            fill_value=dict.fromkeys(_FLAGS, False),
        )
    )
    del parts
    times = combined.time.values
    if not np.all(times[1:] > times[:-1]):
        unique, first, inverse = np.unique(times, return_index=True, return_inverse=True)
        if unique.size < times.size:
            # A later file can add satellites at midnight. Fill only
            # entirely absent records so orbits and clocks stay paired.
            arrays = {k: v.values for k, v in combined.data_vars.items() if "time" in v.dims}
            primary = first[inverse]
            for i in np.flatnonzero(primary != np.arange(times.size)):
                dest = primary[i]
                missing = np.isnan(arrays["position"][dest]).all(axis=1)
                if not missing.any():
                    continue
                missing &= np.isnan(arrays["clock"][dest]) & np.isnan(arrays["dclock"][dest])
                missing &= np.isnan(arrays["velocity"][dest]).all(axis=1)
                if missing.any():
                    for values in arrays.values():
                        values[dest, missing] = values[i, missing]
        combined = combined.isel(time=first)

    combined["t0"] = combined.time.values[0] if times.size else np.datetime64("NaT", "ns")
    combined.attrs["Nepoch"] = combined.sizes["time"]
    return combined


__all__ = ["load_sp3", "sp3_range_sigma", "sp3time", "stitch_sp3", "write_sp3"]
