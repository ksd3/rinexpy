"""RINEX clock product reader and interpolation in seconds.

The satellite records in IGS files share timestamps. Receiver records can
outnumber satellites many times over. We collect their names without
parsing receiver clock values when reading satellite products.

See the RINEX Clock 3.00, 3.02 and 3.04 formats, Tables A15-A16.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np
import xarray as xr

from . import _native
from ._common import fortran_float
from ._io import opener
from ._time import datetime_to_ns, normalize_tlim, observation_bounds
from ._types import FileLike, SystemSelection, TimeLimit
from ._version import _SP3_PREFIXES, detect_filetype

log = logging.getLogger(__name__)


def _clock_epoch_ns(parts: list[str]) -> int:
    # F9.6 in the standard. Some free-format records carry more digits.
    if len(parts) != 6:
        raise ValueError("invalid CLK timestamp")
    seconds, _, fraction = parts[5].partition(".")
    if fraction and (not fraction.isdigit() or len(fraction) > 9):
        raise ValueError(f"invalid CLK seconds: {parts[5]!r}")
    stamp = datetime(
        int(parts[0]),
        int(parts[1]),
        int(parts[2]),
        int(parts[3]),
        int(parts[4]),
        int(seconds),
    )
    ns = datetime_to_ns(stamp) + int(fraction.ljust(9, "0"))
    if not -(1 << 63) < ns < (1 << 63):
        raise ValueError(f"CLK time outside datetime64[ns] range: {stamp}")
    return ns


def _clock_header(stream: IO[str], *, references: bool = False) -> dict[str, Any]:
    """Read legacy and widened clock headers, leaving the stream at the data."""
    width = 60
    refs: list[str] = []
    header: dict[str, Any] = {"rinextype": "clk"}
    first = True
    for line in stream:
        if line.rstrip().endswith("END OF HEADER"):
            break
        # A station-only clock file is a valid empty satellite product.
        # An observation or navigation file must not have that appearance.
        if first:
            if not line.strip():
                continue
            if line.startswith(_SP3_PREFIXES) and line[2:3] in {"P", "V"}:
                raise ValueError("expected a RINEX clock file, got SP3")
            first = False
        tag = line[59:].rstrip()[-20:]
        if tag in {"IONEX VERSION / TYPE", "CRINEX VERS   / TYPE"}:
            raise ValueError(f"expected a RINEX clock file, got {tag.split()[0]}")
        if tag == "RINEX VERSION / TYPE":
            version = float(line[:9])
            if not math.isfinite(version):
                raise ValueError("invalid RINEX clock version")
            kind = detect_filetype(line, version)
            if kind != "clk":
                raise ValueError(f"expected a RINEX clock file, got {kind} {version}")
            width = 65 if line[65:85] == tag else 60
            header["version"] = version
            header["RINEX VERSION / TYPE"] = line[:width]
            continue
        label = line[width:].strip()
        if label:
            header.setdefault(label, line[:width])
        if label == "TIME SYSTEM ID":
            header["time_system"] = line[:width].strip()
        if references and label in {"# OF CLK REF", "ANALYSIS CLK REF", "STATION CLK REF"}:
            refs.append(line.rstrip())
    else:
        raise ValueError("missing END OF HEADER in RINEX clock file")
    if refs:
        header["reference_records"] = "\n".join(refs)
    return header


# Keep both decoding paths bounded on high-rate files and one-way streams.
_CLOCK_CHUNK_SIZE = 1 << 19
# The field order is specified by Table A16 of RINEX Clock 3.04.
_CLOCK_FIELDS = (
    ("bias", "s"),
    ("bias_sigma", "s"),
    ("rate", "s/s"),
    ("rate_sigma", "s/s"),
    ("acceleration", "s/s^2"),
    ("acceleration_sigma", "s/s^2"),
)


class _ClockQuery(NamedTuple):
    bounds: tuple[int, int] | None
    auxiliary: bool
    systems: set[str] | None = None
    receiver_types: set[str] | None = None
    sites: set[str] | None = None
    time_only: bool = False


class _ClockBatch(NamedTuple):
    """Retain one timestamp per run, including unsorted or partial epochs."""

    epochs: np.ndarray
    counts: np.ndarray
    names: np.ndarray
    columns: tuple[np.ndarray, ...]
    types: np.ndarray | None = None


def _clock_chunks(stream: IO[str], auxiliary: bool) -> Iterator[str]:
    carry = ""
    while text := stream.read(_CLOCK_CHUNK_SIZE):
        if not text.endswith("\n"):
            text += stream.readline()
        if auxiliary:
            # Keep each primary row and its continuation in one block.
            # If the continuation is missing, retain the next primary row.
            text = carry + text
            carry = ""
            cut = text.rfind("\n", 0, -1) + 1
            last = text[cut:].split(None, 9)
            if (
                len(last) == 10
                and last[0] in {"AS", "AR", "CR", "DR"}
                and last[8] not in ("1", "2")
            ):
                carry = text[cut:]
                text = text[:cut]
        if text:
            yield text
    if carry:
        yield carry


def _clock_numbers(fields: np.ndarray) -> np.ndarray:
    """Decode ordinary E19.12 fields and retry uncommon ones individually."""
    # A sparse station selection may yield only one or two records.
    # For small arrays NumPy avoids the call and retry-mask overhead.
    if _native.decode_clk_fields is None or fields.size < 64:
        return _portable_clock_numbers(fields)
    raw = np.ascontiguousarray(fields).view("u1").reshape(-1, 19)
    values = _native.decode_clk_fields(raw)
    retry = np.isnan(values)
    if np.any(retry):
        values[retry] = _portable_clock_numbers(fields[retry])
    return values


def _portable_clock_numbers(fields: np.ndarray) -> np.ndarray:
    # D exponents are uncommon and need an extra pass when present.
    try:
        return fields.astype(float)
    except ValueError:
        raw_fields = fields.tobytes().replace(b"D", b"E").replace(b"d", b"e")
        return np.frombuffer(raw_fields, fields.dtype).astype(float)


def _fixed_clocks(
    text: str,
    query: _ClockQuery,
    stations: set[bytes],
) -> _ClockBatch | None:
    """Decode equal-width AS/AR/CR/DR blocks from 2.00 to 3.04 (Table A16)."""
    # The epoch shifts by five columns with the longer station identifier.
    # Check the actual layout, since some centres use legacy data columns
    # with a newer header. Any irregular block uses the tolerant parser.
    start = 13 if text[13:17].isdigit() else 8
    width = text.find("\n") + 1
    if width < start + 52 or len(text) % width:
        raise ValueError("variable CLK line lengths")
    raw = text.encode("ascii")
    n = len(raw) // width

    def field(pos: int, size: int = 1) -> np.ndarray:
        return np.ndarray(n, f"S{size}", buffer=raw, offset=pos, strides=(width,))

    validated = None
    if _native.scan_clk_rows is not None:
        try:
            validated = _native.scan_clk_rows(np.frombuffer(raw, "u1").reshape(n, width), start)
        except ValueError:
            # A station query may legitimately ignore an irregular AS
            # record. Keep the same selective validation on older wheels.
            pass
    if validated is None and (
        not np.all(field(width - 1) == b"\n")
        or np.count_nonzero(np.frombuffer(raw, "u1") == 10) != n
    ):
        raise ValueError("misaligned CLK rows")
    count = field(start + 26, 6)
    check_rows: slice | np.ndarray = slice(None)
    names: list[bytes] = []
    if query.receiver_types is None:
        if validated is None:
            kinds = field(0, 3)
            sat = kinds == b"AS "
            if not np.all(sat | (kinds == b"AR ") | (kinds == b"CR ") | (kinds == b"DR ")):
                raise ValueError("unsupported fixed CLK record")
            if (
                not np.all(field(start - 1) == b" ")
                or not np.all(field(6, start - 6)[sat] == b" " * (start - 6))
                or not np.all(~sat | ((field(3) > b" ") & (field(4) > b" ") & (field(5) > b" ")))
            ):
                raise ValueError("nonstandard CLK satellite columns")
        else:
            sat = validated
        # The satellite product describes AR and CR labels across the
        # entire file, even under time and constellation filters.
        if not query.time_only and not sat.all():
            sites = np.flatnonzero(~sat)
            names = field(3, start - 3)[sites[field(0)[sites] != b"D"]].tolist()
        if query.systems is not None:
            sat &= np.isin(field(3), [s.encode() for s in query.systems])
        selected = np.flatnonzero(sat)
    else:
        # High-rate AS records can outnumber station measurements by
        # thousands to one. Compare only possible AR, CR and DR rows.
        if not query.receiver_types:
            return None
        selected = np.flatnonzero(field(1) == b"R" if validated is None else ~validated)
        if not selected.size:
            return None
        if validated is None or len(query.receiver_types) != 3:
            kinds = field(0, 2)[selected]
            selected = selected[np.isin(kinds, [s.encode() for s in query.receiver_types])]
        if validated is None and (
            np.any(field(2)[selected] != b" ")
            or np.any(field(3)[selected] <= b" ")
            or np.any(field(start - 1)[selected] != b" ")
        ):
            raise ValueError("nonstandard CLK station columns")
        if query.sites is not None:
            width_name = start - 4
            choices = [
                s.encode().ljust(width_name)
                for s in query.sites
                if 0 < len(s) <= width_name and s.strip() == s
            ]
            if not choices:
                return None
            selected = selected[np.isin(field(3, width_name)[selected], choices)]
        check_rows = selected
    # On station queries validate only the remaining primary rows.
    # A selected continuation or a shifted field takes the tolerant path.
    if validated is None:
        counts_field = count[check_rows]
        if not np.all((counts_field == b"  1   ") | (counts_field == b"  2   ")):
            raise ValueError("shifted CLK fields or continuation record")
        if np.any(field(start + 51)[check_rows] > b" "):
            raise ValueError("shifted CLK bias")
    if names:
        # Deduplicate raw identifiers here. Decode and trim each distinct
        # form only once, after reading the entire product.
        stations.update(names)
    if not selected.size:
        return None
    bounds = query.bounds
    stamps = field(start, 26)[selected]
    starts = np.r_[0, np.flatnonzero(stamps[1:] != stamps[:-1]) + 1]
    epochs = np.fromiter(
        (_clock_epoch_ns(stamp.decode().split()) for stamp in stamps[starts]),
        dtype=np.int64,
        count=starts.size,
    )
    counts = np.diff(np.append(starts, stamps.size))
    if bounds is not None:
        keep = (bounds[0] <= epochs) & (epochs <= bounds[1])
        if not keep.any():
            return None
        if query.time_only:
            starts = starts[keep]
        else:
            selected = selected[np.repeat(keep, counts)]
        epochs, counts = epochs[keep], counts[keep]

    if query.time_only:
        # One finite AS value proves the epoch exists. A bad first value
        # triggers the tolerant parser, which checks the other satellites.
        selected = selected[starts]
        counts = np.ones_like(counts)

    # Postpone numeric decoding until after both filters.
    bias = _clock_numbers(field(start + 32, 19)[selected])
    if not np.isfinite(bias).all():
        raise ValueError("nonfinite CLK bias")
    columns: tuple[np.ndarray, ...] = (bias,)
    if query.auxiliary:
        present = count[selected] == b"  2   "
        if present.any():
            # Clock 3.00 and 3.02 have one space after the bias.
            # Some legacy-width products use the 3.04 two-space gap.
            # Look at the actual end of the sigma before choosing either.
            rows = selected[present]
            if width < start + 72:
                raise ValueError("short CLK sigma")
            if start == 8 and np.all(field(start + 71)[rows] <= b" "):
                offset = start + 52
            elif width >= start + 73 and np.all(field(start + 52)[rows] <= b" "):
                offset = start + 53
            else:
                raise ValueError("shifted CLK sigma")
            sigma = np.full_like(bias, np.nan)
            sigma[present] = _clock_numbers(field(offset, 19)[rows])
            sigma[~np.isfinite(sigma)] = np.nan
            columns = (bias, sigma)
    if query.receiver_types is not None:
        labels = np.char.rstrip(field(3, start - 4)[selected])
        if np.any(labels == b""):
            raise ValueError("empty CLK station")
        return _ClockBatch(epochs, counts, labels, columns, field(0, 2)[selected])
    return _ClockBatch(epochs, counts, field(3, 3)[selected], columns)


def _blank_bias(line: str) -> bool:
    # A damaged fixed-width record can retain the optional sigma with
    # its mandatory bias erased. Splitting alone would promote the sigma
    # to a clock correction, overwriting a valid duplicate.
    start = 13 if line[13:17].isdigit() else 8
    return (
        line[start : start + 4].isdigit()
        and line[start + 19 : start + 20] == "."
        and line[start + 29 : start + 32] == "   "
        and line[start + 32 : start + 51].isspace()
    )


def _clock_extras(tokens: list[str], n: int) -> list[float]:
    """Keep optional fields independent. A missing sigma is not zero."""
    out = [math.nan] * n
    for i, token in enumerate(tokens[:n]):
        try:
            value = fortran_float(token.replace("d", "e"))
        except ValueError:
            continue
        if math.isfinite(value):
            out[i] = value
    return out


def _continuation(line: str, n: int) -> list[float]:
    # In Table A16 of Clock 3.00 and 3.02 the first E19.12 starts
    # in column one. Version 3.04 adds a three-column indent and an
    # extra space between fields. Preserve blank slots in both layouts.
    for offset, step in ((3, 21), (0, 20)):
        stop = offset + (n - 1) * step + 19
        if len(line) < stop or line[stop:].strip() or line[:offset].strip():
            continue
        if all(line[pos + 19 : pos + step].isspace() for pos in range(offset, stop - 19, step)):
            return _clock_extras([line[pos : pos + 19] for pos in range(offset, stop, step)], n)
    return _clock_extras(line.split(), n)


def _loose_clocks(
    text: str,
    query: _ClockQuery,
    stations: set[bytes],
) -> _ClockBatch | None:
    """Preserve free-format, malformed and mixed-width product handling."""
    bounds = query.bounds
    types: list[str] = []
    epochs: list[int] = []
    counts: list[int] = []
    names: list[str] = []
    values: list[float] = []
    extra: list[list[float]] = []
    pending = 0
    last_fields = None
    for line in text.splitlines():
        if pending:
            # A legacy negative rate can begin directly with a minus
            # sign. A missing continuation must leave the next primary.
            if line and (line[0].isspace() or line[0] in "+-.0123456789"):
                extra[-1][1 : pending + 1] = _continuation(line, pending)
                pending = 0
                continue
            pending = 0
        kind = line[:2]
        if query.receiver_types is None and kind in {"AR", "CR"}:
            if query.time_only:
                continue
            fields = line.split(None, 2)
            if len(fields) == 3:
                stations.add(fields[1].encode())
            continue
        if query.receiver_types is not None:
            if kind not in query.receiver_types:
                continue
        elif kind != "AS":
            continue
        fields = line.split(None, 10)
        if len(fields) < 10 or _blank_bias(line):
            continue
        name = fields[1]
        if query.sites is not None and name not in query.sites:
            continue
        if query.systems is not None and name[0] not in query.systems:
            continue
        stamp = fields[2:8]
        try:
            if stamp != last_fields:
                epoch = _clock_epoch_ns(stamp)
                last_fields = stamp
                in_range = bounds is None or bounds[0] <= epoch <= bounds[1]
            count = int(fields[8])
            if not in_range or count < 1:
                continue
            value = fortran_float(fields[9].replace("d", "e"))
            if not math.isfinite(value):
                continue
        except (OverflowError, ValueError) as e:
            log.debug("skip clk line %r: %s", line[:80], e)
            continue
        if not epochs or epochs[-1] != epoch:
            epochs.append(epoch)
            counts.append(0)
        counts[-1] += 1
        names.append(name)
        values.append(value)
        if query.receiver_types is not None:
            types.append(kind)
        if query.auxiliary:
            tokens = fields[10].split() if len(fields) > 10 else []
            n = min(count, len(_CLOCK_FIELDS)) - 1
            extra.append(_clock_extras(tokens[:n], len(_CLOCK_FIELDS) - 1))
            if n > 1 and len(tokens) < 2:
                pending = n - 1
    if not names:
        return None
    columns: tuple[np.ndarray, ...] = (np.asarray(values),)
    if extra:
        columns += tuple(np.asarray(extra).T)
    return _ClockBatch(
        np.asarray(epochs),
        np.asarray(counts),
        np.asarray(names),
        columns,
        np.asarray(types) if types else None,
    )


def _ordered_clock_grid(
    batches: list[_ClockBatch], stamps: np.ndarray, n_fields: int
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None:
    """Reshape repeated satellite runs only after checking each identifier."""
    if not stamps.size or np.any(stamps[1:] < stamps[:-1]):
        return None
    # A block boundary can split any epoch, even when all satellites
    # are reported in the same order every time.
    starts = np.r_[0, np.flatnonzero(stamps[1:] != stamps[:-1]) + 1]
    counts = np.add.reduceat(np.concatenate([b.counts for b in batches]), starts)
    if np.any(counts != counts[0]):
        return None
    shape = (len(starts), int(counts[0]))
    names = np.concatenate([b.names for b in batches]).reshape(shape)
    labels = names[0]
    if np.any(labels[1:] <= labels[:-1]) or not np.all(names == labels):
        return None
    labels = labels.copy()
    del names
    # No row indices, per-satellite searches or scatter are necessary
    # when every cell has exactly one source in output order.
    available = min(max(len(b.columns) for b in batches), n_fields)
    arrays = [
        np.concatenate(
            [
                b.columns[i] if i < len(b.columns) else np.full_like(b.columns[0], np.nan)
                for b in batches
            ]
        ).reshape(shape)
        for i in range(available)
    ]
    arrays.extend(np.full(shape, np.nan) for _ in range(n_fields - available))
    return stamps[starts], labels, arrays


def _clock_grid(batches: list[_ClockBatch], auxiliary: bool) -> xr.Dataset:
    fields = _CLOCK_FIELDS if auxiliary else _CLOCK_FIELDS[:1]
    stamps = np.concatenate([b.epochs for b in batches]) if batches else np.empty(0, np.int64)
    ordered = _ordered_clock_grid(batches, stamps, len(fields))
    if ordered is not None:
        times, labels, arrays = ordered
    else:
        times = np.unique(stamps)
        labels = (
            np.unique(np.concatenate([b.names for b in batches])) if batches else np.empty(0, str)
        )
        arrays = [np.full((times.size, labels.size), np.nan) for _ in fields]
        for batch in batches:
            rows = np.repeat(np.searchsorted(times, batch.epochs), batch.counts)
            cells = rows * labels.size + np.searchsorted(labels, batch.names)
            if np.any(cells[1:] <= cells[:-1]):
                # Repeated indices in a single advanced assignment have no
                # guaranteed order. Resolve them explicitly, last valid row first.
                _, rev = np.unique(cells[::-1], return_index=True)
                keep = cells.size - 1 - rev
                cells = cells[keep]
                columns = tuple(column[keep] for column in batch.columns)
            else:
                columns = batch.columns
            # A newer bias without a sigma must clear a previous duplicate's
            # sigma as well. Each result cell comes from one source record.
            for i, array in enumerate(arrays):
                array.ravel()[cells] = columns[i] if i < len(columns) else np.nan
    return xr.Dataset(
        {
            key: (("time", "sv"), array, {"units": units})
            for (key, units), array in zip(fields, arrays, strict=True)
        },
        coords={"time": times.view("datetime64[ns]"), "sv": labels.astype(str)},
    )


def _clock_batches(
    stream: IO[str], query: _ClockQuery, stations: set[bytes]
) -> Iterator[_ClockBatch]:
    for text in _clock_chunks(stream, query.auxiliary):
        try:
            batch = _fixed_clocks(text, query, stations)
        except (OverflowError, ValueError):
            batch = _loose_clocks(text, query, stations)
        if batch is not None:
            yield batch


def clktime(fn: FileLike, *, use: SystemSelection = None, tlim: TimeLimit = None) -> np.ndarray:
    """Read sorted, unique epochs with a valid satellite clock bias.

    Return a datetime64[ns] array identical to ``load_clk(fn, use=use,
    tlim=tlim).time.values`` without building a satellite grid. Receiver
    records, out-of-range timestamps and epochs without a finite AS bias
    do not contribute. Inclusive bounds use the clock file's time system.
    """
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    systems = set(use) if use else None
    query = _ClockQuery(bounds, auxiliary=False, systems=systems, time_only=True)
    with opener(fn) as f:
        _clock_header(f)
        times = [batch.epochs for batch in _clock_batches(f, query, set())]
    if not times:
        return np.empty(0, "datetime64[ns]")
    return np.unique(np.concatenate(times)).view("datetime64[ns]")


def _collect_clocks(fn: FileLike, query: _ClockQuery) -> tuple[dict[str, Any], list[_ClockBatch]]:
    stations: set[bytes] = set()
    with opener(fn) as f:
        header = _clock_header(f, references=query.receiver_types is not None)
        batches = list(_clock_batches(f, query, stations))
    if query.receiver_types is None:
        # Legacy and 3.04 rows can contain different padding for one ID.
        header["stations"] = sorted({name.decode().split()[0] for name in stations if name.strip()})
    if isinstance(fn, (str, Path)):
        header["filename"] = Path(fn).name
    return header, batches


def load_clk(
    fn: FileLike,
    *,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    include_auxiliary: bool = False,
) -> xr.Dataset:
    """Read satellite clock biases from a RINEX clock file.

    Parameters
    ----------
    fn:
        Path or open text file. Supports the same compression as :func:`rinexpy.opener`.
        An installed native wheel can accelerate standard E19.12 fields.
    use:
        System letters to keep. All satellite systems are read by default.
    tlim:
        Inclusive time bounds in the file's time system. Accepts datetime
        objects or ISO strings.
    include_auxiliary:
        Also return ``bias_sigma`` (seconds), ``rate`` and ``rate_sigma``
        (seconds per second), ``acceleration`` and ``acceleration_sigma``
        (seconds per second squared) from the same record as each bias.
        Omitted or unreadable fields are NaN, including sigma at epochs
        between reported uncertainties. No uncertainties are inferred.

    Returns
    -------
    xarray.Dataset
        Satellite ``bias(time, sv)`` in seconds, with missing cells as NaN.
        The ``stations`` attribute lists AR and CR receiver labels in the
        entire file. If records repeat, the last finite bias wins.
        Unreadable biases and timestamps outside the datetime64[ns] range
        are skipped.

    Raises
    ------
    ValueError
        If the time bounds are invalid, the header declares a different
        product, or the header terminator is missing.
    """
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    systems = set(use) if use else None
    header, batches = _collect_clocks(fn, _ClockQuery(bounds, include_auxiliary, systems))
    ds = _clock_grid(batches, include_auxiliary)
    ds.attrs.update(header)
    return ds


def _receiver_dataset(batches: list[_ClockBatch]) -> xr.Dataset:
    """Assemble sparse receiver data without losing file or jump order."""
    names = np.concatenate([b.names for b in batches]).astype(str) if batches else np.empty(0, str)
    times = np.empty(names.size, np.int64)
    kinds = np.empty(names.size, "U2")
    arrays = {key: np.full(names.size, np.nan) for key, _ in _CLOCK_FIELDS}
    start = 0
    for batch in batches:
        stop = start + batch.names.size
        times[start:stop] = np.repeat(batch.epochs, batch.counts)
        kinds[start:stop] = batch.types
        for (key, _), column in zip(_CLOCK_FIELDS, batch.columns):
            arrays[key][start:stop] = column
        start = stop

    # A second AR row can report a receiver clock jump. Match non-adjacent
    # records too and mark the entire group, preserving both measurements.
    order = np.lexsort((times, kinds, names))
    a, b = order[:-1], order[1:]
    repeated = (times[a] == times[b]) & (names[a] == names[b]) & (kinds[a] == kinds[b])
    duplicate = np.zeros(names.size, bool)
    duplicate[a[repeated]] = True
    duplicate[b[repeated]] = True
    return xr.Dataset(
        {key: ("record", arrays[key], {"units": units}) for key, units in _CLOCK_FIELDS},
        coords={
            "time": ("record", times.view("datetime64[ns]")),
            "station": ("record", names),
            "clock_type": ("record", kinds),
            "repeated_epoch": ("record", duplicate),
        },
    )


def _clock_labels(selection: str | Iterable[str]) -> set[str]:
    return {selection} if isinstance(selection, str) else set(selection)


def load_receiver_clocks(
    fn: FileLike,
    *,
    stations: str | Iterable[str] | None = None,
    types: str | Iterable[str] | None = None,
    tlim: TimeLimit = None,
) -> xr.Dataset:
    """Read receiver clock measurements and discontinuities in file order.

    Parameters
    ----------
    fn:
        RINEX CLK path, compressed product or text stream.
    stations:
        Exact station ID or collection of IDs. A four-character name and
        a nine-character name with that prefix are distinct.
    types:
        Choose one or more of AR (analysis), CR (calibration) and DR
        (discontinuity). By default all three are retained. Satellite AS
        and MS records are excluded.
    tlim:
        Inclusive time bounds in the product's declared time system.

    Returns
    -------
    xarray.Dataset
        One row per valid measurement on the ``record`` dimension, with
        ``time``, ``station`` and ``clock_type`` coordinates. For AR and CR
        the bias is station minus reference. For DR it is the change in
        clock value, after minus before. Missing uncertainties and clock
        derivatives are NaN, with units as in :func:`load_clk`.

        ``repeated_epoch`` marks all records sharing a type, station and
        timestamp. Repeated AR records can indicate a jump, but the file
        can also contain simple duplicates. No samples are merged and no
        jump is inferred. The ``time_system`` attribute, when present, is
        taken from the header. ``reference_records`` preserves all reported
        clock reference header lines and their validity periods.

    Raises
    ------
    ValueError
        If a record type is unknown, the time bounds are invalid, the
        header declares a different product, or the terminator is missing.

    Notes
    -----
    See RINEX Clock 3.04 sections 1 and 2 and Tables A15 and A16.
    Epochs remain in the file's time system. In particular, Clock 3.04
    defines GLO clock tags as UTC(SU) plus three hours.
    """
    allowed = {"AR", "CR", "DR"}
    chosen = allowed if types is None else _clock_labels(types)
    if chosen - allowed:
        raise ValueError("receiver clock types must be AR, CR or DR")
    sites = None if stations is None else _clock_labels(stations)
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    query = _ClockQuery(bounds, auxiliary=True, receiver_types=chosen, sites=sites)
    header, batches = _collect_clocks(fn, query)
    ds = _receiver_dataset(batches)
    ds.attrs.update(header)
    ds.attrs["stations"] = np.unique(ds.station.values).tolist()
    return ds


def stitch_clk(
    *paths: FileLike,
    use: SystemSelection = None,
    tlim: TimeLimit = None,
    include_auxiliary: bool = False,
) -> xr.Dataset:
    """Join RINEX satellite clocks from consecutive or overlapping files.

    Parameters
    ----------
    *paths:
        One or more products in descending order of precedence. Use
        products from a consistent reference and analysis series.
    use, tlim:
        Filter constellations and inclusive clock times in each input,
        as in :func:`load_clk`.
    include_auxiliary:
        Retain uncertainties and derivatives from each winning bias
        record. Missing fields in a winning record stay NaN even if
        another file reports them.

    Returns
    -------
    xarray.Dataset
        Clock bias in seconds on sorted unique time and satellite axes.
        At each cell the first finite bias wins, even if a later file
        adds a different satellite at the same time. Gaps remain NaN.
        No interpolation or alignment of clock datums is performed.

    Raises
    ------
    ValueError
        For no inputs or conflicting declared time systems or analysis
        centres.
    """
    if not paths:
        raise ValueError("stitch_clk needs at least one path")
    parts = [load_clk(p, use=use, tlim=tlim, include_auxiliary=include_auxiliary) for p in paths]
    if len(parts) == 1:
        return parts[0]
    attrs: dict[str, Any] = {"rinextype": "clk"}
    for name in ("time_system", "ANALYSIS CENTER"):
        known = [part.attrs[name].strip() for part in parts if part.attrs.get(name, "").strip()]
        labels = {value.split()[0].upper() for value in known}
        if len(labels) > 1:
            raise ValueError(f"incompatible CLK {name}: {sorted(labels)}")
        if known:
            attrs[name] = known[0]
    attrs["stations"] = sorted({site for d in parts for site in d.attrs["stations"]})
    times = np.unique(np.concatenate([d.time.values for d in parts]))
    labels_sv = np.unique(np.concatenate([d.sv.values for d in parts]))
    fields = _CLOCK_FIELDS if include_auxiliary else _CLOCK_FIELDS[:1]
    arrays = {key: np.full((len(times), len(labels_sv)), np.nan) for key, _ in fields}
    for part in reversed(parts):
        # Overlay higher-priority records last, without clearing cells
        # present only in another file at a shared epoch.
        index = np.ix_(
            np.searchsorted(times, part.time.values),
            np.searchsorted(labels_sv, part.sv.values),
        )
        valid = np.isfinite(part.bias.values)
        complete = valid.all()
        for key, array in arrays.items():
            values = part[key].values
            array[index] = values if complete else np.where(valid, values, array[index])
    return xr.Dataset(
        {key: (("time", "sv"), arrays[key], {"units": units}) for key, units in fields},
        coords={"time": times, "sv": labels_sv},
        attrs=attrs,
    )


_SECONDS = {
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
}


def _bias_scale(ds: xr.Dataset) -> float:
    """Convert declared clock bias units to seconds before combining products."""
    units = str(ds["bias"].attrs.get("units", "s")).strip()
    if units not in _SECONDS:
        raise ValueError(f"unsupported clock bias units {units!r}")
    return _SECONDS[units]


def interpolate_clk(
    ds: xr.Dataset,
    sv: str,
    epoch: datetime | np.datetime64,
    *,
    max_gap: float | None = None,
) -> float:
    """Linearly interpolate one satellite's clock bias.

    Parameters
    ----------
    ds:
        Dataset from :func:`load_clk`, sorted on time. Untagged biases
        are in seconds. Also accepts ms, us, ns and ps.
    sv:
        Satellite identifier.
    epoch:
        Instant in the clock product's time system.
    max_gap:
        Largest span between bracketing samples, in seconds. Default unlimited.

    Returns
    -------
    float
        Bias in seconds or NaN outside coverage, for a missing satellite,
        or when either required sample is missing. Exact matches use only
        the measured sample. For many queries use :func:`interpolate_clocks`.

    Raises
    ------
    ValueError
        If the gap limit is negative or non-finite.
    """
    _check_max_gap(max_gap)
    scale = _bias_scale(ds)
    times = ds["time"].values
    target = np.asarray(epoch, dtype="datetime64[ns]")[()]
    if not times.size or np.isnat(target) or target < times[0] or target > times[-1]:
        return float("nan")
    try:
        j = ds.indexes["sv"].get_loc(sv)
    except KeyError:
        return float("nan")
    idx = int(np.searchsorted(times, target))
    values = ds["bias"].transpose("time", "sv").values
    if times[idx] == target:
        return float(values[idx, j] * scale)
    span = (times[idx] - times[idx - 1]) / np.timedelta64(1, "s")
    if max_gap is not None and span > max_gap:
        return float("nan")
    weight = (target - times[idx - 1]) / (times[idx] - times[idx - 1])
    return float((values[idx - 1, j] * (1 - weight) + values[idx, j] * weight) * scale)


def _check_max_gap(max_gap: float | None) -> None:
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap < 0):
        raise ValueError("max_gap must be finite and nonnegative")


def interpolate_clocks(
    ds: xr.Dataset,
    times: np.ndarray | xr.DataArray | list[datetime],
    *,
    svs: list[str] | np.ndarray | None = None,
    max_gap: float | None = None,
) -> xr.DataArray:
    """Interpolate satellite clocks on a common time grid.

    Parameters
    ----------
    ds:
        Dataset from :func:`load_clk` in strictly increasing time order.
        Untagged biases are in seconds. Also accepts ms, us, ns and ps.
    times:
        One-dimensional query epochs in the clock product's time system.
        Queries may be unsorted or repeated.
    svs:
        Requested satellite order. Missing satellites give NaN columns.
        Defaults to all satellites in the product.
    max_gap:
        Largest bracketing interval in seconds. Use zero to accept only
        measured samples. Default unlimited.

    Returns
    -------
    xarray.DataArray
        Clock bias in seconds, with dimensions ``(time, sv)``. Unavailable
        samples and out-of-range epochs are NaN. This function never
        extrapolates or fills across missing samples.

    Raises
    ------
    ValueError
        If the source time axis is invalid, labels or queries are not
        vectors, or the gap limit is negative or non-finite.
    """
    _check_max_gap(max_gap)
    scale = _bias_scale(ds)
    source = ds["time"].values.astype("datetime64[ns]", copy=False)
    query = np.asarray(times, dtype="datetime64[ns]")
    labels = ds["sv"].values if svs is None else np.asarray(svs, dtype=str)
    if query.ndim != 1 or labels.ndim != 1:
        raise ValueError("times and svs must be one-dimensional")
    if np.isnat(source).any() or (source[1:] <= source[:-1]).any():
        raise ValueError("clock epochs must be strictly increasing")

    out = np.full((query.size, labels.size), np.nan)
    if source.size and ds.sizes["sv"] and query.size and labels.size:
        columns = ds.indexes["sv"].get_indexer(labels)
        values = ds["bias"].transpose("time", "sv").values
        valid = (query >= source[0]) & (query <= source[-1])
        qi = np.flatnonzero(valid)
        right = np.searchsorted(source, query[qi])
        exact = source[right] == query[qi]
        # Taking exact samples directly avoids 0 * NaN when an adjacent
        # clock is unavailable. This is also the usual fast path for PPP.
        out[qi[exact]] = values[right[exact, None], columns]
        if not exact.all():
            qi = qi[~exact]
            right = right[~exact]
            span = source[right] - source[right - 1]
            if max_gap is not None:
                keep = span / np.timedelta64(1, "s") <= max_gap
                qi, right, span = qi[keep], right[keep], span[keep]
            w = ((query[qi] - source[right - 1]) / span)[:, None]
            out[qi] = (
                values[right[:, None] - 1, columns] * (1 - w) + values[right[:, None], columns] * w
            )
        out[:, columns < 0] = np.nan
        if scale != 1.0:
            out *= scale

    return xr.DataArray(
        out,
        dims=("time", "sv"),
        coords={"time": query, "sv": labels},
        name="bias",
        attrs={"units": "s"},
    )


__all__ = [
    "clktime",
    "interpolate_clk",
    "interpolate_clocks",
    "load_clk",
    "load_receiver_clocks",
    "stitch_clk",
]
