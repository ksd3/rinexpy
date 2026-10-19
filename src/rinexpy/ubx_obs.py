"""Turn u-blox RXM-RAWX records into observation datasets on the GPS time scale."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from ._io import _gzip_stream
from ._obs import attach_station_attrs
from ._time import normalize_tlim, observation_bounds
from ._types import MeasSelection, SystemSelection, TimeLimit
from .ubx import UBXDecoder, _Source

_Input = str | Path | _Source
_GPS_NS = int(np.datetime64("1980-01-06", "ns").astype(np.int64))
_WEEK_NS = 604800 * 10**9
_HEADER = struct.Struct("<dHbBBB2x")

# UBX-23006991, signal identifiers and UBX-RXM-RAWX. GPS L2 CL and CM
# are different tracking codes. BeiDou B1I is band 2 in RINEX 3.05.
_SIGNALS = {
    0: ("G", {0: "1C", 3: "2L", 4: "2S", 6: "5I", 7: "5Q"}),
    1: ("S", {0: "1C"}),
    2: ("E", {0: "1C", 1: "1B", 3: "5I", 4: "5Q", 5: "7I", 6: "7Q"}),
    3: ("C", {0: "2I", 1: "2I", 2: "7I", 3: "7I", 5: "1P", 6: "1D", 7: "5P", 8: "5D"}),
    5: ("J", {0: "1C", 1: "1Z", 4: "2S", 5: "2L", 8: "5I", 9: "5Q"}),
    6: ("R", {0: "1C", 2: "2C"}),
    7: ("I", {0: "5A"}),
}
_MAX_PRN = {"G": 32, "E": 36, "C": 63, "J": 10, "R": 32, "I": 14}
_SYSTEMS = "".join(sorted(s for s, _ in _SIGNALS.values()))
_CODES = sorted({code for _, signals in _SIGNALS.values() for code in signals.values()})
_ROW = np.dtype(
    [
        ("pr", "<f8"),
        ("cp", "<f8"),
        ("doppler", "<f4"),
        ("gnss", "u1"),
        ("sv", "u1"),
        ("sig", "u1"),
        ("freq", "u1"),
        ("lock", "<u2"),
        ("cno", "u1"),
        ("pr_std", "u1"),
        ("cp_std", "u1"),
        ("do_std", "u1"),
        ("status", "u1"),
        ("reserved", "u1"),
    ]
)


def _tables() -> tuple[np.ndarray, np.ndarray]:
    satellites = np.full((256, 256), -1, np.int16)
    signals = np.full_like(satellites, -1)
    for gnss, (system, codes) in _SIGNALS.items():
        # u-blox reports SBAS PRNs directly. RINEX subtracts 100.
        prns = np.arange(120, 159) if system == "S" else np.arange(1, _MAX_PRN[system] + 1)
        satellites[gnss, prns] = _SYSTEMS.index(system) * 100 + prns % 100
        for sig, code in codes.items():
            signals[gnss, sig] = _CODES.index(code)
    return satellites, signals


_SAT, _SIG = _tables()


@dataclass
class _Epochs:
    times: list[int] = field(default_factory=list)
    resets: list[bool] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    body: bytearray = field(default_factory=bytearray)
    skipped: int = 0


@dataclass
class _Tracking:
    """Keep only the most recent receiver state for each satellite and signal."""

    slots: dict[str, int] = field(default_factory=dict)
    previous: dict[int, tuple[int, bool, bool]] = field(default_factory=dict)

    def indicators(
        self, rows: np.ndarray, valid: np.ndarray, tracks: np.ndarray, order: np.ndarray
    ) -> np.ndarray:
        # Stable grouping puts consecutive samples for the same link together.
        # A gap due to another satellite rising or setting cannot move the
        # lock history into a different signal slot.
        keys = tracks[order]
        first = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        last = np.r_[first[1:] - 1, keys.size - 1]
        lock = rows["lock"][order]
        status = rows["status"][order]
        half = status & 8 != 0
        good = valid[order]
        slip = lock == 0
        slip[1:] |= (lock[1:] < lock[:-1]) | (half[1:] != half[:-1]) | ~good[:-1]
        for a, b in zip(first, last, strict=True):
            key = int(keys[a])
            previous = self.previous.get(key)
            slip[a] = lock[a] == 0
            if previous is not None:
                old_lock, old_half, old_good = previous
                slip[a] |= (lock[a] < old_lock) or (half[a] != old_half) or not old_good
            self.previous[key] = int(lock[b]), bool(half[b]), bool(good[b])
        lli = slip.astype(np.uint8) | ((status & 4 == 0).astype(np.uint8) << 1)
        result = np.empty(keys.size)
        result[order] = np.where(good & (lli != 0), lli, np.nan)
        return result

    def channels(self, rows: np.ndarray) -> dict[str, int]:
        glonass = rows["gnss"] == 6
        values = rows["sv"][glonass].astype(np.int16) * 16 + rows["freq"][glonass]
        slots: dict[str, int] = {}
        for pair in np.flatnonzero(np.bincount(values)):
            name, channel = f"R{pair // 16:02d}", int(pair % 16) - 7
            if self.slots.setdefault(name, channel) != channel:
                raise ValueError(f"GLONASS channel changed for {name} in UBX recording")
            slots[name] = channel
        return slots


def _dataset(
    batch: _Epochs,
    history: _Tracking,
    systems: set[str] | None,
    prefixes: tuple[str, ...],
    useindicators: bool,
    marker_name: str | None,
    strict: bool,
) -> xr.Dataset:
    rows = np.frombuffer(batch.body, _ROW)
    epoch = np.repeat(np.arange(len(batch.times)), batch.counts)
    sv = _SAT[rows["gnss"], rows["sv"]]
    signal = _SIG[rows["gnss"], rows["sig"]]
    valid = (sv >= 0) & (signal >= 0) & ((rows["gnss"] != 6) | (rows["freq"] <= 13))
    skipped = valid.size - int(valid.sum())
    if skipped and strict:
        bad = rows[np.flatnonzero(~valid)[0]]
        raise ValueError(
            f"unsupported RAWX measurement gnssId={bad['gnss']}, "
            f"svId={bad['sv']}, sigId={bad['sig']}, freqId={bad['freq']}"
        )
    if systems is not None:
        keep = np.array([s in systems for s in _SYSTEMS])
        valid &= keep[sv // 100]
    if prefixes:
        valid &= np.array(
            [any((c + code).startswith(prefixes) for c in "CLDS") for code in _CODES]
        )[signal]
    if not valid.all():
        rows, epoch, sv, signal = rows[valid], epoch[valid], sv[valid], signal[valid]
    slots = history.channels(rows)
    satellites = np.flatnonzero(np.bincount(sv))
    labels = [f"{_SYSTEMS[s // 100]}{s % 100:02d}" for s in satellites]
    column = np.searchsorted(satellites, sv)
    shape = (len(batch.times), len(labels))
    # Two u-blox signal IDs may denote one RINEX code. Never silently
    # overwrite the first sample if a receiver reports both in one epoch.
    tracks = sv * len(_CODES) + signal
    order = np.argsort(tracks, kind="stable")
    if np.any((tracks[order[1:]] == tracks[order[:-1]]) & (epoch[order[1:]] == epoch[order[:-1]])):
        raise ValueError("duplicate RAWX observations for the same satellite and signal")
    status = rows["status"]
    phase = rows["cp"]
    good = (status & 2 != 0) & (rows["cp_std"] & 15 != 15) & np.isfinite(phase) & (phase != -0.5)
    arrays = {
        "C": np.where((status & 1 != 0) & np.isfinite(rows["pr"]), rows["pr"], np.nan),
        "L": np.where(good, phase, np.nan),
        "D": np.where(np.isfinite(rows["doppler"]), rows["doppler"], np.nan),
        "S": rows["cno"],
    }
    lli = history.indicators(rows, good, tracks, order) if useindicators and tracks.size else None
    variables: dict[str, Any] = {}
    for index in np.flatnonzero(np.bincount(signal)):
        selected = np.flatnonzero(signal == index)
        target = epoch[selected], column[selected]
        sv_systems = np.flatnonzero(np.bincount(sv[selected] // 100))
        attrs = {"systems": "".join(_SYSTEMS[i] for i in sv_systems)}
        for prefix, values in arrays.items():
            name = prefix + _CODES[index]
            if prefixes and not name.startswith(prefixes):
                continue
            matrix = np.full(shape, np.nan)
            matrix[target] = values[selected]
            metadata = {**attrs, "units": "dB-Hz"} if prefix == "S" else attrs
            variables[name] = (("time", "sv"), matrix, metadata)
            if prefix == "L" and lli is not None:
                flags = np.full(shape, np.nan)
                flags[target] = lli[selected]
                variables[name + "lli"] = (("time", "sv"), flags, attrs)
    times = np.asarray(batch.times, dtype=np.int64)
    result = xr.Dataset(
        variables,
        coords={
            "time": times.view("datetime64[ns]"),
            "sv": np.asarray(labels, dtype="U3"),
            "receiver_clock_reset": ("time", np.asarray(batch.resets, dtype=bool)),
        },
        attrs={
            "rinextype": "obs",
            "version": 3.05,
            "time_system": "GPS",
            "interval": float(np.median(np.diff(times))) / 1e9 if times.size > 1 else np.nan,
            "source_format": "UBX-RXM-RAWX",
            "skipped_measurements": skipped,
            "skipped_epochs": batch.skipped,
        },
    )
    if marker_name is not None:
        result.attrs["marker_name"] = marker_name
    if slots:
        attach_station_attrs(result, {"glonass_channels": slots})
    return result


def _read(
    source: _Input,
    chunk_size: int | None,
    use: SystemSelection,
    meas: MeasSelection,
    tlim: TimeLimit,
    useindicators: bool,
    marker_name: str | None,
    strict: bool,
) -> Iterator[xr.Dataset]:
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1000)
    systems = {use} if isinstance(use, str) else set(use) if use is not None else None
    prefixes = (meas,) if isinstance(meas, str) else tuple(meas or ())
    history = _Tracking()
    decoder = UBXDecoder()
    batch = _Epochs()

    def validate() -> None:
        if strict and (decoder.checksum_errors or decoder.truncated_frames):
            raise ValueError("UBX checksum failure or incomplete frame")

    def build() -> xr.Dataset:
        data = _dataset(batch, history, systems, prefixes, useindicators, marker_name, strict)
        data.attrs.update(
            checksum_errors=decoder.checksum_errors, truncated_frames=decoder.truncated_frames
        )
        return data

    with ExitStack() as stack:
        stream: _Source
        if isinstance(source, (str, Path)):
            raw = stack.enter_context(Path(source).expanduser().open("rb"))
            stream = (
                stack.enter_context(_gzip_stream(raw)) if raw.peek(2)[:2] == b"\x1f\x8b" else raw
            )
        else:
            stream = source
        for cls, msg, payload in decoder._frames(stream):
            validate()
            if cls != 2 or msg != 0x15:
                continue
            if len(payload) < 16 or len(payload) != 16 + 32 * payload[11] or payload[13] != 1:
                if strict:
                    raise ValueError("expected a complete RXM-RAWX version 1 message")
                batch.skipped += 1
                continue
            tow, week, _, count, rec_status, _ = _HEADER.unpack_from(payload)
            # Week zero with no measurements occurs while the receiver starts.
            if not count:
                batch.skipped += 1
                continue
            if not week or not 0 <= tow < 604800:
                if strict:
                    raise ValueError("invalid GPS week or time of week in RXM-RAWX")
                batch.skipped += 1
                continue
            # Keep the fractional second out of the large epoch offset.
            stamp = _GPS_NS + week * _WEEK_NS + round(tow * 1e9)
            if stamp > 2**63 - 1:
                if strict:
                    raise ValueError("GPS week outside the datetime64[ns] range")
                batch.skipped += 1
                continue
            if bounds is not None and not bounds[0] <= stamp <= bounds[1]:
                continue
            batch.times.append(stamp)
            batch.resets.append(bool(rec_status & 2))
            batch.counts.append(count)
            batch.body.extend(payload[16:])
            if len(batch.times) == chunk_size:
                yield build()
                batch = _Epochs()
        validate()
        if chunk_size is None or batch.times:
            yield build()


def load_ubx(
    source: _Input,
    *,
    use: SystemSelection = None,
    meas: MeasSelection = None,
    tlim: TimeLimit = None,
    useindicators: bool = True,
    marker_name: str | None = None,
    strict: bool = False,
) -> xr.Dataset:
    """Read u-blox RXM-RAWX version 1 into RINEX 3.05 observation variables.

    Parameters
    ----------
    source:
        File path (plain or gzip), raw bytes, open binary stream or iterable
        of binary chunks. Caller-owned streams stay open.
    use, meas:
        Constellation letters and measurement name prefixes as in
        :func:`rinexpy.load`. The selection keeps timed epochs.
    tlim:
        Inclusive GPS time limits. Lock tracking starts inside this window.
    useindicators:
        Add phase loss-of-lock flags. Bit 0 marks a zero or decreasing lock
        counter, changed half-cycle correction or resumption after an invalid
        phase. Bit 1 marks unresolved half cycles. Blank means neither.
    marker_name:
        Optional station name for subsequent RINEX output.
    strict:
        Raise on corrupt frames, unknown signals, unsupported RAWX versions
        or invalid time tags. Otherwise omit them and report counts in attrs.
        Empty startup epochs and other UBX message types are ignored.

    Returns
    -------
    xarray.Dataset
        Pseudorange in metres, phase in cycles, Doppler in Hz and C/N0
        in dB-Hz indexed by GPS time and satellite. Receiver readings are
        preserved without clock or phase adjustments. Invalid code and
        phase are NaN. A boolean coordinate records receiver clock resets.
        Use :func:`rinexpy.to_rinex_obs` to export. The reset coordinate is
        receiver metadata and is not a RINEX power failure flag.
    """
    return next(_read(source, None, use, meas, tlim, useindicators, marker_name, strict))


def iter_ubx_chunks(
    source: _Input,
    *,
    chunk_size: int = 1024,
    use: SystemSelection = None,
    meas: MeasSelection = None,
    tlim: TimeLimit = None,
    useindicators: bool = True,
    marker_name: str | None = None,
    strict: bool = False,
) -> Iterator[xr.Dataset]:
    """Read a UBX recording or live feed in bounded batches of GPS epochs.

    Parameters
    ----------
    source, use, meas, tlim, useindicators, marker_name, strict:
        Same as :func:`load_ubx`.
    chunk_size:
        Maximum number of accepted RAWX epochs per dataset.

    Yields
    ------
    xarray.Dataset
        Each batch has its own visible satellites and signals. Phase lock
        history carries across batches. Checksum and truncation counts are
        cumulative through the last decoded frame in each batch.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    yield from _read(source, chunk_size, use, meas, tlim, useindicators, marker_name, strict)
