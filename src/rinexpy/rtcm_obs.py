"""Resolve RTCM multi-signal observation epochs on a continuous GPS time axis."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from struct import Struct
from typing import Any, BinaryIO, Literal

import numpy as np
import xarray as xr

from . import _native
from ._io import _gzip_stream
from ._signals import _frequencies
from ._time import normalize_tlim, observation_bounds
from ._types import MeasSelection, SystemSelection, TimeBound, TimeLimit
from .glonass import C_M_PER_S, _check_channel, _format_slot_freq
from .gpstime import GPS_EPOCH, LEAP_SECONDS, _datetime_ns
from .rtcm3 import _MSM_SYSTEM_LETTER, RTCM3Decoder, _iter_frames, _msm_labels, decode_message

_GPS_MS = int(np.datetime64(GPS_EPOCH, "ms").astype(np.int64))
_DAY_MS = 86_400_000
_WEEK_MS = 7 * _DAY_MS
_MSM_ORDER = "GRESJCI"
_UTC_LEAPS = tuple((stamp - GPS_EPOCH) // timedelta(milliseconds=1) for stamp, _ in LEAP_SECONDS)
_BeiDouTime = Literal["BDT", "GPS"]


def _anchor(reference_time: TimeBound) -> int:
    stamp = _datetime_ns(reference_time, utc=False, allow_iso=True)
    if stamp.ndim or stamp.item() < _GPS_MS * 1_000_000:
        raise ValueError("reference_time must be a single GPS calendar date since 1980-01-06")
    return int(stamp.item()) // 1_000_000 - _GPS_MS


def _nearest(part: int, anchor: int, period: int) -> int:
    """Resolve a repeating counter by proximity, choosing the earlier time on ties."""
    return part + ((anchor - part + (period - 1) // 2) // period) * period


def _epoch_ms(system: str, tag: int, anchor: int, beidou_time: _BeiDouTime) -> int:
    if system == "R":
        # The apparent 30-bit field is actually DF416 and DF034. The
        # GLONASS day starts three hours before the corresponding UTC day.
        day, tod = divmod(tag, 1 << 27)
        if not 0 <= day <= 6 or tod >= _DAY_MS:
            raise ValueError("unknown GLONASS day or invalid time of day")
        utc = _nearest(day * _DAY_MS + tod - 10_800_000, anchor, _WEEK_MS)
        leaps = bisect_right(_UTC_LEAPS, utc)
        return utc + 1000 * (LEAP_SECONDS[leaps - 1][1] - 19 if leaps else 0)
    if not 0 <= tag < _WEEK_MS:
        raise ValueError("invalid RTCM time of week")
    if system == "C" and beidou_time == "BDT":
        tag += 14_000
    return _nearest(tag, anchor, _WEEK_MS)


def _stamp(ms: int) -> np.datetime64:
    if ms < 0 or (ms + _GPS_MS) * 1_000_000 > 2**63 - 1:
        raise ValueError("resolved RTCM epoch outside supported GPS calendar")
    return np.datetime64((ms + _GPS_MS) * 1_000_000, "ns")


def msm_time(
    message: Mapping[str, Any],
    reference_time: TimeBound,
    *,
    beidou_time: _BeiDouTime = "BDT",
) -> np.datetime64:
    """Resolve one RTCM3 multi-signal message to its nearest GPS calendar time.

    Parameters
    ----------
    message:
        An MSM1 through MSM7 dictionary from :class:`rinexpy.RTCM3Decoder`.
        The raw ``tow_ms`` field includes a day number for GLONASS.
    reference_time:
        A nearby GPS calendar label, e.g. a station log date or the previous
        resolved timestamp. Use a timezone-naive datetime, datetime64 or ISO
        string within half a week of the measurement.
    beidou_time:
        Standard BeiDou time (BDT) trails GPS by 14 seconds. Choose "GPS"
        only for a known feed encoding a GPS counter in BeiDou messages.

    Returns
    -------
    numpy.datetime64
        GPS calendar time. Uses nominal whole-second offsets and the
        package leap-second table for GLONASS. A GLONASS message with
        unknown weekday cannot be placed in a particular week.
    """
    if beidou_time not in {"BDT", "GPS"}:
        raise ValueError("beidou_time must be 'BDT' or 'GPS'")
    system = _MSM_SYSTEM_LETTER.get(message.get("msg_id", -1))
    if system is None or "tow_ms" not in message or message.get("payload_truncated"):
        raise ValueError("expected a complete RTCM multi-signal message")
    tag = message["tow_ms"]
    if not isinstance(tag, (int, np.integer)) or isinstance(tag, bool):
        raise ValueError("expected an integer RTCM time tag")
    return _stamp(_epoch_ms(system, int(tag), _anchor(reference_time), beidou_time))


def _lock_min(index: int) -> int:
    """Minimum DF407 lock time in ms. Each new block doubles the resolution."""
    if index < 64:
        return index
    block, offset = divmod(index, 32)
    return (32 + offset) << (block - 1)


# RTCM 10403.3 §3.5.16. The last lock interval has no upper bound.
_SHORT_LOCK = (0,) + tuple(1 << (i + 4) for i in range(1, 16)) + (float("inf"),)
_LONG_LOCK = tuple(_lock_min(i) for i in range(705)) + (float("inf"),)


def msm_lock_bounds(msg_id: int, lock_time: int) -> tuple[float, float]:
    """Convert a phase lock indicator into a range of possible durations.

    Parameters
    ----------
    msg_id:
        RTCM3 message ID for MSM2 through MSM7.
    lock_time:
        Encoded ``lock_time`` of one observation. MSM2 through MSM5 have four-bit
        indicators, MSM6 and MSM7 use ten bits with a different scale.

    Returns
    -------
    tuple of float
        Inclusive minimum and exclusive maximum duration in seconds. A
        saturated counter has an infinite upper bound. For example,
        ``msm_lock_bounds(1074, 1)`` returns ``(0.032, 0.064)``.
    """
    if msg_id not in _MSM_SYSTEM_LETTER or msg_id % 10 == 1:
        raise ValueError("expected an MSM2 through MSM7 message ID")
    table = _LONG_LOCK if msg_id % 10 >= 6 else _SHORT_LOCK
    if (
        isinstance(lock_time, bool)
        or not isinstance(lock_time, (int, np.integer))
        or not 0 <= lock_time < len(table) - 1
    ):
        raise ValueError("invalid or reserved lock time indicator")
    index = int(lock_time)
    return table[index] / 1000.0, table[index + 1] / 1000.0


# Standard MSM one-based signal IDs (DF395). Only map defined signals.
# Each suffix supplies the frequency band and RINEX tracking attribute.
_MSM_SIGNALS = {
    "G": {
        2: "1C",
        3: "1P",
        4: "1W",
        8: "2C",
        9: "2P",
        10: "2W",
        15: "2S",
        16: "2L",
        17: "2X",
        22: "5I",
        23: "5Q",
        24: "5X",
        30: "1S",
        31: "1L",
        32: "1X",
    },
    "R": {2: "1C", 3: "1P", 8: "2C", 9: "2P"},
    "E": {
        2: "1C",
        3: "1A",
        4: "1B",
        5: "1X",
        6: "1Z",
        8: "6C",
        9: "6A",
        10: "6B",
        11: "6X",
        12: "6Z",
        14: "7I",
        15: "7Q",
        16: "7X",
        18: "8I",
        19: "8Q",
        20: "8X",
        22: "5I",
        23: "5Q",
        24: "5X",
    },
    "S": {2: "1C", 22: "5I", 23: "5Q", 24: "5X"},
    "J": {
        2: "1C",
        9: "6S",
        10: "6L",
        11: "6X",
        15: "2S",
        16: "2L",
        17: "2X",
        22: "5I",
        23: "5Q",
        24: "5X",
        30: "1S",
        31: "1L",
        32: "1X",
    },
    "C": {
        2: "2I",
        3: "2Q",
        4: "2X",
        8: "6I",
        9: "6Q",
        10: "6X",
        14: "7I",
        15: "7Q",
        16: "7X",
        22: "5D",
        23: "5P",
        24: "5X",
        25: "7D",
        30: "1D",
        31: "1P",
        32: "1X",
    },
    "I": {22: "5A"},
}
_Source = BinaryIO | Iterable[bytes] | bytes
# Seven float64s per row. GPS calendar milliseconds fit exactly, as
# do the lock and ambiguity flags. Keep no Python objects per observation.
_pack_row = Struct("=7d").pack
_LOCK_LO = np.array(_SHORT_LOCK[:-1] + _LONG_LOCK[:-1])
_LOCK_HI = np.array(_SHORT_LOCK[1:] + _LONG_LOCK[1:])


def _select_signals(prefixes: tuple[str, ...]) -> dict[str, dict[int, str]]:
    if not prefixes:
        return _MSM_SIGNALS
    # Keep excluded signals distinct from reserved slots. Only the
    # latter count as skipped and cause strict mode to reject the file.
    return {
        system: {
            i: suffix if any((p + suffix).startswith(prefixes) for p in "CLDS") else ""
            for i, suffix in signals.items()
        }
        for system, signals in _MSM_SIGNALS.items()
    }


def _phase_flags(
    ms: np.ndarray, phase: np.ndarray, lock: np.ndarray, half: np.ndarray
) -> np.ndarray:
    """Detect impossible continuity from lock intervals, also across MSM layouts."""
    valid = np.isfinite(phase)
    index = lock.astype(np.intp)
    known = index >= 0
    flags = half.astype(np.uint8) * 2
    # The previous interval advances by delta-t under continuous tracking.
    # A later lock that cannot be that old must have restarted. This also
    # catches a repeated small counter after a long gap.
    loss = (_LOCK_LO[index[:-1]] + np.diff(ms)) >= _LOCK_HI[index[1:]]
    flags[1:] |= (~valid[:-1]) | (loss & known[:-1] & known[1:])
    return np.where(valid & (flags != 0), flags, np.nan)


@dataclass
class _Recording:
    station: int | None
    strict: bool
    channels: dict[str, int]
    signals: dict[str, dict[int, str]]
    tracks: dict[tuple[str, str], bytearray] = field(default_factory=lambda: defaultdict(bytearray))
    positions: dict[int, set[tuple[float, float, float]]] = field(
        default_factory=lambda: defaultdict(set)
    )
    epochs: set[int] = field(default_factory=set)
    skipped_signals: int = 0
    skipped_frames: int = 0
    packed: Any = field(init=False, default=None)

    def __post_init__(self) -> None:
        if _native.MsmTracks is not None and _native.have_decode_msm():
            # One status for each of 32 DF395 slots per constellation.
            mask = "".join(
                "0" if suffix is None else "2" if suffix else "1"
                for system in _MSM_ORDER
                for i in range(1, 33)
                for suffix in (self.signals[system].get(i),)
            )
            self.packed = _native.MsmTracks(mask, self.strict)

    def finish_tracks(self) -> Mapping[tuple[str, str], bytes | bytearray]:
        if self.packed is None:
            return self.tracks
        tracks = {}
        for sys, slot, signal, rows in self.packed.take():
            system = _MSM_ORDER[sys]
            sv = _msm_labels(system)[slot + 19 if system == "S" else slot]
            tracks[sv, self.signals[system][signal]] = rows
        return tracks

    def channel(self, sv: str, number: int) -> None:
        if -7 <= number <= 6 and self.channels.setdefault(sv, number) != number:
            raise ValueError(f"inconsistent GLONASS channel assignments for {sv}")

    def add(self, msg: dict[str, Any], system: str, stamp: int) -> None:
        if self.station is None:
            self.station = msg["station_id"]
        elif self.station != msg["station_id"]:
            raise ValueError("multiple RTCM stations, select one with station_id")
        self.epochs.add(stamp)
        if self.packed is not None:
            if system == "R" and "channels" in msg:
                labels = _msm_labels("R")
                for slot, channel in msg["channels"]:
                    self.channel(labels[slot], channel)
            self.skipped_signals += self.packed.append(stamp)
            return
        kind = msg["msg_id"] % 10
        if system == "R" and kind in (5, 7):
            for sat in msg["satellites"]:
                self.channel(sat["sv"], sat["extended_info"] - 7)
        signals = self.signals[system]
        for cell in msg["observations"]:
            sv = cell["sv"]
            index = cell["signal_index"] + 1
            suffix = signals.get(index)
            if suffix is None or (system == "S" and int(sv[1:]) > 39):
                if self.strict:
                    raise ValueError(f"unsupported RTCM signal {index} for {sv}")
                self.skipped_signals += 1
                continue
            if not suffix:
                continue
            if system == "S":
                # Mask position 1 is PRN 120, written as S20 in RINEX.
                sv = f"S{int(sv[1:]) + 19:02d}"
            lock = cell["lock_time"]
            if kind >= 6:
                if lock > 704 and self.strict:
                    raise ValueError(f"reserved phase lock indicator {lock}")
                lock = 16 + lock if lock <= 704 else -1
            self.tracks[sv, suffix].extend(
                _pack_row(
                    stamp,
                    cell["pseudorange_m"],
                    cell["phase_m"],
                    cell["phase_range_rate_mps"],
                    cell["cnr_dbhz"],
                    lock,
                    cell["half_cycle_ambiguity"],
                )
            )

    def dataset(
        self, prefixes: tuple[str, ...], indicators: bool, marker: str | None
    ) -> xr.Dataset:
        times = np.array(sorted(self.epochs), dtype=np.int64)
        tracks = self.finish_tracks()
        svs = sorted({sv for sv, _ in tracks})
        columns = {sv: j for j, sv in enumerate(svs)}
        shape = len(times), len(svs)
        arrays: dict[str, np.ndarray] = {}
        systems: dict[str, set[str]] = defaultdict(set)
        missing_channels: set[str] = set()

        def store(
            name: str, values: np.ndarray, target: tuple[np.ndarray, int], system: str
        ) -> None:
            if name not in arrays:
                arrays[name] = np.full(shape, np.nan)
            arrays[name][target] = values
            systems[name].add(system)

        for (sv, suffix), rows in tracks.items():
            data = np.frombuffer(rows, dtype="=f8").reshape(-1, 7)
            if (np.diff(data[:, 0]) < 0).any():
                data = data[np.argsort(data[:, 0], kind="stable")]
            ms, code, phase, rate, cnr, lock, half = data.T
            if (np.diff(ms) == 0).any():
                raise ValueError(f"duplicate RTCM measurements for {sv} {suffix} at one epoch")
            target = np.searchsorted(times, ms), columns[sv]
            freq = _frequencies(sv[0], 3.05, self.channels.get(sv)).get(suffix[0])

            for prefix in "CLDS":
                name = prefix + suffix
                if prefixes and not name.startswith(prefixes):
                    continue
                if prefix == "C":
                    store(name, code, target, sv[0])
                elif prefix == "S":
                    store(name, cnr, target, sv[0])
                elif prefix == "D" and not np.isfinite(rate).any():
                    continue
                elif freq is None:
                    if self.strict:
                        raise ValueError(f"missing GLONASS frequency channel for {sv}")
                    missing_channels.add(sv)
                elif prefix == "L":
                    store(name, phase * (freq / C_M_PER_S), target, sv[0])
                    if indicators:
                        store(name + "lli", _phase_flags(ms, phase, lock, half), target, sv[0])
                else:
                    store(name, rate * (-freq / C_M_PER_S), target, sv[0])

        attrs: dict[str, Any] = {
            "rinextype": "obs",
            "version": 3.05,
            "source_format": "RTCM3-MSM",
            "time_system": "GPS",
            "interval": float(np.median(np.diff(times))) / 1000 if times.size > 1 else np.nan,
            "skipped_signals": self.skipped_signals,
            "skipped_frames": self.skipped_frames,
        }
        if self.station is not None:
            attrs["station_id"] = self.station
            positions = self.positions[self.station]
            if len(positions) > 1:
                raise ValueError("reference antenna position changed within the recording")
            if positions:
                attrs["position"] = next(iter(positions))
        if marker:
            attrs["marker_name"] = marker
        if slots := {sv: self.channels[sv] for sv in svs if sv in self.channels}:
            attrs["glonass_slot_freq"] = _format_slot_freq(slots)
        if missing_channels:
            attrs["missing_glonass_channels"] = " ".join(sorted(missing_channels))
        variables: dict[str, Any] = {}
        for name, values in sorted(arrays.items()):
            metadata = {"systems": "".join(sorted(systems[name]))}
            if name.startswith("S"):
                metadata["units"] = "dB-Hz"
            variables[name] = (("time", "sv"), values, metadata)
        labels = ((times + _GPS_MS) * 1_000_000).view("datetime64[ns]")
        return xr.Dataset(
            variables, coords={"time": labels, "sv": np.asarray(svs, dtype="U3")}, attrs=attrs
        )


def load_rtcm3(
    source: str | Path | _Source,
    *,
    reference_time: TimeBound,
    station_id: int | None = None,
    use: SystemSelection = None,
    meas: MeasSelection = None,
    tlim: TimeLimit = None,
    useindicators: bool = True,
    glonass_channels: Mapping[str, int] | None = None,
    beidou_time: _BeiDouTime = "BDT",
    marker_name: str | None = None,
    strict: bool = False,
) -> xr.Dataset:
    """Convert a finite RTCM3 recording of full-range MSM4 to MSM7 to observations.

    Parameters
    ----------
    source:
        Plain or gzip path, raw bytes, open binary stream or iterable of
        chunks. For an ongoing connection feed a finite segment. Streams
        belong to the caller and remain open.
    reference_time:
        A GPS calendar label within half a week of the first observation.
        Later messages use the previous resolved time as their week anchor.
    station_id:
        Optional numeric reference station. A recording containing more
        than one selected station requires an explicit choice.
    use, meas, tlim:
        Constellation letters, observation prefixes and inclusive GPS time
        bounds as in :func:`rinexpy.load`.
    useindicators:
        Mark half-cycle ambiguity and evidence of lost phase lock.
    glonass_channels:
        Satellite-to-channel map (e.g. ``{"R06": -4}``) when neither
        satellite extensions nor message 1020 supply the FDMA frequencies.
        Unknown channels still allow code and strength measurements.
    beidou_time:
        See :func:`msm_time`. Defaults to BeiDou system time.
    marker_name:
        Optional name for the station header.
    strict:
        Reject checksum failures, unsupported or incomplete observations,
        unresolved time tags and missing required GLONASS channels. Normally
        skip and count them. Duplicate satellite signals, changing station
        positions and inconsistent channel assignments always raise.

    Returns
    -------
    xarray.Dataset
        GPS calendar time and satellite-indexed RINEX 3.05 measurements.
        MSM1 through MSM3 carry only fractional ranges and are skipped.
        Station position is the antenna reference point in metres, when
        available. Use :func:`rinexpy.to_rinex_obs` to write the result.
    """
    if station_id is not None and (
        isinstance(station_id, bool)
        or not isinstance(station_id, int)
        or not 0 <= station_id <= 4095
    ):
        raise ValueError("station_id must be an integer in [0, 4095]")
    if beidou_time not in {"BDT", "GPS"}:
        raise ValueError("beidou_time must be 'BDT' or 'GPS'")
    channels = dict(glonass_channels or {})
    for name, number in channels.items():
        if len(name) != 3 or name[0] != "R" or not name[1:].isdigit() or name == "R00":
            raise ValueError("GLONASS channel keys must be satellite labels such as R06")
        _check_channel(number)
    anchor = _anchor(reference_time)
    systems = {use} if isinstance(use, str) else set(use) if use is not None else set(_MSM_SIGNALS)
    prefixes = (meas,) if isinstance(meas, str) else tuple(meas or ())
    bounds = observation_bounds(normalize_tlim(tlim), resolution_ps=1_000_000_000)
    selected = {i for i, s in _MSM_SYSTEM_LETTER.items() if s in systems}
    selected.update((1005, 1006))
    if "R" in systems:
        selected.add(1020)
    decoder = RTCM3Decoder(message_types=selected)
    recording = _Recording(station_id, strict, channels, _select_signals(prefixes))
    with ExitStack() as stack:
        stream: _Source
        if isinstance(source, (str, Path)):
            raw = stack.enter_context(Path(source).expanduser().open("rb"))
            stream = (
                stack.enter_context(_gzip_stream(raw)) if raw.peek(2)[:2] == b"\x1f\x8b" else raw
            )
        else:
            stream = source
        for msg_id, body in _iter_frames(decoder, stream):
            if recording.packed is not None and msg_id in _MSM_SYSTEM_LETTER and msg_id % 10 >= 4:
                message = recording.packed.stage(msg_id, body)
            else:
                message = decode_message(msg_id, body)
            if message.get("payload_truncated"):
                if strict:
                    raise ValueError(f"truncated RTCM message {msg_id}")
                recording.skipped_frames += 1
                continue
            if msg_id == 1020:
                recording.channel(message["sv"], message["freq_channel"])
                continue
            if station_id is not None and message["station_id"] != station_id:
                continue
            if msg_id in (1005, 1006):
                recording.positions[message["station_id"]].add(message["position"])
                continue
            if msg_id % 10 < 4:
                if strict:
                    raise ValueError(
                        f"RTCM message {msg_id} has only fractional millisecond ranges"
                    )
                recording.skipped_frames += 1
                continue
            system = _MSM_SYSTEM_LETTER[msg_id]
            try:
                stamp = _epoch_ms(system, message["tow_ms"], anchor, beidou_time)
                _stamp(stamp)
            except ValueError:
                if strict:
                    raise
                recording.skipped_frames += 1
                continue
            anchor = stamp
            if bounds is not None and not bounds[0] <= stamp + _GPS_MS <= bounds[1]:
                continue
            recording.add(message, system, stamp)
    if strict and (decoder.checksum_errors or decoder.truncated_frames):
        raise ValueError("RTCM checksum failure or incomplete frame")
    data = recording.dataset(prefixes, useindicators, marker_name)
    data.attrs.update(
        checksum_errors=decoder.checksum_errors, truncated_frames=decoder.truncated_frames
    )
    return data
