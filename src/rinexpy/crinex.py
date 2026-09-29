"""Decode Compact RINEX 1.0, 3.0 and 3.1 into RINEX observation records.

The character differences describe epoch headers, satellite lists and
indicators. Numeric differences track receiver clocks and each observation
channel independently. Only the previous epoch's state is required.

Y. Hatanaka (2008), A Compression Format and Tools for GNSS Observation
Data, Appendix 1, Eq. 3 and Appendix 2, Tables A1-A3.
https://www.gsi.go.jp/common/000045517.pdf
GSI RNXCMP 4.2.0 release notes, Compact RINEX 3.1 (2025-07-30).
https://terras.gsi.go.jp/ja/crx2rnx/CHANGES.txt
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterator, Sequence
from io import BytesIO, StringIO
from math import nan
from struct import Struct
from typing import IO, Any

from . import _native

# A record for 999 signals, even with 16-digit signed differences,
# order prefixes and flags, is shorter than 22,000 characters.
_LINE_LIMIT = 32768
_INDICATORS = {str(i): float(i) for i in range(10)}


def _has_native_decoder() -> bool:
    # Older wheels did not validate reconstructed widths and could leave
    # stale CRINEX 1 indicators on a new observation arc.
    return bool(getattr(_native.CrinexSVDecoder, "validated_fields", False))


def _checked(line: str, kind: str) -> str:
    if not line:
        raise ValueError(f"truncated CRINEX {kind}")
    if len(line) > _LINE_LIMIT:
        raise ValueError(f"overlong CRINEX {kind}")
    return line.rstrip("\r\n")


def _record(stream: IO[str], kind: str) -> str:
    return _checked(stream.readline(_LINE_LIMIT + 1), kind)


class _Series:
    """Invert successive integer differences, ramping up to the given order."""

    __slots__ = ("order", "state")

    def __init__(self) -> None:
        self.order = -1
        self.state: list[int] = []

    def step(self, token: str) -> int:
        if len(token) > 1 and token[1] == "&":
            if token[0] not in "01234567":
                raise ValueError("unsupported CRINEX difference order")
            self.order = int(token[0])
            self.state.clear()
            token = token[2:]
        elif self.order < 0:
            raise ValueError("uninitialized CRINEX difference")
        digits = token[1:] if token and token[0] in "+-" else token
        if len(digits) > 16 or not digits.isdecimal():
            raise ValueError("invalid CRINEX integer")
        delta = int(token)
        state = self.state
        if len(state) < self.order:
            state.append(0)
        # Most reference-encoded records use third differences. Integrate
        # those three accumulators without a range and iterator per cell.
        if len(state) == 3:
            delta += state[2]
            state[2] = delta
            delta += state[1]
            state[1] = delta
            delta += state[0]
            state[0] = delta
            return delta
        for i in range(len(state) - 1, -1, -1):
            delta += state[i]
            state[i] = delta
        return delta


def _fixed(value: int, decimals: int) -> str:
    """Write the RNXCMP spelling of a scaled integer, e.g. -.004."""
    # zfill leaves the sign in place. Pad only the fractional digits
    # to preserve RNXCMP's omitted leading zero on sub-unit values.
    digits = str(value).zfill(decimals + (value < 0))
    field = digits[:-decimals] + "." + digits[-decimals:]
    width = 14 if decimals == 3 else decimals + 3
    if len(field) > width:
        raise ValueError(f"CRINEX value exceeds F{width}.{decimals} width")
    return field.rjust(width)


class _EpochText:
    """An unchanged character is a space, and an explicit blank is '&'."""

    def __init__(self) -> None:
        self.text = ""

    def reset(self) -> None:
        self.text = ""

    def step(self, delta: str) -> str:
        base = self.text.ljust(len(delta))
        head = "".join(base[i] if c == " " else c for i, c in enumerate(delta))
        self.text = head.replace("&", " ") + base[len(delta) :]
        return self.text


def _epoch_counts(epoch: str, flag_start: int) -> tuple[int, int]:
    """Read an observation count or the number of special event records."""
    try:
        flag = int(epoch[flag_start])
        count = int(epoch[flag_start + 1 : flag_start + 4])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"invalid CRINEX epoch {epoch[:35]!r}") from exc
    if count < 0 or flag > 6:
        raise ValueError(f"invalid CRINEX epoch {epoch[:35]!r}")
    return flag, count


class _Satellite:
    """Python implementation of the per-satellite decoder for portable installs."""

    def __init__(self, sv: str, n: int, legacy: bool) -> None:
        self.channels: list[_Series | None] = [None] * n
        self.flags = [" "] * (2 * n)
        self.values: list[int | None] = [None] * n
        self.legacy = legacy
        self._numbers = Struct(f"{n}d")
        self._triples = Struct(f"{3 * n}d")

    def _restore(self, line: str) -> None:
        channels, flags, values = self.channels, self.flags, self.values
        n = len(channels)
        # The first n spaces are separators, including successive spaces
        # for missing values. The entire suffix is one indicator difference.
        parts = line.split(" ", n)
        if len(parts) > n:
            suffix = parts.pop()
            for j, c in enumerate(suffix[: 2 * n]):
                if c != " ":
                    flags[j] = " " if c == "&" else c
        present = len(parts)
        for j, channel in enumerate(channels):
            if j >= present or not parts[j]:
                channels[j] = None
                values[j] = None
                if self.legacy:
                    flags[2 * j] = flags[2 * j + 1] = " "
            else:
                if channel is None:
                    channels[j] = channel = _Series()
                value = channel.step(parts[j])
                if not -1_000_000_000_000 < value < 10_000_000_000_000:
                    raise ValueError("CRINEX observation exceeds F14.3 width")
                values[j] = value

    def decode_line(self, line: str) -> str:
        self._restore(line)
        flags = self.flags
        fields = [
            (" " * 14 if v is None else _fixed(v, 3)) + flags[2 * j] + flags[2 * j + 1]
            for j, v in enumerate(self.values)
        ]
        return "".join(fields)

    def advance(self, line: str) -> None:
        self._restore(_checked(line, "observation"))

    def decode_values(self, line: str, indicators: bool) -> bytes:
        """Provide the same packed float64 rows as the optional native decoder."""
        self.advance(line)
        if not indicators:
            return self._numbers.pack(*[nan if v is None else v / 1000 for v in self.values])
        out = [nan] * (3 * len(self.values))
        flags = self.flags
        for j, v in enumerate(self.values):
            if v is not None:
                out[3 * j] = v / 1000
            # Modern character differences are independent of numeric
            # gaps. _restore already clears both flags on a legacy gap.
            out[3 * j + 1] = _INDICATORS.get(flags[2 * j], nan)
            out[3 * j + 2] = _INDICATORS.get(flags[2 * j + 1], nan)
        return self._triples.pack(*out)


def _update_layout(line: str, layouts: dict[str, int], modern: bool) -> None:
    """Read signal counts from original header lines and subsequent events."""
    if modern:
        if line[60:79] != "SYS / # / OBS TYPES" or line[0] == " ":
            return
        key, number = line[0], line[3:6]
    else:
        if line[60:79] != "# / TYPES OF OBSERV" or not line[:6].strip():
            return
        key, number = "", line[:6]
    count = int(number)
    if not 1 <= count <= 999:
        raise ValueError(f"invalid CRINEX signal count {count}")
    layouts[key] = count


def _satellites(
    ids: str,
    layouts: dict[str, int],
    previous: dict[str, Any],
    modern: bool,
    make_decoder: Callable[[str, int, bool], Any],
) -> dict[str, Any]:
    """Keep state for continuous arcs, ordered by the current satellite list."""
    current: dict[str, Any] = {}
    for i in range(0, len(ids), 3):
        sv = ids[i : i + 3]
        if sv in current or not sv[1:].strip().isdigit():
            raise ValueError(f"invalid or repeated CRINEX satellite {sv!r}")
        decoder = previous.get(sv)
        if decoder is None:
            n = layouts.get(sv[0] if modern else "")
            if n is None:
                raise ValueError(f"no CRINEX signal layout for {sv!r}")
            decoder = make_decoder(sv, n, not modern)
        current[sv] = decoder
    return current


class _CompactRows:
    """Pass numeric rows to observation readers while their epoch header is current.

    Signals are differential across epochs. If the reader moves on without
    taking a block (for example after decimation), advance all its channels.
    Satellite membership changes much less often than measurements, so
    cache the ordered methods and normalized names until the list changes.
    """

    def __init__(self, stream: IO[str]) -> None:
        self.systems: Container[str] | None = None
        self.indicators = False
        self.index_only = False
        self.pending = False
        self._readline = stream.readline
        self._svs: list[str] = []
        self._decoders: list[Any] = []
        self._advance: list[Callable[[str], None]] = []

    def bind(self, satellites: dict[str, Any], modern: bool) -> None:
        assert self.systems is not None
        self._svs = []
        self._decoders = []
        self._advance = []
        for sv, decoder in satellites.items():
            if modern:
                sv = sv.replace(" ", "0")
            else:
                sv = (sv[0].strip() or "G") + sv[1:].strip().zfill(2)
            self._advance.append(decoder.advance)
            if sv[0] in self.systems:
                self._svs.append(sv)
                self._decoders.append(decoder.decode_values)
            else:
                self._decoders.append(None)

    def labels(self) -> list[str]:
        """Borrow the current satellite list without allocating numeric rows.

        The next header read consumes pending records, including those
        in epochs rejected by a time filter.
        """
        if not self.pending:
            raise ValueError("no pending CRINEX observations")
        return self._svs

    def read(self) -> tuple[list[str], list[bytes]]:
        """Consume one selected block, advancing any unwanted satellites."""
        if not self.pending:
            raise ValueError("no pending CRINEX observations")
        self.pending = False
        readline = self._readline
        indicators = self.indicators
        if len(self._svs) == len(self._decoders):
            rows = [decode(readline(_LINE_LIMIT + 1), indicators) for decode in self._decoders]
        else:
            rows = []
            for decode, skip in zip(self._decoders, self._advance):
                line = readline(_LINE_LIMIT + 1)
                if decode is None:
                    skip(line)
                else:
                    rows.append(decode(line, indicators))
        return self._svs, rows

    def skip(self) -> None:
        """Advance pending records without emitting measurement rows."""
        self.pending = False
        readline = self._readline
        if self.index_only:
            # Indexing never resumes numeric decoding on this stream. Epochs
            # and receiver clocks have independent differential state. Keep
            # record boundary checks here and validate signals on the worker.
            for _ in self._advance:
                line = readline(_LINE_LIMIT + 1)
                if not line or len(line) > _LINE_LIMIT:
                    _checked(line, "observation")
            return
        for advance in self._advance:
            advance(readline(_LINE_LIMIT + 1))


def _iter_crinex(stream: IO[str], *, compact: _CompactRows | None = None) -> Iterator[str]:
    """Yield newline-terminated RINEX lines while retaining one epoch of state."""
    first = _record(stream, "header")
    for _ in range(9):
        if first.strip():
            break
        first = _record(stream, "header")
    if "CRINEX VERS" not in first[60:80]:
        raise ValueError("not a CRINEX file (missing CRINEX VERS header)")
    version = first[:20].strip()
    modern = version.startswith("3")
    if not modern and not version.startswith("1"):
        raise NotImplementedError(f"unsupported CRINEX version {version!r}")
    _record(stream, "program header")
    layouts: dict[str, int] = {}
    while True:
        line = _record(stream, "header (no END OF HEADER)")
        _update_layout(line, layouts, modern)
        yield line + "\n"
        if line[60:80].rstrip() == "END OF HEADER":
            break

    marker = ">" if modern else "&"
    flag_start = 31 if modern else 28
    first_sv = 41 if modern else 32
    decimals = 12 if modern else 9
    native = _has_native_decoder()
    # Only private observation readers opt into numeric blocks. Normal
    # opener() calls always see the complete RINEX text stream.
    if compact is not None and compact.systems is None:
        compact = None
    if modern and (compact is None or compact.indicators):
        # Older wheels suppressed both digits whenever the associated
        # value was blank. They remain usable for value-only requests.
        native = native and bool(getattr(_native.CrinexSVDecoder, "blank_indicators", False))
    text = _native.TextDiffState() if native else _EpochText()
    make_decoder = _native.CrinexSVDecoder if native else _Satellite
    complete = modern and native and hasattr(make_decoder, "decode_record")
    records: list[Callable[[str], str]] = []
    satellites: dict[str, Any] = {}
    last_ids: str | None = None
    clock: _Series | None = None
    # The five extra RINEX 4.02 digits are a separate character
    # difference, independent of the clock. RNXCMP 4.2.0 carries them
    # across events and full '>' epoch resets, including its -e output.
    picoseconds = _EpochText() if modern and float(version) == 3.1 else None
    initialized = False
    readline = stream.readline
    while line := readline(_LINE_LIMIT + 1):
        if len(line) > _LINE_LIMIT:
            raise ValueError("overlong CRINEX epoch")
        if modern and line[0] == "&":
            # Optional records do not restart the differential series.
            continue
        if line[0] == marker:
            text.reset()
            satellites.clear()
            records.clear()
            last_ids = None
            clock = None
            initialized = True
        elif not initialized:
            raise ValueError("uninitialized CRINEX epoch")
        # An empty difference repeats the previous epoch exactly.
        epoch = text.step(line.rstrip("\r\n"))
        flag, count = _epoch_counts(epoch, flag_start)
        if flag > 1:
            # Event text is stored verbatim. There is no clock line.
            yield epoch.rstrip() + "\n"
            for _ in range(count):
                event = _record(stream, "event")
                _update_layout(event, layouts, modern)
                yield event + "\n"
            satellites.clear()
            records.clear()
            last_ids = None
            clock = None
            initialized = False
            continue

        ids = epoch[first_sv : first_sv + 3 * count]
        if len(ids) != 3 * count:
            raise ValueError("incomplete CRINEX satellite list")
        if ids != last_ids:
            satellites = _satellites(ids, layouts, satellites, modern, make_decoder)
            if compact is not None:
                compact.bind(satellites, modern)
            elif complete:
                records = [decoder.decode_record for decoder in satellites.values()]
            last_ids = ids

        # The clock line is present even when blank. Consuming all blank
        # lines here would silently shift an empty satellite onto its neighbour.
        token = _record(stream, "receiver clock")
        if picoseconds is not None:
            # Only the first space separates the two fields. A leading
            # space means the clock is absent. Further spaces copy digits.
            token, _, delta = token.partition(" ")
            if len(delta) > 5:
                raise ValueError("overlong CRINEX 3.1 picosecond record")
            stamp = picoseconds.step(delta)
            if stamp.strip() and (len(stamp) != 5 or not stamp.isdecimal()):
                raise ValueError(f"invalid CRINEX 3.1 picosecond record: {stamp!r}")
        else:
            token = token.strip()
        head = epoch[:41] if modern else epoch[:32] + ids[:36]
        if token:
            if clock is None:
                clock = _Series()
            head = head.ljust(41 if modern else 68) + _fixed(clock.step(token), decimals)
        else:
            clock = None
        if picoseconds is not None and stamp.strip():
            head = head.ljust(57) + stamp
        if compact is not None:
            compact.pending = True
            yield head.rstrip() + "\n"
            if compact.pending:
                compact.skip()
            continue
        yield head.rstrip() + "\n"
        if complete:
            for decode in records:
                yield decode(readline(_LINE_LIMIT + 1))
            continue
        if not modern:
            for start in range(36, len(ids), 36):
                yield " " * 32 + ids[start : start + 36] + "\n"

        for sv, decoder in satellites.items():
            values = decoder.decode_line(_record(stream, "observation"))
            if modern:
                yield sv + values.rstrip() + "\n"
            else:
                for i in range(0, len(values), 80):
                    yield values[i : i + 80].rstrip() + "\n"


def _encode_crinex31(data: bytes, stamps: Sequence[str]) -> Iterator[bytes]:
    """Insert the RINEX 4.02 extension into RNXCMP's compact clock lines.

    RNXCMP 4.1 can encode the signal, satellite and clock differences when
    supplied with just the seven main fractional digits. Add the five low
    digits as independent character differences, as in RNXCMP 4.2. Stream
    the result in blocks to avoid a second file-sized buffer.
    """
    source = BytesIO(data)
    first = source.readline()
    if first[:20].strip() not in (b"3.0", b"3.1") or b"CRINEX VERS" not in first[60:]:
        raise ValueError("unexpected RNXCMP output for RINEX 4.02")
    program = source.readline()
    if b"CRINEX PROG" not in program[60:]:
        raise ValueError("invalid RNXCMP program header")
    yield b"3.1".ljust(20) + first[20:]
    yield (program[:30].rstrip() + b" / rinexpy").ljust(40) + program[40:]

    block = bytearray()
    for line in source:
        block.extend(line)
        if line[60:80].rstrip() == b"END OF HEADER":
            break
    else:
        raise ValueError("missing END OF HEADER in RNXCMP output")

    previous = ""
    index = 0
    epoch = _EpochText()
    for line in source:
        block.extend(line)
        if line.startswith(b"&"):
            continue
        if line.startswith(b">"):
            epoch.reset()
        head = epoch.step(line.rstrip(b"\r\n").decode("ascii"))
        flag, count = _epoch_counts(head, 31)
        # Special events have no clock record and do not alter the low digits.
        if flag <= 1:
            clock = source.readline()
            if not clock or index >= len(stamps):
                raise ValueError("unexpected RNXCMP epoch or missing receiver clock")
            # After a nonzero stamp a missing extension must explicitly
            # return to zero. A blank difference repeats the previous value.
            stamp = stamps[index] or ("00000" if previous else "")
            index += 1
            if stamp != previous:
                base = previous.ljust(5)
                delta = "".join(" " if c == base[j] else c for j, c in enumerate(stamp)).rstrip()
                block.extend(clock.rstrip(b"\r\n") + b" " + delta.encode("ascii") + b"\n")
                previous = stamp
            else:
                block.extend(clock)
        for _ in range(count):
            record = source.readline()
            if not record:
                raise ValueError("truncated RNXCMP output")
            block.extend(record)
            if len(block) >= 65536:
                yield bytes(block)
                block.clear()
    if index != len(stamps):
        raise ValueError("RNXCMP returned fewer epochs than requested")
    if block:
        yield bytes(block)


def crx2rnx(crx_text: str) -> str:
    """Return reconstructed RINEX observation text for a Compact RINEX string.

    Runs on Python alone, using the optional native decoder when available.
    For large products, use :func:`rinexpy.opener` to read records in order.
    """
    return "".join(_iter_crinex(StringIO(crx_text)))


__all__ = ["crx2rnx"]
