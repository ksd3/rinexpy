"""Decode Compact RINEX 1 and 3 into RINEX observation records.

The character differences describe epoch headers, satellite lists and
indicators. Numeric differences track receiver clocks and each observation
channel independently. Only the previous epoch's state is required.

Y. Hatanaka (2008), A Compression Format and Tools for GNSS Observation
Data, Appendix 1, Eq. 3 and Appendix 2, Tables A1-A3.
https://www.gsi.go.jp/common/000045517.pdf
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from io import StringIO
from typing import IO, Any

from . import _native

# A record for 999 signals, even with 16-digit signed differences,
# order prefixes and flags, is shorter than 22,000 characters.
_LINE_LIMIT = 32768


def _has_native_decoder() -> bool:
    # Older wheels did not validate reconstructed widths and could leave
    # stale CRINEX 1 indicators on a new observation arc.
    return bool(getattr(_native.CrinexSVDecoder, "validated_fields", False))


def _record(stream: IO[str], kind: str) -> str:
    line = stream.readline(_LINE_LIMIT + 1)
    if not line:
        raise ValueError(f"truncated CRINEX {kind}")
    if len(line) > _LINE_LIMIT:
        raise ValueError(f"overlong CRINEX {kind}")
    return line.rstrip("\r\n")


class _Series:
    """Invert successive integer differences, ramping up to the given order."""

    __slots__ = ("order", "state")

    def __init__(self) -> None:
        self.order = -1
        self.state: list[int] = []

    def step(self, token: str) -> int:
        if token[1:2] == "&":
            if token[0] not in "01234567":
                raise ValueError("unsupported CRINEX difference order")
            self.order = int(token[0])
            self.state.clear()
            token = token[2:]
        elif self.order < 0:
            raise ValueError("uninitialized CRINEX difference")
        digits = token[1:] if token[:1] in ("+", "-") else token
        if len(digits) > 16 or not digits.isdecimal():
            raise ValueError("invalid CRINEX integer")
        delta = int(token)
        state = self.state
        if len(state) < self.order:
            state.append(0)
        for i in range(len(state) - 1, -1, -1):
            delta += state[i]
            state[i] = delta
        return delta


def _fixed(value: int, decimals: int) -> str:
    """Write the RNXCMP spelling of a scaled integer, e.g. -.004."""
    whole, frac = divmod(abs(value), 10**decimals)
    sign = "-" if value < 0 else ""
    field = f"{sign}{whole or ''}.{frac:0{decimals}d}"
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


class _Satellite:
    """Python implementation of the per-satellite decoder for portable installs."""

    def __init__(self, sv: str, n: int, legacy: bool) -> None:
        self.channels: list[_Series | None] = [None] * n
        self.flags = [" "] * (2 * n)
        self.legacy = legacy

    def decode_line(self, line: str) -> str:
        channels, flags = self.channels, self.flags
        n = len(channels)
        # The first n spaces are separators, including successive spaces
        # for missing values. The entire suffix is one indicator difference.
        parts = line.split(" ", n)
        if len(parts) > n:
            suffix = parts.pop()
            for j, c in enumerate(suffix[: 2 * n]):
                if c != " ":
                    flags[j] = " " if c == "&" else c
        fields = []
        for j, channel in enumerate(channels):
            a = 2 * j
            if j >= len(parts) or not parts[j]:
                channels[j] = None
                if self.legacy:
                    flags[a] = flags[a + 1] = " "
                fields.append(" " * 16)
            else:
                if channel is None:
                    channels[j] = channel = _Series()
                fields.append(_fixed(channel.step(parts[j]), 3) + flags[a] + flags[a + 1])
        return "".join(fields)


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


def _iter_crinex(stream: IO[str]) -> Iterator[str]:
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
    text = _native.TextDiffState() if native else _EpochText()
    make_decoder = _native.CrinexSVDecoder if native else _Satellite
    complete = modern and native and hasattr(make_decoder, "decode_record")
    records: list[Callable[[str], str]] = []
    satellites: dict[str, Any] = {}
    last_ids = ""
    clock: _Series | None = None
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
            last_ids = ""
            clock = None
            initialized = True
        elif not initialized:
            raise ValueError("uninitialized CRINEX epoch")
        # An empty difference repeats the previous epoch exactly.
        epoch = text.step(line.rstrip("\r\n"))
        try:
            flag = int(epoch[flag_start])
            count = int(epoch[flag_start + 1 : flag_start + 4])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"invalid CRINEX epoch {epoch[:35]!r}") from exc
        if count < 0 or flag > 6:
            raise ValueError(f"invalid CRINEX epoch {epoch[:35]!r}")
        if flag > 1:
            # Event text is stored verbatim. There is no clock line.
            yield epoch.rstrip() + "\n"
            for _ in range(count):
                event = _record(stream, "event")
                _update_layout(event, layouts, modern)
                yield event + "\n"
            satellites.clear()
            records.clear()
            last_ids = ""
            clock = None
            initialized = False
            continue

        ids = epoch[first_sv : first_sv + 3 * count]
        if len(ids) != 3 * count:
            raise ValueError("incomplete CRINEX satellite list")
        if ids != last_ids:
            satellites = _satellites(ids, layouts, satellites, modern, make_decoder)
            if complete:
                records = [decoder.decode_record for decoder in satellites.values()]
            last_ids = ids

        # The clock line is present even when blank. Consuming all blank
        # lines here would silently shift an empty satellite onto its neighbour.
        token = _record(stream, "receiver clock").strip()
        head = epoch[:41] if modern else epoch[:32] + ids[:36]
        if token:
            if clock is None:
                clock = _Series()
            head = head.ljust(41 if modern else 68) + _fixed(clock.step(token), decimals)
        else:
            clock = None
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


def crx2rnx(crx_text: str) -> str:
    """Return reconstructed RINEX observation text for a Compact RINEX string.

    Runs on Python alone, using the optional native decoder when available.
    For large products, use :func:`rinexpy.opener` to read records in order.
    """
    return "".join(_iter_crinex(StringIO(crx_text)))


__all__ = ["crx2rnx"]
