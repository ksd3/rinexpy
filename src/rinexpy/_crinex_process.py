"""Streaming bridge for the optional RNXCMP executable shipped by hatanaka."""

from __future__ import annotations

import os
import re
import subprocess
import warnings
from collections.abc import Generator, Iterator
from contextlib import ExitStack, closing
from importlib import resources
from itertools import islice
from threading import Event, Thread
from typing import IO

import numpy as np

from .crinex import _LINE_LIMIT, _iter_crinex

_INPUT_BLOCK = 32768
_DIAGNOSTICS = 16384
_BODY_BYTES = b"0123456789 -+&>GRECJSI\r\n"
_CLASSES = bytes.maketrans(b"123456789+GRECJSI\r", b"000000000-GGGGGGG\n")
# After translation each 0 stands for any digit. In the first slot
# reject extra order digits, an empty value or a second ampersand.
# The indicator suffix can legitimately contain a token like 6&.
_INVALID_INITIALIZER = re.compile(rb"\n(?:00+&|0&(?:[ \n]|-?0+&))")
_DIGIT = ord("0")
_SIGN = ord("-")
_MARKER = ord(">")
_NEWLINE = ord("\n")


class _Replay(Exception):
    """Finish through the in-tree decoder when RNXCMP cannot preserve the records."""


def _needs_strict_parser(payload: bytes) -> bool:
    """Catch common integer errors that RNXCMP silently treats as zero or a prefix."""
    if payload.translate(None, _BODY_BYTES):
        ordinary = []
        for line in payload.splitlines():
            if not line.translate(None, _BODY_BYTES):
                ordinary.append(line)
            # Full epochs include a decimal point. Station receivers can
            # also insert free-form comments each hour.
            elif not line.startswith((b">", b"&")) and line[60:80].strip() != b"COMMENT":
                return True
        payload = b"\n".join(ordinary)

    # A system letter can occur in a differential satellite list at
    # offsets 32, 35, ... (legacy) or 41, 44, ... (modern). Elsewhere
    # even a one-letter typo can turn a difference into a plausible zero.
    text = b"\n" + payload.translate(_CLASSES) + b"\n"
    pos = text.find(b"G")
    while pos >= 0:
        column = pos - text.rfind(b"\n", 0, pos) - 1
        if column < 32 or (column - 32) % 3:
            return True
        pos = text.find(b"G", pos + 1)

    # Check adjacent byte classes over the entire input block. A sign
    # needs a following digit and cannot occur inside a number.
    data = np.frombuffer(text, dtype=np.uint8)
    if ((data[1:-1] == _SIGN) & ((data[2:] != _DIGIT) | (data[:-2] == _DIGIT))).any():
        return True
    return b"&" in text and _INVALID_INITIALIZER.search(text) is not None


def reference_records(source: IO[str]) -> Iterator[str]:
    """Use the installed helper if executable, or decode in Python.

    Only opened files take this path. A caller-supplied input could wait
    indefinitely for more data, so those always read in the calling thread.
    No process is started until the first decoded line is requested.
    """
    if not source.seekable():
        yield from _iter_crinex(source)
        return
    start = source.tell()
    emitted = 0
    with ExitStack() as stack:
        try:
            name = "crx2rnx.exe" if os.name == "nt" else "crx2rnx"
            resource = resources.files("hatanaka.bin").joinpath(name)
            executable = stack.enter_context(resources.as_file(resource))
            process = stack.enter_context(
                subprocess.Popen(
                    [str(executable), "-"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            )
        except (ImportError, OSError):
            # No input has moved yet. An absent wheel or an unavailable
            # executable can fall back without repeating any records.
            yield from _iter_crinex(source)
            return
        records = stack.enter_context(closing(_pipe_records(source, process)))
        try:
            for line in records:
                emitted += 1
                yield line
        except _Replay:
            pass
        else:
            return

    # Reap the subprocess and join its input pump before rewinding. Rebuild
    # differential state in order and skip only complete lines already sent.
    source.seek(start)
    yield from islice(_iter_crinex(source), emitted, None)


def _pipe_records(source: IO[str], process: subprocess.Popen[bytes]) -> Generator[str, None, None]:
    """Pump all three pipes concurrently with bounded buffers.

    Reading only stdout in this thread avoids a deadlock when the child
    writes before consuming the rest of stdin. The diagnostics pipe must
    also drain even if malformed input produces many warnings.
    """
    stdin, stdout, stderr = process.stdin, process.stdout, process.stderr
    assert stdin is not None and stdout is not None and stderr is not None
    stop = Event()
    errors: list[Exception] = []
    diagnostics = bytearray()

    def send_input() -> None:
        try:
            with stdin:
                header = True
                while not stop.is_set() and (block := source.read(_INPUT_BLOCK)):
                    if not block.endswith("\n"):
                        block += source.readline(_LINE_LIMIT + 1)
                    raw = block.encode("ascii")
                    payload = raw
                    if header:
                        end = raw.find(b"END OF HEADER")
                        if end < 0:
                            stdin.write(raw)
                            continue
                        header = False
                        payload = raw[raw.find(b"\n", end) + 1 :]
                    # Some helper versions silently accept words like
                    # "invalid" as zero differences. Unexpected bytes,
                    # including free-form events, need the strict parser.
                    if _needs_strict_parser(payload):
                        raise _Replay
                    stdin.write(raw)
        except BrokenPipeError:
            # On malformed data the executable can exit before consuming
            # its input. Its status and diagnostics are checked below.
            pass
        except Exception as exc:
            errors.append(exc)

    def read_errors() -> None:
        while block := stderr.read(4096):
            if len(diagnostics) < _DIAGNOSTICS:
                diagnostics.extend(block[: _DIAGNOSTICS - len(diagnostics)])

    started = []
    try:
        for target in (read_errors, send_input):
            thread = Thread(target=target, name=f"rinexpy-crx-{target.__name__}")
            thread.start()
            started.append(thread)
        modern = False
        while line := stdout.readline(_LINE_LIMIT + 1):
            if len(line) > _LINE_LIMIT:
                raise ValueError("overlong RNXCMP output line")
            # RNXCMP can stop an epoch at an uninitialized indicator.
            # The next marker then appears in the preceding measurement,
            # or the final line arrives without a terminator.
            if line[0] == _MARKER:
                modern = True
            elif modern and _MARKER in line:
                raise _Replay
            if line[-1] != _NEWLINE:
                raise _Replay
            yield line.decode("ascii").replace("\r\n", "\n")
        status = process.wait()
    finally:
        # A closed iterator, failed parser or rewind must stop the child
        # before joining a writer that could be waiting on a full pipe.
        stop.set()
        if process.poll() is None:
            process.kill()
        for worker in started:
            worker.join()
        process.wait()

    if errors:
        raise errors[0]
    message = diagnostics.decode("ascii", errors="replace").strip()
    if status not in (0, 2):
        raise ValueError(f"CRINEX decompression failed (status {status}): {message}")
    if message or status == 2:
        warnings.warn(message or "RNXCMP reported a warning", stacklevel=2)
