"""Streaming bridge for the optional RNXCMP executable shipped by hatanaka."""

from __future__ import annotations

import os
import subprocess
import warnings
from collections.abc import Iterator
from contextlib import ExitStack
from importlib import resources
from threading import Event, Thread
from typing import IO

from .crinex import _LINE_LIMIT, _iter_crinex

_INPUT_BLOCK = 32768
_DIAGNOSTICS = 16384


def reference_records(source: IO[str]) -> Iterator[str]:
    """Use the installed helper if executable, or decode in Python.

    Only opened files take this path. A caller-supplied input could wait
    indefinitely for more data, so those always read in the calling thread.
    No process is started until the first decoded line is requested.
    """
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
        yield from _pipe_records(source, process)


def _pipe_records(source: IO[str], process: subprocess.Popen[bytes]) -> Iterator[str]:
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
                while not stop.is_set() and (block := source.read(_INPUT_BLOCK)):
                    stdin.write(block.encode("ascii"))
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
        while line := stdout.readline(_LINE_LIMIT + 1):
            if len(line) > _LINE_LIMIT:
                raise ValueError("overlong RNXCMP output line")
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
