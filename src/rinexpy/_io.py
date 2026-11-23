"""Transparent file opener for RINEX-family files.

A single public entry point, :func:`opener`, returns a context manager that
yields a text stream for any supported input:

- plain ASCII RINEX (any extension);
- gzip (``.gz``) — including gzip-compressed CRINEX, optionally accelerated
  with ``isal>=1.9``;
- bzip2 (``.bz2``) — including bzip2-compressed CRINEX;
- zip (``.zip``) — yields the first member as a text stream;
- LZW (``.Z``) — requires the optional ``ncompress`` extra;
- Hatanaka CRINEX (``.crx`` and compressed variants), with optional
  accelerators from the ``native`` and ``hatanaka`` extras;
- in-memory ``StringIO`` / generic text streams (passed through).

Container signatures determine compression, even for renamed files. Plain
text, gzip, bzip2, ZIP and Compact RINEX stream through bounded buffers.
LZW requires the whole payload.
"""

from __future__ import annotations

import bz2
import gzip
import io
import logging
import zipfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import IO, cast

from ._types import FileLike
from ._version import first_nonblank_line, rinex_version

log = logging.getLogger(__name__)

try:
    from ncompress import decompress as _unlzw
except ImportError:
    _unlzw = None

# File-signature byte sequences. See https://en.wikipedia.org/wiki/List_of_file_signatures
_MAGIC_GZIP = b"\x1f\x8b"
_MAGIC_BZIP2 = b"\x42\x5a\x68"
_MAGIC_ZIP = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_MAGIC_LZW = b"\x1f\x9d"

# Files larger than this trigger an INFO log message at open time so the user
# notices when they're about to wait for a multi-hundred-MB read.
_LARGE_FILE_THRESHOLD_BYTES = 100_000_000


@cache
def _gzip_backend() -> tuple[type[gzip.GzipFile], tuple[type[Exception], ...]]:
    """Resolve the optional decoder only when a gzip signature is seen."""
    try:
        from isal import __version__ as isal_version

        # Versions before 1.9 retained stale compressed bytes on backward
        # seeks, including the rewind after probing the first RINEX line.
        if tuple(map(int, isal_version.split(".")[:3])) >= (1, 9, 0):
            from isal import igzip, igzip_lib

            return igzip.IGzipFile, (igzip_lib.IsalError,)
    except (ImportError, OSError, ValueError):
        pass
    return gzip.GzipFile, ()


@contextmanager
def _gzip_stream(raw: IO[bytes]) -> Iterator[IO[bytes]]:
    reader, decode_errors = _gzip_backend()
    try:
        with reader(fileobj=raw, mode="rb") as stream:
            yield cast(IO[bytes], stream)
    except decode_errors as exc:
        # ISA-L already reports checksum failures as BadGzipFile and
        # truncation as EOFError. Also classify its invalid deflate errors
        # without exposing the optional dependency's exception type.
        raise gzip.BadGzipFile(f"Invalid gzip payload: {exc}") from exc


def _compact_version(stream: IO[str]) -> float | None:
    """Peek at the Compact RINEX version, if present.

    The stream is rewound to position 0 on return, so this is non-destructive.
    """
    stream.seek(0)
    try:
        version, is_crinex = rinex_version(first_nonblank_line(stream))
    except ValueError:
        return None
    finally:
        stream.seek(0)
    return float(version) if is_crinex else None


def _decode_crinex(stream: IO[str], *, external: bool = False) -> IO[str]:
    """Decode a CRINEX text stream into a RINEX text stream.

    Prefer the in-tree native decoder. Use the optional ``hatanaka``
    executable only for files opened here, keeping caller-owned streams
    in this process.
    """
    from ._crinex_io import RecordStream
    from .crinex import _has_native_decoder, _iter_crinex

    decoder: Callable[[IO[str]], Iterator[str]] = _iter_crinex
    if external and not _has_native_decoder() and find_spec("hatanaka") is not None:
        from ._crinex_process import reference_records

        decoder = reference_records
    return cast(IO[str], RecordStream(stream, decoder))


@contextmanager
def opener(fn: FileLike, *, header: bool = False) -> Iterator[IO[str]]:
    """Yield a text stream for ``fn``, transparently decompressing as needed.

    Parameters
    ----------
    fn:
        Path or open text stream to read. Strings are expanded via
        :meth:`pathlib.Path.expanduser`. Caller-owned streams stay open.
        Non-seekable inputs allow a rewind to zero for format detection
        within the first 1024 characters, then read forward only.
    header:
        Read the original Compact RINEX header, including its two
        compression records. By default the reader reconstructs RINEX
        observation lines as they are requested.

    Yields
    ------
    IO[str]
        A text stream positioned at the start of the (decompressed) data.

    Raises
    ------
    FileNotFoundError
        If ``fn`` is a path that does not exist.
    ImportError
        If the file uses LZW compression and the optional extra is not installed.
    OSError
        If ``fn`` is of a type rinexpy does not know how to open.
    """
    if isinstance(fn, str):
        fn = Path(fn).expanduser()

    if not isinstance(fn, Path):
        with ExitStack() as stack:
            if not getattr(fn, "seekable", lambda: False)():
                from ._crinex_io import RecordStream, borrowed_records

                if not isinstance(fn, RecordStream):
                    wrapped = stack.enter_context(RecordStream(fn, borrowed_records))
                    fn = cast(IO[str], wrapped)
            if header:
                fn.seek(0)
            elif _compact_version(fn) is not None:
                fn = stack.enter_context(_decode_crinex(fn))
            yield fn
        return

    size = fn.stat().st_size
    if size > _LARGE_FILE_THRESHOLD_BYTES:
        log.info("opening %.1f MB %s", size / 1e6, fn.name)

    with ExitStack() as stack:
        raw = stack.enter_context(fn.open("rb"))
        magic = raw.peek(4)[:4]
        # Wrap the already-open file. In particular, never copy a whole
        # plain or zipped file to StringIO for a one-line header probe.
        binary: IO[bytes]
        if magic.startswith(_MAGIC_GZIP):
            binary = stack.enter_context(_gzip_stream(raw))
        elif magic.startswith(_MAGIC_BZIP2):
            binary = stack.enter_context(bz2.BZ2File(raw, mode="rb"))
        elif magic.startswith(_MAGIC_ZIP):
            archive = stack.enter_context(zipfile.ZipFile(raw))
            member = next((m for m in archive.infolist() if not m.is_dir()), None)
            if member is None:
                raise ValueError(f"no files in ZIP archive: {fn}")
            binary = stack.enter_context(archive.open(member))
        elif magic.startswith(_MAGIC_LZW):
            if _unlzw is None:
                raise ImportError("LZW input requires ncompress. Run uv sync --extra lzw.")
            binary = io.BytesIO(_unlzw(raw.read()))
        else:
            binary = raw

        stream = stack.enter_context(io.TextIOWrapper(binary, encoding="ascii", errors="ignore"))
        if not header and (version := _compact_version(stream)) is not None:
            # Older RNXCMP executables cannot restore the 3.1 picosecond
            # record. Keep those files in the in-tree decoder.
            yield stack.enter_context(_decode_crinex(stream, external=version in (1.0, 3.0)))
        else:
            yield stream


@contextmanager
def _index_stream(fn: FileLike) -> Iterator[IO[str]]:
    """Use the in-tree compact decoder for observation metadata scans.

    The executable would reconstruct all signals, including malformed
    measurements that a lazy reader must validate at compute time.
    """
    if isinstance(fn, (str, Path)):
        with opener(fn, header=True) as raw, opener(raw) as decoded:
            yield decoded
    else:
        with opener(fn) as decoded:
            yield decoded


@contextmanager
def probe_source(fn: FileLike, *, header: bool = False) -> Iterator[FileLike]:
    """Keep a one-way source alive across format detection and the actual read."""
    if isinstance(fn, (str, Path)) or getattr(fn, "seekable", lambda: False)():
        yield fn
    else:
        with opener(fn, header=header) as stream:
            yield stream


__all__ = ["opener"]
