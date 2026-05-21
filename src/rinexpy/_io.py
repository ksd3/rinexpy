"""Transparent file opener for RINEX-family files.

A single public entry point, :func:`opener`, returns a context manager that
yields a text stream for any supported input:

- plain ASCII RINEX (any extension);
- gzip (``.gz``) — including gzip-compressed CRINEX;
- bzip2 (``.bz2``) — including bzip2-compressed CRINEX;
- zip (``.zip``) — yields the first member as a text stream;
- LZW (``.Z``) — requires the optional ``ncompress`` extra;
- Hatanaka CRINEX (``.crx`` and any compressed variant) — requires the
  optional ``hatanaka`` extra;
- in-memory ``StringIO`` / generic text streams (passed through).

Container signatures determine compression, even for renamed files. Plain
text, gzip, bzip2 and ZIP stream through bounded buffers. The LZW and
CRINEX decoders require the whole payload.
"""

from __future__ import annotations

import bz2
import gzip
import io
import logging
import zipfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import IO

from ._types import FileLike
from ._version import first_nonblank_line, rinex_version

log = logging.getLogger(__name__)

# Optional extras — kept lazy so the package imports cleanly without them.
try:
    from hatanaka import crx2rnx as _crx2rnx
except ImportError:
    _crx2rnx = None  # type: ignore[assignment]

try:
    from ncompress import decompress as _unlzw
except ImportError:
    _unlzw = None  # type: ignore[assignment]

# File-signature byte sequences. See https://en.wikipedia.org/wiki/List_of_file_signatures
_MAGIC_GZIP = b"\x1f\x8b"
_MAGIC_BZIP2 = b"\x42\x5a\x68"
_MAGIC_ZIP = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_MAGIC_LZW = b"\x1f\x9d"

# Files larger than this trigger an INFO log message at open time so the user
# notices when they're about to wait for a multi-hundred-MB read.
_LARGE_FILE_THRESHOLD_BYTES = 100_000_000


def _is_crinex_stream(stream: IO[str]) -> bool:
    """Peek at ``stream`` and return whether it begins with a CRINEX header.

    The stream is rewound to position 0 on return, so this is non-destructive.
    """
    stream.seek(0)
    try:
        _, is_crinex = rinex_version(first_nonblank_line(stream))
    except ValueError:
        is_crinex = False
    stream.seek(0)
    return is_crinex


def _decode_crinex(stream: IO[str]) -> io.StringIO:
    """Decode a CRINEX text stream into a RINEX text stream.

    Prefers the in-tree decoder (:mod:`rinexpy.crinex`, backed by the
    ``rinexpy_native`` C++ kernels) which handles both CRINEX 1 and
    CRINEX 3 byte-for-byte against the upstream reference. Falls back
    to the legacy ``hatanaka`` Python package only when the in-tree
    path is unavailable.
    """
    raw = stream.read()
    # In-tree decoder first when the C++ kernels are available.
    try:
        from . import _native

        if _native.TextDiffState is not None and _native.CrinexChannel is not None:
            from .crinex import crx2rnx as _intree_crx2rnx

            return io.StringIO(_intree_crx2rnx(raw))
    except (ImportError, ValueError, NotImplementedError):
        pass
    if _crx2rnx is None:
        raise ImportError(
            "CRINEX (.crx) input needs the C++ extension: install with "
            "`uv sync --extra native`. (As a Python-only fallback, the "
            "legacy `[hatanaka]` extra still works.)"
        )
    return io.StringIO(_crx2rnx(raw))


@contextmanager
def opener(fn: FileLike, *, header: bool = False) -> Iterator[IO[str]]:
    """Yield a text stream for ``fn``, transparently decompressing as needed.

    Parameters
    ----------
    fn:
        Path or open text stream to read. Strings are expanded via
        :meth:`pathlib.Path.expanduser`.
    header:
        If True, the caller only intends to read the header. CRINEX files are
        therefore *not* run through ``hatanaka.crx2rnx``, since the header is
        unchanged by Hatanaka compression and the conversion is expensive.
        Default ``False``.

    Yields
    ------
    IO[str]
        A text stream positioned at the start of the (decompressed) data.

    Raises
    ------
    FileNotFoundError
        If ``fn`` is a path that does not exist.
    ImportError
        If the file uses LZW or CRINEX compression and the corresponding
        optional extra is not installed.
    OSError
        If ``fn`` is of a type rinexpy does not know how to open.
    """
    if isinstance(fn, str):
        fn = Path(fn).expanduser()

    if not isinstance(fn, Path):
        # Streams owned by the caller must stay open after this context.
        if getattr(fn, "seekable", lambda: False)():
            if header:
                fn.seek(0)
            elif _is_crinex_stream(fn):
                with _decode_crinex(fn) as decoded:
                    yield decoded
                return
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
            binary = stack.enter_context(gzip.GzipFile(fileobj=raw, mode="rb"))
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
        if not header and _is_crinex_stream(stream):
            yield stack.enter_context(_decode_crinex(stream))
        else:
            yield stream


__all__ = ["opener"]
