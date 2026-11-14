"""Select RINEX 3 and 4 measurement rows from one bounded ASCII block."""

from __future__ import annotations

import numpy as np

_Group = tuple[list[str], np.ndarray | bytes, np.ndarray | bytes]


def _records(
    block: bytes, epochs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map selected epochs to row starts and ends, stopping at intervening markers."""
    # A time selection or streaming chunk may cover only part of this block.
    begin = int(epochs[0, 1])
    last = block.find(b"\n>", int(epochs[-1, 1]) - 1)
    stop = len(block) if last < 0 else last + 1
    data = np.frombuffer(block, dtype=np.uint8, count=stop - begin, offset=begin)
    if not data.size:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, empty, np.flatnonzero(epochs[:, 2])
    ends = np.flatnonzero(data == ord("\n"))
    if data[-1] != ord("\n"):
        ends = np.append(ends, data.size)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    boundaries = np.append(np.flatnonzero(data[starts] == ord(">")), len(starts))
    first = np.searchsorted(ends, epochs[:, 1] - begin)
    available = boundaries[np.searchsorted(boundaries, first)] - first
    counts = np.minimum(epochs[:, 2], available)
    truncated = np.flatnonzero(counts != epochs[:, 2])

    # Expand each (first row, count) into its consecutive row numbers.
    cumulative = np.cumsum(counts)
    rows = np.arange(cumulative[-1]) + np.repeat(first + counts - cumulative, counts)
    times = np.repeat(epochs[:, 0], counts)
    return starts[rows] + begin, ends[rows] + begin, times, truncated


def _fields(padded: bytes, starts: np.ndarray, ends: np.ndarray, indices: list[int]) -> np.ndarray:
    """Gather selected fields and blank out any bytes past the actual row ends."""
    contiguous = indices[-1] - indices[0] + 1 == len(indices)
    if contiguous:
        offsets = starts + indices[0] * 16
        width = len(indices) * 16
        lengths = ends - offsets
    else:
        # The distance from first to last requested signal may greatly
        # exceed the output size. Gather the individual cells directly.
        offsets = starts[:, None] + np.asarray(indices) * 16
        width = 16
        lengths = (ends[:, None] - offsets).ravel()
    # Every possible starting byte has a window. Advanced indexing copies
    # just the requested windows, so writing the padding is independent.
    windows = np.ndarray(len(padded) - width + 1, f"V{width}", padded, strides=(1,))
    fields = windows[offsets].view(np.uint8).reshape(-1, width)
    np.maximum(lengths, 0, out=lengths)
    for cut in np.unique(lengths[lengths < width]):
        fields[lengths == cut, cut:] = ord(" ")
    return fields


def pack_obs3_rows(
    block: bytes, epochs: np.ndarray, layouts: list[tuple[str, list[int]]]
) -> tuple[list[_Group], np.ndarray]:
    """Return labels, (epoch, local satellite) positions and packed cells per system."""
    starts, ends, times, truncated = _records(block, epochs)
    data = np.frombuffer(block, dtype=np.uint8)
    systems = data[starts]
    # Match readline(), which includes the newline when present.
    systems[np.minimum(ends + 1, len(block)) - starts < 3] = 0
    max_columns = max((idx[-1] + 1 for _, idx in layouts if idx), default=0)
    padded = block + b" " * (max_columns * 16)
    groups: list[_Group] = []
    for system, indices in layouts:
        rows = np.flatnonzero(systems == ord(system))
        if not rows.size:
            groups.append(([], b"", b""))
            continue
        offsets = starts[rows]
        codes = (data[offsets + 1].astype(np.uint16) << 8) | data[offsets + 2]
        if indices:
            unique, inverse = np.unique(codes, return_inverse=True)
        else:
            unique = np.unique(codes)
        labels = [
            system + (chr(key >> 8) + chr(key & 255)).replace(" ", "0") for key in unique.tolist()
        ]
        if not indices:
            groups.append((labels, b"", b""))
            continue
        positions = np.empty((len(rows), 2), dtype=np.int64)
        positions[:, 0] = times[rows]
        positions[:, 1] = inverse
        fields = _fields(padded, offsets + 3, ends[rows], indices)
        groups.append((labels, positions, fields))
    return groups, truncated
