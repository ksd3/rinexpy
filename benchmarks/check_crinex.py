"""Audit numerical and public observation readers against GSI CRX2RNX.

    uv run python benchmarks/check_crinex.py --decoder /path/to/CRX2RNX tests/data/*.crx
    RINEXPY_USE_NATIVE=0 uv run python benchmarks/check_crinex.py --decoder /path/to/CRX2RNX *.crx.gz

Use RNXCMP 4.2.0 from https://terras.gsi.go.jp/ja/crx2rnx.html as the
independent text reference. Install ncompress for LZW inputs. Files are
checked one at a time and temporary expanded copies are discarded. As well
as comparing text, this checks the internal binary row layout independently
of the user-facing reader, including trailing flags next to missing values.
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import subprocess
from collections import Counter
from io import StringIO
from pathlib import Path
from string import ascii_uppercase
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

import rinexpy as rp
from rinexpy.crinex import _CompactRows, _iter_crinex, crx2rnx


def _raw(path: Path) -> bytes:
    data = path.read_bytes()
    if data.startswith(b"\x1f\x8b"):
        return gzip.decompress(data)
    if data.startswith(b"BZh"):
        return bz2.decompress(data)
    if data.startswith(b"\x1f\x9d"):
        import ncompress

        return ncompress.decompress(data)
    return data


def _cells(raw: bytearray, binary: bytearray) -> Counter[str]:
    """Compare the three fields of every slot, ignoring the public signal selection."""
    text = np.frombuffer(raw, dtype="S14,u1,u1")
    values = np.frombuffer(binary, dtype=np.float64).reshape(-1, 3)
    assert len(values) == len(text)
    numeric = text["f0"].copy()
    numeric[numeric == b" " * 14] = b"nan"
    decoded = numeric.astype(np.float64)
    np.testing.assert_array_equal(values[:, 0], decoded)
    counts = Counter(slots=len(text), values=int(np.isfinite(decoded).sum()))
    for i, name in enumerate(("LLI", "SSI"), 1):
        digit = text[f"f{i}"].astype(np.float64)
        assert np.all((digit == 32) | ((digit >= 48) & (digit <= 57)))
        digit[digit == 32] = np.nan
        digit -= 48
        np.testing.assert_array_equal(values[:, i], digit, err_msg=name)
        counts[name] = int(np.isfinite(digit).sum())
    return counts


def compare_rows(compact: str, reference: str) -> Counter[str]:
    """Consume a trusted RINEX stream in parallel with internal numeric rows."""
    expected = StringIO(reference)
    source = StringIO(compact)
    pending = _CompactRows(source)
    pending.systems = ascii_uppercase
    pending.indicators = True
    widths: dict[str, int] = {}
    raw, binary = bytearray(), bytearray()
    counts: Counter[str] = Counter()
    header = True
    records = 0
    for line in _iter_crinex(source, compact=pending):
        assert line == expected.readline(), line
        if header or records:
            if line[60:].startswith("SYS / # / OBS TYPES") and line[0] != " ":
                widths[line[0]] = int(line[3:6])
            if line[60:].startswith("# / TYPES OF OBSERV") and line[:6].strip():
                widths[""] = int(line[:6])
            if not header:
                records -= 1
                counts["event_records"] += 1
            elif line[60:].startswith("END OF HEADER"):
                header = False
            continue
        legacy = "" in widths
        count = int(line[29:32] if legacy else line[32:35])
        if not pending.pending:
            counts["events"] += 1
            records = count
            continue
        counts["epochs"] += 1
        sats, rows = pending.read()
        assert len(sats) == len(rows) == count
        if legacy:
            ids = line[32:68]
            for _ in range(12, count, 12):
                ids += expected.readline()[32:68]
        for i, (sv, row) in enumerate(zip(sats, rows, strict=True)):
            width = widths["" if legacy else sv[0]]
            if legacy:
                label = ids[i * 3 : i * 3 + 3]
                assert sv == (label[0].strip() or "G") + label[1:].strip().zfill(2)
                fields = "".join(
                    expected.readline().rstrip("\n").ljust(80) for _ in range(0, width, 5)
                )[: 16 * width]
            else:
                data = expected.readline().rstrip("\n")
                assert data[:3].replace(" ", "0") == sv
                fields = data[3:].ljust(16 * width)
            assert len(fields) == 16 * width
            assert len(row) == 24 * width
            raw.extend(fields.encode("ascii"))
            binary.extend(row)
        counts["rows"] += count
        if len(raw) >= 4 << 20:
            counts.update(_cells(raw, binary))
            raw.clear()
            binary.clear()
    assert not expected.readline() and not records and not header
    counts.update(_cells(raw, binary))
    return counts


def check(path: Path, decoder: Path, folder: Path) -> Counter[str]:
    """Verify one product as compact data, plain text, gzip and an in-memory stream."""
    raw = _raw(path)
    compact = raw.decode("ascii")
    result = subprocess.run([str(decoder)], input=raw, capture_output=True, check=True, cwd=folder)
    reference = result.stdout.decode("ascii")
    assert crx2rnx(compact) == reference, f"text expansion differs from {decoder}"
    counts = compare_rows(compact, reference)
    counts["decoded_bytes"] = len(reference)
    plain = folder / "reference.rnx"
    compressed = folder / "reference.rnx.gz"
    plain.write_bytes(result.stdout)
    compressed.write_bytes(gzip.compress(result.stdout, compresslevel=2))
    actual = rp.load(path, useindicators=True)
    np.testing.assert_array_equal(rp.gettime(path), actual.time.values)
    counts["fields"] = sum(int(np.isfinite(var.values).sum()) for var in actual.data_vars.values())
    actual.attrs.pop("filename", None)
    offsets = actual.attrs.pop("time_offset", None)
    for source in (plain, compressed, StringIO(reference)):
        other = rp.load(source, useindicators=True)
        other.attrs.pop("filename", None)
        np.testing.assert_equal(offsets, other.attrs.pop("time_offset", None))
        xr.testing.assert_identical(actual, other)
        np.testing.assert_array_equal(rp.gettime(source), actual.time.values)
        del other
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", required=True, type=Path, help="CRX2RNX executable")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("this audit needs Python assertions enabled")
    total: Counter[str] = Counter()
    with TemporaryDirectory() as tmp:
        for i, path in enumerate(args.files, 1):
            print(f"{i}/{len(args.files)} {path.name}", flush=True)
            counts = check(path, args.decoder.resolve(), Path(tmp))
            total.update(counts)
            print(dict(counts), flush=True)
    print("Total", dict(total))


if __name__ == "__main__":
    main()
