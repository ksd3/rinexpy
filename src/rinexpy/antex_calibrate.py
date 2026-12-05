"""Antenna PCV calibration tool: generate ANTEX entries from residuals.

Given a calibration session's post-fit residuals tagged by satellite
elevation and azimuth, this module fits a 2-D phase-center-variation
(PCV) table on the standard ANTEX grid and writes out a valid ``.atx``
record that round-trips through :func:`rinexpy.antex.load_antex`.

Each valid observation contributes to an azimuth and zenith cell with
sides ``dazi_deg`` and ``dzen_deg``. The cell value is the mean of its
residuals in millimetres.
Empty cells fall back to the corresponding NOAZI (azimuth-averaged)
value at the same zenith. NOAZI itself is the mean residual per zenith
bin across all azimuths.

For multi-day calibration sessions, callers should pre-process
residuals to remove session-wide trends (clock, troposphere) before
passing them in - PCV is the *systematic* mis-modelling that remains
after a clean float / fixed solution. Per-day stacking and outlier
rejection are also expected to be done upstream.

The output is one ANTEX entry per call:

    {
        "type": str, "serial": str,
        "valid_from": datetime, "valid_until": datetime,
        "frequencies": {"G01": {"noazi": ndarray, "pcv": ndarray, ...}},
        "azimuth_deg": ndarray, "zenith_deg": ndarray,
        "dazi_deg": float,
    }

Pass that entry (wrapped in a list) to :func:`write_antex` to produce
an ``.atx`` file that the existing reader can consume.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np


def calibrate_pcv(
    residuals_m: np.ndarray,
    elevation_rad: np.ndarray,
    azimuth_rad: np.ndarray,
    *,
    antenna_type: str,
    serial: str = "",
    frequency: str = "G01",
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    dazi_deg: float = 5.0,
    dzen_deg: float = 5.0,
    zen_max_deg: float = 90.0,
) -> dict[str, Any]:
    """Fit a 2-D PCV table from observed residuals.

    Parameters
    ----------
    residuals_m:
        ``(n,)`` post-fit residuals in metres.
    elevation_rad:
        ``(n,)`` satellite elevations in radians.
    azimuth_rad:
        ``(n,)`` satellite azimuths in radians (clockwise from North,
        0..2π).
    antenna_type:
        Antenna model name (max 20 chars).
    serial:
        Antenna serial number (max 20 chars).
    frequency:
        Frequency identifier (e.g. ``"G01"`` for GPS L1).
    valid_from, valid_until:
        Validity window for the ANTEX entry. Defaults to "now" and
        "open-ended".
    dazi_deg, dzen_deg:
        Azimuth and zenith bin sizes (default 5 deg).
    zen_max_deg:
        Maximum zenith angle to fit (default 90 deg). Points outside
        the fitted range and non-finite inputs are excluded. Bin sizes
        must divide the full grid and be representable in 0.1 degrees.

    Returns
    -------
    dict
        ANTEX-shaped entry ready for :func:`write_antex`. The returned
        frequency also holds ``sample_count``, one count per fitted cell
        (without repeated grid endpoints). Counts are not stored in ANTEX.
    """
    r = np.asarray(residuals_m, dtype=float)
    elev = np.asarray(elevation_rad, dtype=float)
    azi = np.asarray(azimuth_rad, dtype=float)
    if r.shape != elev.shape or r.shape != azi.shape or r.ndim != 1:
        raise ValueError("residuals_m, elevation_rad, azimuth_rad must be matched 1-D arrays")

    if not 0 < zen_max_deg <= 90:
        raise ValueError("zen_max_deg must be between 0 and 90 degrees")
    for step, extent in ((dazi_deg, 360.0), (dzen_deg, zen_max_deg)):
        if not 0.1 <= step <= extent or step != round(step, 1):
            raise ValueError("ANTEX bin widths must be positive in steps of 0.1 degrees")
        if abs(extent / step - round(extent / step)) > 1e-9:
            raise ValueError("ANTEX bin widths must divide their angle range")

    zen_deg = 90.0 - np.rad2deg(elev)
    valid = np.isfinite(r) & np.isfinite(azi) & (zen_deg >= 0) & (zen_deg <= zen_max_deg)
    azi_deg = np.rad2deg(azi[valid]) % 360.0
    n_az = round(360.0 / dazi_deg)
    n_zen = round(zen_max_deg / dzen_deg)
    azimuth_axis = np.linspace(0.0, 360.0, n_az + 1)
    zenith_axis = np.linspace(0.0, zen_max_deg, n_zen + 1)

    # Flatten each pair of cell indices once. The maximum zenith angle
    # belongs to the last fitted interval. Azimuth wraps to the first.
    azi_bin = (azi_deg / dazi_deg).astype(np.intp) % n_az
    zen_bin = np.minimum((zen_deg[valid] / dzen_deg).astype(np.intp), n_zen - 1)
    cells = azi_bin * n_zen + zen_bin
    size = n_az * n_zen
    sums = np.bincount(cells, weights=r[valid] * 1000.0, minlength=size).reshape(n_az, n_zen)
    counts = np.bincount(cells, minlength=size).reshape(n_az, n_zen)

    # Empty cells inherit the sample-weighted azimuth mean. The last
    # azimuth and zenith rows are interpolation endpoints only.
    noazi_mm = np.empty(n_zen + 1)
    noazi_mm[:-1] = sums.sum(axis=0) / np.maximum(counts.sum(axis=0), 1)
    noazi_mm[-1] = noazi_mm[-2]
    pcv_mm = np.broadcast_to(noazi_mm, (n_az + 1, n_zen + 1)).copy()
    np.divide(sums, counts, out=pcv_mm[:-1, :-1], where=counts > 0)
    pcv_mm[:, -1] = pcv_mm[:, -2]
    pcv_mm[-1, :] = pcv_mm[0, :]

    if valid_from is None:
        valid_from = datetime.now(UTC).replace(microsecond=0, tzinfo=None)
    return {
        "type": antenna_type[:20],
        "serial": serial[:20],
        "valid_from": valid_from,
        "valid_until": valid_until,
        "frequencies": {
            frequency: {
                "north": 0.0,
                "east": 0.0,
                "up": 0.0,
                "noazi": noazi_mm,
                "pcv": pcv_mm,
                "sample_count": counts,
                "azimuth_deg": azimuth_axis,
                "zenith_deg": zenith_axis,
            },
        },
        "azimuth_deg": azimuth_axis,
        "zenith_deg": zenith_axis,
        "dazi_deg": dazi_deg,
    }


def _fmt_header_line(content: str, label: str) -> str:
    if (
        not isinstance(content, str)
        or len(content) > 60
        or not content.isprintable()
        or not content.isascii()
    ):
        raise ValueError(f"invalid ANTEX {label} header content")
    return f"{content:<60}{label:<20}\n"


def _grid(values: Any, name: str) -> tuple[np.ndarray, float]:
    """Validate an ANTEX 1.4 axis with positions representable in F6.1."""
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all():
        raise ValueError(f"expected a finite {name} grid")
    step = round(float(axis[1] - axis[0]), 1)
    if (
        step <= 0
        or not np.allclose(axis, axis.round(1), rtol=0, atol=1e-9)
        or not np.allclose(np.diff(axis), step, rtol=0, atol=1e-9)
        or (
            name == "zenith"
            and (axis[0] < 0 or axis[-1] > 180 or round(10 * axis[0]) % round(10 * step))
        )
        or (name == "azimuth" and (axis[0] != 0 or axis[-1] != 360))
    ):
        raise ValueError(f"invalid ANTEX {name} grid")
    return axis, step


def _fmt_pcv_row(prefix: str, values: np.ndarray) -> str:
    body = "".join(f"{v:8.2f}" for v in values)
    if len(body) != values.size * 8:
        raise ValueError("ANTEX phase variation exceeds F8.2")
    return f"{prefix:<8}{body}\n"


def _entry_lines(entry: dict[str, Any]) -> Iterator[str]:
    """Emit one antenna block, with a common grid for all frequencies."""
    identity = ""
    for key, width in (("type", 20), ("serial", 20), ("svn", 10), ("cospar", 10)):
        value = entry.get(key, "")
        if not isinstance(value, str) or len(value) > width:
            raise ValueError(f"invalid ANTEX {key} field")
        identity += value.ljust(width)
    bands = entry["frequencies"]
    if not bands:
        raise ValueError("no ANTEX frequencies")
    first = next(iter(bands.values()))
    z, dzen = _grid(first.get("zenith_deg", entry.get("zenith_deg")), "zenith")
    if "pcv" in first:
        azi, dazi = _grid(first.get("azimuth_deg", entry.get("azimuth_deg")), "azimuth")
    else:
        azi, dazi = np.empty(0), 0.0
    if "dazi_deg" in entry and entry["dazi_deg"] != dazi:
        raise ValueError("ANTEX DAZI differs from the azimuth grid")

    yield _fmt_header_line("", "START OF ANTENNA")
    yield _fmt_header_line(identity, "TYPE / SERIAL NO")
    yield _fmt_header_line(entry.get("calibration_info", ""), "METH / BY / # / DATE")
    yield _fmt_header_line(f"  {dazi:6.1f}", "DAZI")
    yield _fmt_header_line(f"  {z[0]:6.1f}{z[-1]:6.1f}{dzen:6.1f}", "ZEN1 / ZEN2 / DZEN")
    yield _fmt_header_line(f"{len(bands):6d}", "# OF FREQUENCIES")
    for field, label in (("valid_from", "VALID FROM"), ("valid_until", "VALID UNTIL")):
        when = entry.get(field)
        if isinstance(when, datetime):
            extra_ns = entry.get(field + "_extra_ns", 0)
            if extra_ns not in range(0, 1000, 100):
                raise ValueError("ANTEX sub-microsecond time must be a multiple of 100 ns")
            yield _fmt_header_line(
                f"{when.year:6d}{when.month:6d}{when.day:6d}"
                f"{when.hour:6d}{when.minute:6d}"
                f"{when.second + when.microsecond * 1e-6 + extra_ns * 1e-9:13.7f}",
                label,
            )
    if code := entry.get("sinex_code"):
        if not isinstance(code, str) or len(code) > 10:
            raise ValueError("invalid ANTEX SINEX CODE")
        yield _fmt_header_line(code, "SINEX CODE")
    for freq_id, freq in bands.items():
        if len(freq_id) != 3 or not freq_id[0].isalpha() or not freq_id[1:].isdigit():
            raise ValueError("invalid ANTEX frequency identifier")
        if (
            not np.array_equal(freq.get("zenith_deg", entry.get("zenith_deg")), z)
            or not np.array_equal(freq.get("azimuth_deg", entry.get("azimuth_deg", azi)), azi)
            or ("pcv" in freq) != (dazi > 0)
        ):
            raise ValueError("each ANTEX frequency must share the antenna grid")
        yield _fmt_header_line(f"   {freq_id}", "START OF FREQUENCY")
        offsets = np.array([freq.get(axis, 0.0) for axis in ("north", "east", "up")], dtype=float)
        text = "".join(f"{v:10.2f}" for v in offsets)
        if len(text) != 30 or not np.isfinite(offsets).all():
            raise ValueError("ANTEX phase center offset outside F10.2")
        yield _fmt_header_line(text, "NORTH / EAST / UP")
        noazi = np.asarray(freq.get("noazi"), dtype=float)
        if noazi.shape != z.shape or not np.isfinite(noazi).all():
            raise ValueError("invalid ANTEX NOAZI pattern")
        yield _fmt_pcv_row("   NOAZI", noazi)
        if dazi:
            pcv = np.asarray(freq["pcv"], dtype=float)
            if pcv.shape != (azi.size, z.size) or not np.isfinite(pcv).all():
                raise ValueError("invalid ANTEX azimuth-dependent pattern")
            for angle, row in zip(azi, pcv, strict=True):
                yield _fmt_pcv_row(f"{angle:8.1f}", row)
        yield _fmt_header_line(f"   {freq_id}", "END OF FREQUENCY")
    yield _fmt_header_line("", "END OF ANTENNA")


def write_antex(entries: list[dict[str, Any]], path: str | Path) -> None:
    """Write calibrated or loaded antenna entries to an ANTEX 1.4 file.

    Accepts :func:`calibrate_pcv` and :func:`rinexpy.antex.load_antex`
    entries, including satellite patterns with only NOAZI values.
    All frequencies of one antenna must have the same angular grids.
    The optional satellite identifiers, validity epochs and calibration
    information (including SINEX CODE) are retained. A common PCV
    reference applies to the file, with no relative-to-absolute conversion.
    Angles are written to 0.1 degrees and offsets and variations to 0.01 mm.
    Comments and optional RMS blocks are omitted. The destination is
    replaced only after successful formatting of every antenna.
    """
    path = Path(path)
    reference = entries[0].get("pcv_reference", "A") if entries else "A"
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="ascii", newline="\n", dir=path.parent, delete=False
        ) as f:
            tmp = Path(f.name)
            f.write(_fmt_header_line("     1.4            M", "ANTEX VERSION / SYST"))
            f.write(_fmt_header_line(reference, "PCV TYPE / REFANT"))
            f.write(_fmt_header_line("", "END OF HEADER"))
            for entry in entries:
                if entry.get("pcv_reference", "A") != reference:
                    raise ValueError("cannot mix ANTEX phase center references")
                f.writelines(_entry_lines(entry))
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


__all__ = ["calibrate_pcv", "write_antex"]
