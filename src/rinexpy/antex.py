"""ANTEX (.atx) antenna phase center variation reader.

Reference: https://files.igs.org/pub/data/format/antex14.txt

Each ANTEX entry is bracketed by ``START OF ANTENNA`` / ``END OF ANTENNA``.
Within an antenna entry, one or more frequencies (``START OF FREQUENCY`` /
``END OF FREQUENCY``) carry phase-center offsets and a NOAZI / azimuth-
dependent PCV grid.

The output is a list of dicts (one per antenna) — ANTEX is too irregular
to make a single ``xarray.Dataset`` worthwhile.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _native
from ._common import fortran_float
from ._io import opener
from ._types import FileLike

if TYPE_CHECKING:
    import xarray as xr

log = logging.getLogger(__name__)


def load_antex(fn: FileLike, *, models: str | Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Read an ANTEX file into a list of antenna entries.

    Parameters
    ----------
    fn:
        Path or open text stream of an ``.atx`` file.
    models:
        Optional exact model name or iterable of names, including the
        radome when present. Trailing spaces are ignored. Other grids
        are skipped before decoding, preserving all dates and serial
        numbers for the selected models.

    Returns
    -------
    list[dict]
        One entry per antenna. Each dict has keys: ``type`` (model name),
        ``serial``, ``valid_from``, ``valid_until`` (or None), and
        ``frequencies``: a dict ``{freq_id: {north, east, up, noazi, pcv}}``
        where ``noazi`` is a 1-D ndarray of zenith-angle PCV values and
        ``pcv`` (when present) is a 2-D ``(azi, zen)`` ndarray.
        For satellite calibrations, ``serial`` is the transmitted PRN or
        slot identifier (e.g. G01). The optional ``svn`` (e.g. G063) and
        ``cospar`` (e.g. 2011-036A) strings identify the spacecraft across
        PRN changes. These keys are omitted when their fields are blank.
        Optional ``calibration_info`` preserves the METH / BY / # / DATE
        record. ``pcv_reference`` preserves a non-default PCV TYPE / REFANT
        header. Both are fixed-width strings with trailing blanks removed.
        The optional ``sinex_code`` identifies the calibration model.
        Validity epochs use Python datetimes. For writing ANTEX's seventh
        fractional digit, any sub-microsecond part is retained separately
        in ``valid_from_extra_ns`` or ``valid_until_extra_ns``.
    """
    wanted = None
    if models is not None:
        wanted = {model.rstrip() for model in ([models] if isinstance(models, str) else models)}
    entries: list[dict[str, Any]] = []
    with opener(fn) as f:
        # Some older writers put the azimuth step in the header. A
        # per-antenna value overrides this compatibility default.
        default_dazi = 0.0
        pcv_reference = ""
        for line in f:
            label = line[60:].strip()
            if label == "DAZI":
                try:
                    default_dazi = float(line[0:8])
                except ValueError:
                    default_dazi = 0.0
            elif label == "PCV TYPE / REFANT":
                pcv_reference = line[:60].rstrip()
            if "END OF HEADER" in line:
                break

        cur: dict[str, Any] | None = None
        cur_freq: str | None = None
        zen_axis: np.ndarray | None = None
        dazi = default_dazi

        for line in f:
            label = line[60:].strip()
            if label == "START OF ANTENNA":
                cur = {"frequencies": {}}
                if pcv_reference and pcv_reference != "A":
                    cur["pcv_reference"] = pcv_reference
                cur_freq = None
                zen_axis = None
                dazi = default_dazi
            elif label == "END OF ANTENNA":
                if cur is not None:
                    entries.append(cur)
                cur = None
            elif cur is None:
                continue
            elif label == "TYPE / SERIAL NO":
                cur["type"] = line[:20].strip()
                cur["serial"] = serial = line[20:40].strip()
                if wanted is not None and cur["type"] not in wanted:
                    cur = None
                elif len(serial) == 3 and serial[0].isalpha() and serial[1:].isdigit():
                    # ANTEX 1.4 satellite codes occupy the third and
                    # fourth fixed-width fields. Either can be absent.
                    if svn := line[40:50].strip():
                        cur["svn"] = svn
                    if cospar := line[50:60].strip():
                        cur["cospar"] = cospar
            elif label == "METH / BY / # / DATE":
                if info := line[:60].rstrip():
                    cur["calibration_info"] = info
            elif label in ("VALID FROM", "VALID UNTIL"):
                key = "valid_from" if label == "VALID FROM" else "valid_until"
                cur[key], extra_ns = _parse_atx_epoch(line)
                if extra_ns:
                    cur[key + "_extra_ns"] = extra_ns
            elif label == "SINEX CODE":
                if code := line[:10].strip():
                    cur["sinex_code"] = code
            elif label == "DAZI":
                dazi = float(line[:8])
                if not 0 <= dazi <= 360 or (
                    dazi and not math.isclose(360 / dazi, round(360 / dazi))
                ):
                    raise ValueError(f"invalid ANTEX azimuth step {dazi}")
            elif label == "ZEN1 / ZEN2 / DZEN":
                # Accept legacy writers that omitted the first two spaces.
                zen1, zen2, dzen = map(float, line[:20].split())
                if not 0.1 <= dzen <= 180 or not 0 <= zen1 <= zen2 <= 180:
                    raise ValueError("invalid ANTEX zenith grid")
                zen_axis = np.linspace(zen1, zen2, round((zen2 - zen1) / dzen) + 1)
            elif label == "# OF FREQUENCIES":
                pass  # ignored; we count by walking blocks
            elif label == "START OF FREQUENCY":
                cur_freq = line[3:6].strip()
                cur["frequencies"][cur_freq] = {"pcv_rows": []}
            elif label == "END OF FREQUENCY":
                f_entry = cur["frequencies"][cur_freq]
                if zen_axis is not None:
                    f_entry["zenith_deg"] = zen_axis.copy()
                if f_entry["pcv_rows"] and zen_axis is not None:
                    # Each numeric cell is exactly eight bytes, including
                    # negative fields with no intervening whitespace.
                    width = zen_axis.size
                    packed = np.asarray(f_entry["pcv_rows"], dtype=f"S{8 * width}")
                    f_entry["pcv"] = packed.view("S8").reshape(-1, width).astype(float)
                    # Build the azimuth axis from DAZI: rows are at
                    # 0, DAZI, 2*DAZI, ... 360 (the spec wraps; we keep
                    # both endpoints so callers can interp without modulo).
                    if dazi > 0:
                        n_az = round(360.0 / dazi) + 1
                        f_entry["azimuth_deg"] = np.linspace(0.0, 360.0, n_az)
                f_entry.pop("pcv_rows", None)
                cur_freq = None
            elif cur_freq is not None and label == "NORTH / EAST / UP":
                f_entry = cur["frequencies"][cur_freq]
                f_entry["north"] = fortran_float(line[0:10])
                f_entry["east"] = fortran_float(line[10:20])
                f_entry["up"] = fortran_float(line[20:30])
            elif cur_freq is not None:
                # Data line: detect NOAZI or numeric azimuth in cols 0-8.
                # ANTEX value rows can extend past col 60 (which holds
                # data, not a label), so we must NOT skip on label != ''.
                head = line[:8]
                if head.strip() == "NOAZI":
                    if zen_axis is None:
                        continue
                    n = zen_axis.size
                    vals = [fortran_float(line[8 + i * 8 : 16 + i * 8]) for i in range(n)]
                    cur["frequencies"][cur_freq]["noazi"] = np.array(vals)
                else:
                    try:
                        float(head)
                    except ValueError:
                        continue
                    if zen_axis is None:
                        continue
                    cur["frequencies"][cur_freq]["pcv_rows"].append(line[8:].replace("D", "E"))

    return entries


def _parse_atx_epoch(line: str) -> tuple[datetime | None, int]:
    """Return the ANTEX validity epoch and any extra nanoseconds."""
    try:
        second, _, fraction = line[30:43].strip().partition(".")
        epoch = datetime(
            int(line[0:6]),
            int(line[6:12]),
            int(line[12:18]),
            int(line[18:24]) if line[18:24].strip() else 0,
            int(line[24:30]) if line[24:30].strip() else 0,
            int(second or 0),
            int(fraction[:6].ljust(6, "0")),
        )
        return epoch, 100 * int(fraction[6:7] or 0)
    except ValueError:
        return None, 0


def _validity_epoch(entry: dict[str, Any], field: str) -> np.datetime64:
    """Restore the seventh fractional second digit of ANTEX F13.7."""
    base = np.datetime64(_naive_time(entry[field]))
    extra_ns = entry.get(field + "_extra_ns", 0)
    if extra_ns not in range(0, 1000, 100):
        raise ValueError("ANTEX sub-microsecond time must be a multiple of 100 ns")
    return base + np.timedelta64(int(extra_ns), "ns") if extra_ns else base


def find_antenna(
    entries: list[dict[str, Any]],
    type_code: str,
    *,
    serial: str | None = None,
    epoch: datetime | np.datetime64 | None = None,
    time_residual_ps: int = 0,
) -> dict[str, Any] | None:
    """Find an ANTEX entry by type code (and optionally serial / epoch).

    Parameters
    ----------
    entries:
        List returned by :func:`load_antex`.
    type_code:
        Antenna model name (left-justified to 20 chars in ANTEX).
    serial:
        Optional serial number; ``""`` matches the generic (non-IGS-cal)
        entry. ``None`` (the default) returns the first match by type.
    epoch:
        Select a calibration covering this time. A matching dated
        entry takes precedence over a generic undated calibration.
        Naive times are compared as supplied. Aware times are converted
        to UTC before comparison. No GNSS time-scale conversion is made.
        A NumPy datetime retains nanosecond precision.
    time_residual_ps:
        Additional picoseconds (0-999) after the supplied epoch, as in
        a RINEX 4 observation. Both calibration endpoints are inclusive.

    Returns
    -------
    dict | None
        The first matching entry, or ``None`` if no match.
    """
    if (
        isinstance(time_residual_ps, bool)
        or not isinstance(time_residual_ps, (int, np.integer))
        or not 0 <= time_residual_ps < 1000
        or (time_residual_ps and epoch is None)
    ):
        raise ValueError("time_residual_ps must be 0-999 with an epoch")
    candidates = [e for e in entries if e.get("type", "").rstrip() == type_code.rstrip()]
    if serial is not None:
        candidates = [e for e in candidates if e.get("serial", "").rstrip() == serial.rstrip()]
    if not candidates:
        return None
    if epoch is None:
        return candidates[0]
    target = epoch if isinstance(epoch, np.datetime64) else np.datetime64(_naive_time(epoch))
    if np.isnat(target):
        raise ValueError("antenna epoch cannot be NaT")
    undated = None
    for entry in candidates:
        start = entry.get("valid_from")
        end = entry.get("valid_until")
        if start is None and end is None:
            if undated is None:
                undated = entry
            continue
        if start is not None and target < _validity_epoch(entry, "valid_from"):
            continue
        if end is not None:
            stop = _validity_epoch(entry, "valid_until")
            if target > stop or (target == stop and time_residual_ps):
                continue
        return entry
    return undated


def _naive_time(value: datetime) -> datetime:
    if value.tzinfo is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def receiver_antenna(
    entries: list[dict[str, Any]],
    obs: xr.Dataset,
    *,
    epoch: datetime | np.datetime64 | None = None,
) -> dict[str, Any] | None:
    """Find the calibration matching a RINEX receiver antenna and radome.

    Parameters
    ----------
    entries:
        Calibrations returned by :func:`load_antex`.
    obs:
        RINEX observations with the ``ANT # / TYPE`` header retained in
        the ``antenna`` attribute. An exact serial match takes precedence
        over a generic calibration. The radome must also agree.
    epoch:
        Observation time for calibration selection. Defaults to the
        first sample with any picosecond remainder. A session spanning
        equipment or calibration changes should be split before applying
        the selected calibration.

    Returns
    -------
    dict | None
        Matching entry or ``None`` for a missing antenna or calibration.
    """
    header = obs.attrs.get("antenna", "")
    serial = header[:20].strip()
    model = header[20:40].strip()
    if not model:
        return None
    residual = 0
    if epoch is None and obs.sizes.get("time", 0):
        epoch = obs.time.values[0]
        if "time_residual_ps" in obs.coords:
            residual = obs.time_residual_ps.values[0]
    for tag in (serial, "") if serial else ("",):
        match = find_antenna(entries, model, serial=tag, epoch=epoch, time_residual_ps=residual)
        if match is not None:
            return match
    return None


def receiver_offset_enu(
    obs: xr.Dataset, antenna: dict[str, Any] | None = None, freq_id: str | None = None
) -> np.ndarray:
    """Return the offset from station marker to antenna in local ENU metres.

    Parameters
    ----------
    obs:
        RINEX observations with a surveyed ``ANTENNA: DELTA H/E/N``.
    antenna, freq_id:
        If both are provided, add the selected frequency's ANTEX
        phase centre offset. The antenna must be level and aligned to
        north. An example frequency identifier is ``"G01"`` for GPS L1.

    Returns
    -------
    ndarray
        East, north and up in metres from the station marker to the
        antenna reference point, or to its calibrated mean phase centre
        when a frequency is supplied. Directional variations are separate.

    Raises
    ------
    ValueError
        If the survey or requested calibration is missing or non-finite.
    """
    raw = obs.attrs.get("antenna_delta_hen")
    if isinstance(raw, str):
        # Adjacent negative values can fill both fixed-width fields.
        raw = [raw[i : i + 14] for i in (0, 14, 28)] if len(raw.rstrip()) == 42 else raw.split()
    try:
        hen = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid ANTENNA: DELTA H/E/N") from exc
    if hen.shape != (3,) or not np.isfinite(hen).all():
        raise ValueError("expected three finite ANTENNA: DELTA H/E/N values in metres")
    enu = hen[[1, 2, 0]]
    if (antenna is None) != (freq_id is None):
        raise ValueError("antenna and freq_id must be supplied together")
    if antenna is not None:
        freq = antenna.get("frequencies", {}).get(freq_id, {})
        pco = np.asarray([freq.get(key) for key in ("east", "north", "up")], dtype=float)
        if not np.isfinite(pco).all():
            raise ValueError(f"missing or invalid ANTEX offsets for {freq_id}")
        enu += pco * 1e-3
    return enu


def apply_antex_pcv(
    entry: dict[str, Any],
    freq_id: str,
    el_deg: float,
    *,
    az_deg: float | None = None,
) -> float:
    """Return the antenna PCV correction (m) for a (frequency, az, el).

    Parameters
    ----------
    entry:
        ANTEX antenna entry from :func:`load_antex` (or :func:`find_antenna`).
    freq_id:
        Frequency label (e.g. ``"G01"``, ``"G02"``).
    el_deg:
        Satellite elevation angle in degrees.
    az_deg:
        Optional satellite azimuth in degrees. If given AND the entry
        has an azimuth-dependent ``pcv`` grid, the 2-D grid is
        bilinearly interpolated. Wrap azimuth at 360 degrees and clamp
        each angle to the available axis range. Exact samples do not
        require valid neighbouring cells. Otherwise (or for entries
        without a ``DAZI`` step) use the azimuth-independent ``noazi`` row.

    Returns
    -------
    float
        PCV correction in meters. Returns ``0.0`` when the requested
        frequency is absent. Subtract this from the observed pseudorange
        / carrier-phase to remove the antenna effect:

        ::

            corrected = observation - apply_antex_pcv(ant, "G01", el, az_deg=az)
    """
    f_entry = entry.get("frequencies", {}).get(freq_id)
    if f_entry is None:
        return 0.0
    zen = 90.0 - el_deg
    if not math.isfinite(zen):
        return math.nan
    if zen < 0 or zen > 90:
        return 0.0

    # Azimuth-dependent path.
    if (
        az_deg is not None
        and math.isfinite(az_deg)
        and "pcv" in f_entry
        and "azimuth_deg" in f_entry
        and "zenith_deg" in f_entry
    ):
        az_axis = f_entry["azimuth_deg"]
        zen_axis = f_entry["zenith_deg"]
        grid = f_entry["pcv"]  # (n_az, n_zen)
        if grid.shape == (az_axis.size, zen_axis.size) and az_axis.size and zen_axis.size:
            val_mm = float(_bilinear(az_axis, zen_axis, grid, az_deg % 360.0, zen))
            return val_mm * 1e-3

    # NOAZI fallback.
    if "noazi" not in f_entry:
        return 0.0
    noazi = f_entry["noazi"]
    grid = f_entry["zenith_deg"] if "zenith_deg" in f_entry else np.linspace(0.0, 90.0, noazi.size)
    val_mm = float(np.interp(zen, grid, noazi))
    return val_mm * 1e-3


def _bracket(axis: np.ndarray, value: float) -> tuple[int, int, float]:
    """Use one cell at an exact node so a missing neighbour has no effect."""
    upper = min(int(axis.searchsorted(value)), axis.size - 1)
    if upper == 0 or value >= axis[upper]:
        return upper, upper, 0.0
    lower = upper - 1
    return lower, upper, (value - axis[lower]) / (axis[upper] - axis[lower])


def _bilinear(x_axis, y_axis, grid, x: float, y: float) -> float:
    """Bilinear interpolation on a possibly partial azimuth/zenith grid."""
    i, j, wx = _bracket(x_axis, x)
    k, m, wy = _bracket(y_axis, y)
    low = grid[i, k] * (1 - wy) + grid[i, m] * wy
    if i == j:
        return float(low)
    high = grid[j, k] * (1 - wy) + grid[j, m] * wy
    return float(low * (1 - wx) + high * wx)


def _weights(axis: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find bracketing grid points and linear weights, clamping at the limits."""
    upper = np.minimum(np.searchsorted(axis, points), axis.size - 1)
    lower = np.where((upper == 0) | (points >= axis[upper]), upper, upper - 1)
    start = axis[lower]
    weight = np.divide(
        points - start,
        axis[upper] - start,
        out=np.zeros_like(points, dtype=float),
        where=upper != lower,
    )
    return lower, upper, weight


_EMPTY_ROW = np.empty(0)
_EMPTY_GRID = np.empty((0, 0))


def _prepare_pcv(
    entry: dict[str, Any], freq_id: str
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Prepare a frequency table once for successive vectors of azimuth and elevation."""
    freq = entry.get("frequencies", {}).get(freq_id)
    if not freq:
        return lambda az, el: np.zeros_like(el, dtype=float)
    zen_axis = freq.get("zenith_deg")
    az_axis = freq.get("azimuth_deg")
    grid = freq.get("pcv")
    has_grid = (
        grid is not None
        and zen_axis is not None
        and az_axis is not None
        and az_axis.size
        and zen_axis.size
        and grid.shape == (az_axis.size, zen_axis.size)
    )
    row = freq.get("noazi")
    if row is not None and zen_axis is None:
        zen_axis = np.linspace(0.0, 90.0, row.size)
    native = _native.receiver_pcv
    if (
        native is not None
        and zen_axis is not None
        and zen_axis.size
        and (has_grid or row is not None)
        and (row is None or np.shape(row) == zen_axis.shape)
    ):
        if not has_grid:
            az_axis, grid = _EMPTY_ROW, _EMPTY_GRID
        if row is None:
            row = _EMPTY_ROW
        return lambda az, el: native(az, el, zen_axis, az_axis, grid, row)

    def evaluate(az: np.ndarray, el: np.ndarray) -> np.ndarray:
        result = np.zeros_like(el, dtype=float)
        zen = 90.0 - el
        visible = (zen >= 0) & (zen <= 90)
        result[~np.isfinite(el)] = np.nan
        if has_grid:
            use = visible & np.isfinite(az)
            a0, a1, wa = _weights(az_axis, az[use] % 360.0)
            z0, z1, wz = _weights(zen_axis, zen[use])
            low = grid[a0, z0] * (1.0 - wz) + grid[a0, z1] * wz
            high = grid[a1, z0] * (1.0 - wz) + grid[a1, z1] * wz
            result[use] = (low * (1.0 - wa) + high * wa) * 1e-3
            visible &= ~use
        if row is not None and visible.any():
            result[visible] = np.interp(zen[visible], zen_axis, row) * 1e-3
        return result

    return evaluate


def _pcv_array(entry: dict[str, Any], freq_id: str, az: np.ndarray, el: np.ndarray) -> np.ndarray:
    """Apply the same angular and missing-data conventions as apply_antex_pcv."""
    lookup = _prepare_pcv(entry, freq_id)
    if az.ndim == 1 and el.ndim == 1:
        return lookup(az, el)
    return lookup(az.reshape(-1), el.reshape(-1)).reshape(el.shape)


def pcv_corrections_for_observations(
    entry: dict[str, Any],
    freq_id: str,
    sv_ecef: np.ndarray,
    station_ecef: np.ndarray,
) -> np.ndarray:
    """Return receiver antenna phase variations at a fixed station.

    Parameters
    ----------
    entry:
        ANTEX antenna entry from :func:`find_antenna`.
    freq_id:
        Frequency label such as ``"G01"`` or ``"G02"``.
    sv_ecef:
        Satellite ECEF positions in metres with shape ``(..., 3)``.
        For example a full day can have shape ``(time, sv, 3)``.
    station_ecef:
        Fixed station ECEF coordinates in metres, shape ``(3,)``.

    Returns
    -------
    ndarray
        Metres to subtract from each observation, preserving all leading
        dimensions. A single satellite returns a one-element array.
        Below-horizon and unknown-frequency corrections are zero.
        Phase centre offsets are separate from these variations.
    """
    from .geodesy import azimuth_elevation

    sv = np.asarray(sv_ecef, dtype=float)
    station = np.asarray(station_ecef, dtype=float)
    if station.shape != (3,) or sv.shape[-1:] != (3,):
        raise ValueError("expected (..., 3) satellite and (3,) station ECEF coordinates")
    if sv.ndim == 1:
        sv = sv.reshape(1, 3)
    az, el = azimuth_elevation(station, sv)
    return _pcv_array(entry, freq_id, az, el)


__all__ = [
    "apply_antex_pcv",
    "find_antenna",
    "load_antex",
    "pcv_corrections_for_observations",
    "receiver_antenna",
    "receiver_offset_enu",
]
