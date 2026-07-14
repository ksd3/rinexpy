"""Station zenith delays, gradients and water vapour from SINEX_TRO.

See IGS SINEX_TRO version 2.00, Table 1 and Appendix I, sections 9 and 13.
Legacy CODE files use the 0.01 convention and express delays in millimetres.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import xarray as xr

from ._common import fortran_float
from ._io import opener
from ._types import FileLike
from .sinex import _epoch

_PARAMETERS = {
    "TROTOT": "ztd",
    "TROWET": "zwd",
    "TRODRY": "zhd",
    "TGNTOT": "gradient_north",
    "TGETOT": "gradient_east",
    "TGNWET": "wet_gradient_north",
    "TGEWET": "wet_gradient_east",
    "TGNDRY": "dry_gradient_north",
    "TGEDRY": "dry_gradient_east",
    "IWV": "iwv",
}


def _columns(
    names: list[str], scales: list[float], legacy: bool
) -> dict[str, tuple[int, float, str]]:
    """Name each STDDEV after the parameter immediately preceding it."""
    if not legacy and len(scales) != len(names):
        raise ValueError("missing or inconsistent TROPO PARAMETER UNITS")
    result = {}
    previous = ""
    for i, code in enumerate(names):
        sigma = code == "STDDEV"
        if sigma:
            code = previous
            previous = ""
        else:
            previous = code
        if code not in _PARAMETERS:
            continue
        key = _PARAMETERS[code] + ("_sigma" if sigma else "")
        if key in result:
            raise ValueError(f"duplicate SINEX_TRO field {key}")
        # In 2.00 each field (even a standard deviation) has its own
        # scale multiplier. Convert the stored values back to base units.
        scale = (1.0 if code == "IWV" else 1000.0) if legacy else scales[i]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"invalid scale for SINEX_TRO field {key}")
        result[key] = (i, scale, "kg m-2" if code == "IWV" else "m")
    if not result:
        raise ValueError("no supported fields in SINEX_TRO solution")
    return result


def load_tro(
    fn: FileLike,
    *,
    stations: str | Iterable[str] | None = None,
) -> xr.Dataset:
    """Read the zenith solution from a SINEX_TRO 2.x or CODE 0.01 file.

    Parameters
    ----------
    fn:
        Product path, optionally compressed, or open text stream.
    stations:
        Optional site identifier or iterable. Four-character codes also
        select matching nine-character stations without merging them.

    Returns
    -------
    xarray.Dataset
        Variables on ``(time, station)`` include total, hydrostatic and
        wet zenith delays (``ztd``, ``zhd``, ``zwd``) and horizontal gradients
        in metres when provided. Integrated water vapour (``iwv``) is in
        kg per square metre. A ``_sigma`` suffix denotes a reported standard
        deviation. Missing records and unscaled -999 fields are NaN.
        The original time system is retained if declared. Meteorological
        and individual slant path fields are skipped.

    Raises
    ------
    ValueError
        For unknown formats, inconsistent fields, duplicate station
        epochs or an incomplete solution block.
    """
    selected = None
    if stations is not None:
        selected = {s.upper() for s in ([stations] if isinstance(stations, str) else stations)}
    names: list[str] = []
    scales: list[float] = []
    epochs: dict[str, np.datetime64] = {}
    # Keep records sparse until the exact station and time axes are known.
    records: dict[tuple[np.datetime64, str], list[float]] = {}
    block = ""
    finished = False
    columns: dict[str, tuple[int, float, str]] = {}
    with opener(fn) as stream:
        header = stream.readline().split()
        if len(header) < 3 or header[0] != "%=TRO" or not header[1].startswith(("2.", "0.01")):
            raise ValueError("expected SINEX_TRO 2.x or CODE 0.01")
        legacy = header[1] == "0.01"
        attrs = {"rinextype": "tro", "version": header[1], "agency": header[2]}
        if isinstance(fn, (str, Path)):
            attrs["filename"] = Path(fn).name
        for number, line in enumerate(stream, 2):
            if line.startswith("+"):
                block = line[1:].strip()
            elif line.startswith("-"):
                if block == "TROP/SOLUTION" and line.strip() == "-TROP/SOLUTION":
                    finished = True
                    break
                block = ""
            elif block == "TROP/DESCRIPTION" and line.startswith(" "):
                field = line.strip()
                if field.startswith("TROPO PARAMETER NAMES"):
                    names.extend(field.split()[3:])
                elif field.startswith("TROPO PARAMETER UNITS"):
                    scales.extend(map(fortran_float, field.split()[3:]))
                elif field.startswith("SOLUTION_FIELDS_") and legacy:
                    names.extend(field.split()[1:])
                elif field.startswith("TIME SYSTEM "):
                    attrs["time_system"] = field.split()[-1]
            elif block == "TROP/SOLUTION":
                if line.startswith("*SITE") and legacy and not names:
                    names = line.split()[2:]
                if not line.startswith(" ") or not line.strip():
                    continue
                if not columns:
                    columns = _columns(names, scales, legacy)
                fields = line.split()
                site = fields[0].upper()
                if selected is not None and site not in selected and site[:4] not in selected:
                    continue
                if len(fields) != len(names) + 2:
                    raise ValueError(f"inconsistent SINEX_TRO fields on line {number}")
                timestamp = fields[1]
                if timestamp not in epochs:
                    epochs[timestamp] = _epoch(timestamp)
                key = (epochs[timestamp], site)
                if key in records or np.isnat(key[0]):
                    raise ValueError(f"duplicate or invalid SINEX_TRO epoch on line {number}")
                records[key] = [fortran_float(fields[i + 2]) for i, _, _ in columns.values()]
    if not finished:
        raise ValueError("missing or incomplete TROP/SOLUTION block")
    if not columns:
        columns = _columns(names, scales, legacy)
    times = sorted({key[0] for key in records})
    sites = sorted({key[1] for key in records})
    ti = {t: i for i, t in enumerate(times)}
    si = {s: i for i, s in enumerate(sites)}
    table = np.full((len(times), len(sites), len(columns)), np.nan)
    for (epoch, site), values in records.items():
        table[ti[epoch], si[site]] = values
    table[table == -999] = np.nan
    table /= np.array([scale for _, scale, _ in columns.values()])
    variables = {
        key: (("time", "station"), table[:, :, j], {"units": units})
        for j, (key, (_, _, units)) in enumerate(columns.items())
    }
    coords = {
        "time": np.asarray(times, dtype="datetime64[ns]"),
        "station": np.asarray(sites, dtype=str),
    }
    return xr.Dataset(variables, coords=coords, attrs=attrs)


__all__ = ["load_tro"]
