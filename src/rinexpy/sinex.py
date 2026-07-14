"""Station coordinates and velocities from SINEX 2.x and IGS SSC products.

The coordinate estimates in a SINEX solution can serve as an independent
reference for a positioning experiment. Their reference frame, station
point and solution period must agree with the experiment. This reader
uses SITE/ID, SOLUTION/EPOCHS and SOLUTION/ESTIMATE, skipping the a priori
values and large covariance or normal-equation matrices.

Reference: IERS SINEX 2.02, sections 20 and 23.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from ._common import fortran_float
from ._io import opener
from ._types import FileLike

_Key = tuple[str, str, str]
_AXES = {"STAX": 0, "STAY": 1, "STAZ": 2, "VELX": 3, "VELY": 4, "VELZ": 5}
_NAT = np.datetime64("NaT", "ns")


def _epoch(value: str) -> np.datetime64:
    """Parse SINEX years with either two or four digits."""
    if value in ("00:000:00000", "0000:000:00000"):
        return _NAT
    fields = value.split(":")
    year, day, seconds = map(int, fields)
    if len(fields[0]) == 2:
        year += 2000 if year <= 50 else 1900
    elif len(fields[0]) != 4 or not 1678 <= year <= 2261:
        raise ValueError(f"invalid SINEX year {value!r}")
    if not 1 <= day <= 365 + calendar.isleap(year) or not 0 <= seconds <= 86400:
        raise ValueError(f"invalid SINEX time {value!r}")
    return np.datetime64(datetime(year, 1, 1) + timedelta(days=day - 1, seconds=seconds), "ns")


def _identity(line: str, offset: int = 1) -> _Key:
    return (
        line[offset : offset + 4].strip().upper(),
        line[offset + 5 : offset + 7].strip(),
        line[offset + 8 : offset + 12].strip(),
    )


def load_sinex(
    fn: FileLike,
    *,
    stations: str | Iterable[str] | None = None,
) -> xr.Dataset:
    """Read station estimates from a SINEX 2.x file, including .ssc products.

    Parameters
    ----------
    fn:
        Path or open text stream. Compression is detected by :func:`opener`.
    stations:
        Optional four-character station code or iterable of codes.

    Returns
    -------
    xarray.Dataset
        Each ``solution`` identifies a station, point and solution ID.
        Position, velocity and their reported marginal standard deviations
        use ECEF components x, y and z in metres and metres per year.
        ``time`` is the parameter reference epoch, while ``start`` and
        ``end`` describe the observations used in the solution. Absent
        values are NaN or NaT. No frame or time-scale conversion is applied.

    Raises
    ------
    ValueError
        For an unsupported header, an incomplete estimate block or
        conflicting estimates for one point and solution.
    """
    wanted = None
    if stations is not None:
        wanted = {s.upper() for s in ([stations] if isinstance(stations, str) else stations)}
    identifiers: dict[tuple[str, str], str] = {}
    spans: dict[_Key, tuple[np.datetime64, np.datetime64]] = {}
    estimates: dict[_Key, np.ndarray] = {}
    epochs: dict[_Key, np.datetime64] = {}
    block = ""
    complete = False
    with opener(fn) as f:
        header = f.readline().split()
        if len(header) < 3 or header[0] != "%=SNX" or not header[1].startswith("2."):
            raise ValueError("expected a SINEX 2.x coordinate product")
        for number, line in enumerate(f, 2):
            if line.startswith("+"):
                block = line[1:].strip().split(" ", 1)[0]
                continue
            if line.startswith("-"):
                if line.startswith("-SOLUTION/ESTIMATE") and block == "SOLUTION/ESTIMATE":
                    complete = True
                    # Standard SINEX ordering puts all relevant station
                    # metadata before the potentially huge matrix blocks.
                    break
                block = ""
                continue
            if not line.startswith(" ") or not line.strip():
                continue
            if block == "SITE/ID":
                site, point, _ = _identity(line)
                if wanted is None or site in wanted:
                    identifiers[site, point] = line[9:18].strip()
            elif block == "SOLUTION/EPOCHS":
                key = _identity(line)
                if wanted is None or key[0] in wanted:
                    spans[key] = (_epoch(line[16:28]), _epoch(line[29:41]))
            elif block == "SOLUTION/ESTIMATE":
                axis = _AXES.get(line[7:13].strip())
                if axis is None:
                    continue
                key = _identity(line, 14)
                if wanted is not None and key[0] not in wanted:
                    continue
                unit = line[40:44].strip()
                if unit != ("m" if axis < 3 else "m/y"):
                    raise ValueError(f"unexpected station parameter unit {unit!r} on line {number}")
                when = _epoch(line[27:39])
                if np.isnat(when) or (key in epochs and when != epochs[key]):
                    raise ValueError(f"inconsistent parameter epoch for {key}")
                if key not in estimates:
                    estimates[key] = np.full((2, 6), np.nan)
                    epochs[key] = when
                if not np.isnan(estimates[key][0, axis]):
                    raise ValueError(f"duplicate parameter for {key} on line {number}")
                value = fortran_float(line[47:68])
                sigma = line[69:80].strip()
                if not np.isfinite(value):
                    raise ValueError(f"invalid coordinate on line {number}")
                estimates[key][0, axis] = value
                if sigma:
                    estimates[key][1, axis] = fortran_float(sigma)
    if not complete:
        raise ValueError("missing or incomplete SINEX SOLUTION/ESTIMATE block")

    keys = list(estimates)
    table = np.asarray(list(estimates.values()), dtype=float).reshape(-1, 2, 6)
    dimensions = ("solution", "ECEF")
    variables = {}
    for offset, name, units in ((0, "position", "m"), (3, "velocity", "m/y")):
        for row, suffix in enumerate(("", "_sigma")):
            variables[name + suffix] = (
                dimensions,
                table[:, row, offset : offset + 3],
                {"units": units},
            )
    coords: dict[str, Any] = {"ECEF": ["x", "y", "z"]}
    for j, key_name in enumerate(("station", "point", "solution_id")):
        coords[key_name] = ("solution", np.asarray([key[j] for key in keys], dtype=str))
    domes = [identifiers.get((key[0], key[1]), "") for key in keys]
    coords["domes"] = ("solution", np.asarray(domes, dtype=str))
    coords["time"] = ("solution", np.array(list(epochs.values()), dtype="datetime64[ns]"))
    intervals = [spans.get(key, (_NAT, _NAT)) for key in keys]
    for j, name in enumerate(("start", "end")):
        coords[name] = ("solution", np.array([v[j] for v in intervals], dtype="datetime64[ns]"))
    attrs = {"rinextype": "sinex", "version": header[1], "agency": header[2]}
    if isinstance(fn, (str, Path)):
        attrs["filename"] = Path(fn).name
    return xr.Dataset(variables, coords=coords, attrs=attrs)


def sinex_position(
    solutions: xr.Dataset,
    station: str,
    *,
    point: str | None = None,
    solution_id: str | None = None,
    epoch: np.datetime64 | datetime | str | None = None,
) -> np.ndarray:
    """Return one station's published ECEF coordinates or propagate its velocity.

    Parameters
    ----------
    solutions:
        Dataset from :func:`load_sinex`.
    station:
        Four-character site code.
    point, solution_id:
        Select a specific monument or solution segment. Multiple matches
        are rejected. The observation spans are not validity intervals.
    epoch:
        Optional target time in the product's time system. Requires
        complete XYZ velocities if different from the reference epoch.
        This uses a linear velocity over Julian years of 365.25 days.
        The caller is responsible for avoiding discontinuities and
        considering any nonlinear motion.

    Returns
    -------
    numpy.ndarray
        X, Y, Z in metres at the reference epoch or the requested epoch.

    Raises
    ------
    ValueError
        For a missing or ambiguous match, missing components or an
        invalid target epoch.
    """
    mask = solutions.station.values == station.upper()
    if point is not None:
        mask &= solutions.point.values == point
    if solution_id is not None:
        mask &= solutions.solution_id.values == solution_id
    indices = np.flatnonzero(mask)
    if len(indices) != 1:
        raise ValueError(f"expected one SINEX solution for {station}, found {len(indices)}")
    idx = indices[0]
    position = solutions.position.values[idx].copy()
    if not np.isfinite(position).all():
        raise ValueError(f"incomplete position for {station}")
    if epoch is not None:
        target = np.asarray(epoch, dtype="datetime64[ns]")[()]
        reference = solutions.time.values[idx]
        if np.isnat(target) or np.isnat(reference):
            raise ValueError("invalid SINEX propagation time")
        if target != reference:
            velocity = solutions.velocity.values[idx]
            if not np.isfinite(velocity).all():
                raise ValueError(f"incomplete velocity for {station}")
            years = (target - reference) / np.timedelta64(36525 * 864, "s")
            position += years * velocity
    return position


__all__ = ["load_sinex", "sinex_position"]
