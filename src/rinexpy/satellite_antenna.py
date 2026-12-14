"""Satellite antenna offsets and nadir corrections for GPS L1/L2 products."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from .antex import _naive_time, _weights
from .gpstime import _require_gps_time, gpst_to_utc
from .multifreq import F1, F2
from .sp3 import _xyz_order
from .tides import sun_position_ecef

_ALPHA = F1**2 / (F1**2 - F2**2)
_BETA = F2**2 / (F1**2 - F2**2)


def _nominal_sat_body_axes(
    sat_pos: np.ndarray, sun_unit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Nominal Earth-pointing, Sun-aligned satellite x and y axes.

    At a collinear Sun and Earth direction, yaw is undefined. Report
    unavailable axes rather than assuming an arbitrary turn.
    """
    norm = np.linalg.norm(sat_pos, axis=-1, keepdims=True)
    z = -sat_pos / np.where(norm > 0, norm, np.nan)
    y = np.cross(z, sun_unit)
    mag = np.linalg.norm(y, axis=-1, keepdims=True)
    y /= np.where(mag > 1e-14, mag, np.nan)
    return np.cross(y, z), y


@dataclass(frozen=True)
class _SatelliteGrid:
    indices: np.ndarray
    pco: np.ndarray
    nadir: np.ndarray
    pcv: np.ndarray

    def evaluate(
        self,
        index: np.ndarray,
        position: np.ndarray,
        receiver: np.ndarray,
        x_axis: np.ndarray,
        y_axis: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate only requested grid cells, with the last XYZ dimension."""
        distance = np.linalg.norm(position, axis=-1, keepdims=True)
        z_axis = -position / np.where(distance > 0, distance, np.nan)
        offsets = self.pco[index]
        pco = x_axis * offsets[..., 0:1] + y_axis * offsets[..., 1:2] + z_axis * offsets[..., 2:3]
        # A purely radial offset is still defined at a yaw singularity.
        radial = (offsets[..., 0] == 0) & (offsets[..., 1] == 0)
        pco[radial] = z_axis[radial] * offsets[radial, 2:3]
        toward = receiver - position
        slant = np.linalg.norm(toward, axis=-1)
        dot = np.sum(z_axis * toward, axis=-1) / np.where(slant > 0, slant, np.nan)
        nadir = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
        lower, upper, weight = _weights(self.nadir, nadir)
        pcv = (1 - weight) * self.pcv[index, lower] + weight * self.pcv[index, upper]
        pcv[~np.isfinite(nadir)] = np.nan
        return pco, pcv, nadir


def _validity_epoch(entry: dict[str, Any], field: str) -> np.datetime64:
    """Restore the seventh fractional second digit of ANTEX F13.7."""
    base = np.datetime64(_naive_time(entry[field]))
    extra_ns = entry.get(field + "_extra_ns", 0)
    if extra_ns not in range(0, 1000, 100):
        raise ValueError("ANTEX sub-microsecond time must be a multiple of 100 ns")
    return base + np.timedelta64(int(extra_ns), "ns") if extra_ns else base


def _satellite_grid(
    entries: Iterable[dict[str, Any]], times: np.ndarray, labels: Sequence[str]
) -> _SatelliteGrid:
    """Select PRNs by GPS dates and put L1/L2 patterns on one nadir grid."""
    columns = {label: i for i, label in enumerate(labels)}
    if len(columns) != len(labels):
        raise ValueError("antenna corrections need unique satellite labels")
    indices = np.zeros((len(times), len(columns)), dtype=np.int32)
    offsets = []
    rows = []
    for entry in entries:
        sv = entry.get("serial", "")
        if sv not in columns or not re.fullmatch(r"G[0-9]{2}", sv):
            continue
        valid = ~np.isnat(times)
        if entry.get("valid_from") is not None:
            valid &= times >= _validity_epoch(entry, "valid_from")
        if entry.get("valid_until") is not None:
            valid &= times <= _validity_epoch(entry, "valid_until")
        if not valid.any():
            continue
        freqs = entry.get("frequencies", {})
        if "G01" not in freqs or "G02" not in freqs:
            continue
        column = columns[sv]
        if indices[valid, column].any():
            raise ValueError(f"overlapping ANTEX calibration periods for {sv}")
        offset = np.zeros(3)
        bands = []
        for name, weight in (("G01", _ALPHA), ("G02", -_BETA)):
            freq = freqs[name]
            xyz = np.array([freq.get(k) for k in ("north", "east", "up")], dtype=float)
            if not np.isfinite(xyz).all():
                raise ValueError(f"incomplete ANTEX offsets for {sv} {name}")
            offset += xyz * (weight * 1e-3)
            angle = np.asarray(freq.get("zenith_deg"), dtype=float)
            variation = np.asarray(freq.get("noazi"), dtype=float)
            if (
                angle.ndim != 1
                or not angle.size
                or variation.shape != angle.shape
                or not np.isfinite(angle).all()
                or not np.isfinite(variation).all()
                or np.any(np.diff(angle) <= 0)
            ):
                raise ValueError(f"invalid ANTEX nadir grid for {sv} {name}")
            bands.append((angle, variation * (weight * 1e-3)))
        offsets.append(offset)
        rows.append(bands)
        indices[valid, column] = len(offsets)
    # Row zero marks a missing calibration. Unknown offsets must never
    # silently be replaced with the satellite centre of mass.
    axis = (
        np.unique(np.concatenate([angle for row in rows for angle, _ in row]))
        if rows
        else np.array([0.0])
    )
    pcv = np.full((len(rows) + 1, axis.size), np.nan)
    for i, row in enumerate(rows, start=1):
        pcv[i] = sum(np.interp(axis, angle, values) for angle, values in row)
    return _SatelliteGrid(indices, np.vstack([np.full(3, np.nan), *offsets]), axis, pcv)


def gps_antenna_corrections(
    orbit: xr.Dataset,
    entries: Iterable[dict[str, Any]],
    receiver_ecef_m: ArrayLike,
    *,
    sun_ecef_m: ArrayLike | None = None,
) -> xr.Dataset:
    """Compute the GPS L1/L2 ionosphere-free satellite antenna corrections.

    Parameters
    ----------
    orbit : xarray.Dataset
        Precise satellite centre-of-mass ``position(time, sv, ECEF)`` in
        metres or kilometres, e.g. from ``load_sp3``. Use GPS time.
    entries : iterable of dict
        Matching ANTEX calibrations from ``load_antex``. The satellite PRN
        and validity period select each calibration, including replacements.
        Both endpoints are inclusive at the ANTEX resolution of 100 ns.
    receiver_ecef_m : array_like
        Station geocentric XYZ in metres, shape (3,).
    sun_ecef_m : array_like, optional
        Earth-fixed Sun positions in metres, shape (3,) or (time, 3).
        Defaults to approximate solar positions evaluated at UTC epochs.

    Returns
    -------
    xarray.Dataset
        Add ``offset_ecef_m`` to the satellite centre of mass. Subtract
        ``pcv_m`` from the measured ionosphere-free range. ``nadir_deg``
        identifies the angle used for the azimuth-independent variation.
        Missing and non-GPS calibrations have ``calibrated=False`` and
        NaN corrections. The orbit itself is unchanged.

    Notes
    -----
    Uses the nominal Sun-facing axes defined by ANTEX. Eclipse and rapid
    yaw manoeuvres can differ from that orientation. NOAZI patterns are
    linearly interpolated and clamped to the supplied nadir interval.
    """
    _require_gps_time(orbit.attrs.get("time_system"), "orbit")
    if str(orbit.attrs.get("orbit_type", "")).strip().upper() == "BCT":
        raise ValueError("expected a centre-of-mass orbit, not a broadcast antenna orbit")
    receiver = np.asarray(receiver_ecef_m, dtype=float)
    if receiver.shape != (3,) or not np.isfinite(receiver).all() or not receiver.any():
        raise ValueError("receiver_ecef_m must contain a nonzero, finite XYZ vector")
    position = _xyz_order(orbit).position.transpose("time", "sv", "ECEF")
    units = position.attrs.get("units", "m")
    if units not in ("km", "m"):
        raise ValueError(f"unsupported orbit position units: {units!r}")
    if position.sizes["ECEF"] != 3 or orbit.time.dtype.kind != "M":
        raise ValueError("expected three ECEF components and datetime orbit labels")
    epochs = orbit.time.values
    grid = _satellite_grid(entries, epochs, orbit.sv.values.astype(str))
    if sun_ecef_m is None:
        sun_ecef_m = sun_position_ecef(gpst_to_utc(epochs))
    sun = np.asarray(sun_ecef_m, dtype=float)
    if sun.shape not in ((3,), (len(epochs), 3)):
        raise ValueError("sun_ecef_m must have shape (3,) or (time, 3)")
    distance = np.linalg.norm(sun, axis=-1, keepdims=True)
    if not np.all(np.isfinite(distance) & (distance > 0)):
        raise ValueError("sun_ecef_m must contain nonzero, finite vectors")
    unit = np.broadcast_to(sun / distance, (len(epochs), 3))
    offsets = np.empty(position.shape)
    pcv = np.empty(position.shape[:2])
    nadir = np.empty_like(pcv)
    for start in range(0, len(epochs), 1024):
        block = slice(start, start + 1024)
        xyz = position.isel(time=block).values * (1000.0 if units == "km" else 1.0)
        axes = _nominal_sat_body_axes(xyz, unit[block, None])
        offsets[block], pcv[block], nadir[block] = grid.evaluate(
            grid.indices[block], xyz, receiver, *axes
        )
    dims = ("time", "sv")
    return xr.Dataset(
        {
            "offset_ecef_m": ((*dims, "ECEF"), offsets, {"units": "m"}),
            "pcv_m": (dims, pcv, {"units": "m"}),
            "nadir_deg": (dims, nadir, {"units": "degrees"}),
            "calibrated": (dims, grid.indices != 0),
        },
        coords={"time": orbit.time, "sv": orbit.sv, "ECEF": ["x", "y", "z"]},
        attrs={"time_system": "GPS", "combination": "L1/L2"},
    )
