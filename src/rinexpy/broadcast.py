"""Select GPS broadcast ephemerides and evaluate them at signal transmit times.

See IS-GPS-200N, Section 20.3.3.3.3.1 and Table 20-IV for the satellite
clock and position models. RINEX 4.02 Table A9 defines transmission times
relative to the continuous week of the ephemeris reference epoch (Toe).
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from .keplerian import _GPS_GM, _WEEK_S, _OrbitRows, _position

_CLOCK_FIELDS = ("SVclockBias", "SVclockDrift", "SVclockDriftRate")
_RELATIVITY = -2.0 * np.sqrt(_GPS_GM) / (299_792_458.0**2)
_KEY = np.dtype([("sv", "U3"), ("time", "datetime64[ns]")])
_Selection = Literal["nearest", "available"]


class _Index(NamedTuple):
    """Lexicographic keys allow a vector of different PRNs in one search."""

    keys: np.ndarray
    rows: np.ndarray


def _keys(sv: np.ndarray, times: np.ndarray) -> np.ndarray:
    keys = np.empty(times.size, dtype=_KEY)
    keys["sv"] = sv
    keys["time"] = times
    return keys


def _build_index(sv: np.ndarray, epochs: np.ndarray, allowed: np.ndarray) -> _Index:
    rows = np.flatnonzero(allowed & ~np.isnat(epochs))
    if rows.size:
        rows = rows[np.lexsort((epochs[rows], sv[rows]))]
        # Resolve duplicate keys before searching, so a tie consistently
        # picks the first eligible row even when searching from the right.
        prev, curr = rows[:-1], rows[1:]
        first = (sv[prev] != sv[curr]) | (epochs[prev] != epochs[curr])
        rows = rows[np.r_[True, first]]
    return _Index(_keys(sv[rows], epochs[rows]), rows)


def _select(
    index: _Index,
    sv: np.ndarray,
    times: np.ndarray,
    selection: _Selection,
) -> tuple[np.ndarray, np.ndarray]:
    keys, rows = index
    query = _keys(sv, times)
    if selection == "available":
        i = np.maximum(0, np.searchsorted(keys, query, side="right") - 1)
        valid = (keys["sv"][i] == sv) & (keys["time"][i] <= times)
    else:
        insertion = np.searchsorted(keys, query)
        left = np.maximum(0, insertion - 1)
        right = np.minimum(insertion, rows.size - 1)
        # The neighbors at either end of a PRN's range may belong to a
        # different satellite. Ties within a PRN favor the earlier Toe.
        delta_left = times - keys["time"][left]
        delta_right = keys["time"][right] - times
        earlier = (keys["sv"][left] == sv) & (
            (keys["sv"][right] != sv) | (delta_left <= delta_right)
        )
        i = np.where(earlier, left, right)
        valid = (keys["sv"][i] == sv) & ~np.isnat(times)
    return rows[i], valid


class BroadcastEphemeris:
    """Index GPS LNAV data once for repeated transmit-time queries.

    Parameters
    ----------
    nav:
        Dense or compact NAV dataset from any RINEX version. Duplicate
        satellite suffixes identify different broadcasts of one physical
        PRN. Mixed inputs are accepted. Only GPS LNAV is used.

    Notes
    -----
    The index is a snapshot. Construct another instance after adding
    navigation records or editing a dataset. Use :func:`broadcast_state`
    for a single call.
    """

    def __init__(self, nav: xr.Dataset) -> None:
        self._indices: dict[tuple[_Selection, bool], _Index] = {}
        self._empty = True
        if "sqrtA" not in nav:
            return
        rows = _OrbitRows(nav, gps_only=True)
        if not rows.size:
            return
        allowed = np.ones(rows.size, dtype=bool)
        if "message_type" in nav:
            allowed &= rows.get("message_type") == "LNAV"
            if not allowed.any():
                return

        self._sv = rows.sv
        self._toc = rows.toc
        self._reference, self._toe = rows.reference()
        self._orbit = rows.elements()
        self._clock = tuple(rows.get(name) for name in _CLOCK_FIELDS)
        self._tgd = rows.get("TGD", np.nan)
        self._healthy = rows.get("health", np.nan) == 0
        for values in (*self._orbit.values(), *self._clock):
            allowed &= np.isfinite(values)
        # Reject inconsistent calendar/week pairings. Do not fold an old
        # ephemeris into the current week by taking time differences modulo 7d.
        age = (self._toc - self._reference) / np.timedelta64(1, "s")
        self._allowed = allowed & (np.abs(age) <= _WEEK_S / 2)
        self._empty = not self._allowed.any()

        # Negative times and values just past the week end are legal.
        # Blanks and the RINEX unknown code 999999999.999 are not dates.
        offset = rows.get("TransTime", np.nan) - self._toe
        known = np.abs(offset) <= _WEEK_S / 2
        self._transmission = np.full(rows.size, np.datetime64("NaT", "ns"))
        self._transmission[known] = self._reference[known] + np.rint(offset[known] * 1e9).astype(
            "timedelta64[ns]"
        )

    def _index(self, selection: _Selection, healthy_only: bool) -> _Index:
        key = selection, healthy_only
        if key not in self._indices:
            allowed = self._allowed & self._healthy if healthy_only else self._allowed
            epoch = self._transmission if selection == "available" else self._reference
            self._indices[key] = _build_index(self._sv, epoch, allowed)
        return self._indices[key]

    def state(
        self,
        sv: ArrayLike,
        time: ArrayLike,
        *,
        max_age_s: float = 7200.0,
        healthy_only: bool = True,
        selection: _Selection = "nearest",
    ) -> dict[str, np.ndarray]:
        """Evaluate GPS LNAV at one or more GPST transmit times.

        Parameters
        ----------
        sv:
            Physical satellite labels such as ``"G03"``. Broadcasts with
            ``time``, so a vector of PRNs and a scalar time evaluates an
            entire epoch. Use a time column for a time-by-satellite grid.
        time:
            Naive GPST datetimes, datetime64 values or ISO strings. This
            is signal transmission time at the satellite. No receiver
            light-time, Earth rotation or GPS/UTC conversion is applied.
        max_age_s:
            Maximum absolute difference in seconds from the selected
            ephemeris reference epoch (Toe), inclusive.
        healthy_only:
            Only consider records explicitly marked healthy (health 0).
        selection:
            ``"nearest"`` picks the closest Toe for offline work, preferring
            the earlier epoch on a tie. ``"available"`` picks the most recent
            reported message transmission at or before the query. It excludes
            unknown transmission times. For identical search keys the
            first eligible row in input order wins. Both policies filter
            invalid or disallowed records before checking the selected age.

        Returns
        -------
        dict
            ``position_m`` has the broadcast shape plus a final ECEF XYZ
            axis. ``clock_bias_s`` is satellite time minus GPST including
            the periodic relativistic correction. The separate ``tgd_s``
            is the broadcast group delay for L1 corrections, NaN if unknown.
            ``age_s`` is the absolute time since Toe. ``valid`` is a Boolean
            mask for usable positions and clocks. Unknown PRNs, missing
            ephemerides and stale results have False and NaN outputs.
        """
        if selection not in ("nearest", "available"):
            raise ValueError("selection must be 'nearest' or 'available'")
        if not np.isfinite(max_age_s) or max_age_s < 0:
            raise ValueError("max_age_s must be finite and nonnegative")
        times = np.asarray(time)
        if times.size and times.dtype.kind not in "MUSO":
            raise TypeError("time must contain datetimes, datetime64 values or ISO strings")
        labels, times = np.broadcast_arrays(
            np.asarray(sv, dtype=str), times.astype("datetime64[ns]", copy=False)
        )
        shape = times.shape
        labels, times = labels.ravel(), times.ravel()
        result = {
            "position_m": np.full((*shape, 3), np.nan),
            "clock_bias_s": np.full(shape, np.nan),
            "tgd_s": np.full(shape, np.nan),
            "age_s": np.full(shape, np.nan),
            "valid": np.zeros(shape, dtype=bool),
        }
        if self._empty or not times.size:
            return result
        index = self._index(selection, healthy_only)
        if not index.rows.size:
            return result

        rows, valid = _select(index, labels, times, selection)
        tk = (times - self._reference[rows]) / np.timedelta64(1, "s")
        valid &= np.abs(tk) <= max_age_s
        if not valid.any():
            return result
        chosen = rows[valid]
        orbit = {name: values[chosen] for name, values in self._orbit.items()}
        x, y, z, sin_e = _position(orbit, tk[valid], self._toe[chosen])
        dt = (times[valid] - self._toc[chosen]) / np.timedelta64(1, "s")
        af0, af1, af2 = self._clock
        bias = af0[chosen] + dt * (af1[chosen] + dt * af2[chosen])
        bias += _RELATIVITY * orbit["Eccentricity"] * orbit["sqrtA"] * sin_e

        result["position_m"].reshape(-1, 3)[valid] = np.column_stack((x, y, z))
        result["clock_bias_s"].ravel()[valid] = bias
        result["tgd_s"].ravel()[valid] = self._tgd[chosen]
        result["age_s"].ravel()[valid] = np.abs(tk[valid])
        result["valid"].ravel()[:] = valid
        return result


def broadcast_state(
    nav: xr.Dataset,
    sv: ArrayLike,
    time: ArrayLike,
    *,
    max_age_s: float = 7200.0,
    healthy_only: bool = True,
    selection: _Selection = "nearest",
) -> dict[str, np.ndarray]:
    """Return ECEF positions, clocks and ages from GPS LNAV at GPST transmit times.

    See :meth:`BroadcastEphemeris.state` for input broadcasting, ephemeris
    selection, units and missing values. Reuse a :class:`BroadcastEphemeris`
    when evaluating multiple epochs or refining light times iteratively.
    """
    return BroadcastEphemeris(nav).state(
        sv, time, max_age_s=max_age_s, healthy_only=healthy_only, selection=selection
    )


__all__ = ["BroadcastEphemeris", "broadcast_state"]
