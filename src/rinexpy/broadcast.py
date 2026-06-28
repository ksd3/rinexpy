"""Select GPS broadcast ephemerides and evaluate them at signal transmit times.

See IS-GPS-200N, Sections 20.3.3.3.3.1 and 30.3.3.3.1.1.1 and Tables
20-IV and 30-II for the satellite clock and orbit models. See also
IS-GPS-800J Section 3.5.3.7.1 for CNAV-2 and RINEX 4.02 Tables A9-A11
for transmission times and health bits.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from .keplerian import _GPS_GM, _WEEK_S, _OrbitRows, _position

_CLOCK_FIELDS = ("SVclockBias", "SVclockDrift", "SVclockDriftRate")
_RELATIVITY = -2.0 * np.sqrt(_GPS_GM) / (299_792_458.0**2)
_Selection = Literal["nearest", "available"]
_GPSMessage = Literal["LNAV", "CNAV", "CNV2"]


def _wide_keys(sv: np.ndarray, times: np.ndarray) -> np.ndarray:
    keys = np.empty(times.size, dtype=[("sv", "U3"), ("time", "datetime64[ns]")])
    keys["sv"] = sv
    keys["time"] = times
    return keys


class _Index:
    """Binary search by physical PRN and exact nanosecond timestamp."""

    def __init__(self, sv: np.ndarray, epochs: np.ndarray, allowed: np.ndarray) -> None:
        rows = np.flatnonzero(allowed & ~np.isnat(epochs))
        if not rows.size:
            self.rows = rows
            return
        rows = rows[np.lexsort((epochs[rows], sv[rows]))]
        # Keep the first eligible row on duplicate keys, even when
        # searching from the right for the most recent transmission.
        prev, curr = rows[:-1], rows[1:]
        first = (sv[prev] != sv[curr]) | (epochs[prev] != epochs[curr])
        self.rows = rows[np.r_[True, first]]
        self.sv = sv[self.rows]
        self.times = epochs[self.rows]

        # A structured (string, datetime) comparison is expensive inside
        # searchsorted. Give each PRN a disjoint integer range of the
        # same width as the file's actual span. No rounding is needed.
        ns = self.times.view(np.int64)
        self._lo = int(ns.min())
        self._hi = int(ns.max())
        self._width = self._hi - self._lo + 1
        starts = np.empty(self.sv.size, dtype=bool)
        starts[0] = True
        starts[1:] = self.sv[1:] != self.sv[:-1]
        self._labels = self.sv[starts]
        if self._width * self._labels.size <= np.iinfo(np.int64).max:
            groups = np.cumsum(starts, dtype=np.int64) - 1
            self._keys = (ns - self._lo) + groups * self._width
        else:
            # Very long merged archives can exceed the packing range.
            self._keys = _wide_keys(self.sv, self.times)

    def select(
        self,
        sv: np.ndarray,
        times: np.ndarray,
        selection: _Selection,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._keys.dtype.fields:
            query = _wide_keys(sv, times)
        else:
            # Clamp only for searching. The original times and labels are
            # used for the availability, PRN, nearest and age checks below.
            query = times.view(np.int64).clip(self._lo, self._hi)
            query -= self._lo
            group = np.minimum(self._labels.searchsorted(sv), self._labels.size - 1)
            query += group.astype(np.int64, copy=False) * self._width
        if selection == "available":
            i = np.maximum(0, self._keys.searchsorted(query, side="right") - 1)
            valid = (self.sv[i] == sv) & (self.times[i] <= times)
        else:
            insertion = self._keys.searchsorted(query)
            left = np.maximum(0, insertion - 1)
            right = np.minimum(insertion, self.rows.size - 1)
            # The neighbors at either end of a PRN's range may belong to
            # a different satellite. Ties within a PRN favor earlier Toe.
            delta_left = times - self.times[left]
            delta_right = self.times[right] - times
            earlier = (self.sv[left] == sv) & ((self.sv[right] != sv) | (delta_left <= delta_right))
            i = np.where(earlier, left, right)
            valid = (self.sv[i] == sv) & ~np.isnat(times)
        return self.rows[i], valid


class BroadcastEphemeris:
    """Index one GPS message family for repeated transmit-time queries.

    Parameters
    ----------
    nav:
        Dense or compact NAV dataset from any RINEX version. Duplicate
        satellite suffixes identify different broadcasts of one physical
        PRN. Mixed inputs are accepted.
    message_type:
        GPS navigation message family. Defaults to ``"LNAV"``.
        Select ``"CNAV"`` or ``"CNV2"`` for RINEX 4 civil navigation data
        with semi-major axis and mean motion derivatives. The message
        family is fixed for the lifetime of the index.

    Notes
    -----
    The index is a snapshot. Construct another instance after adding
    navigation records or editing a dataset. Use :func:`broadcast_state`
    for a single call.
    """

    def __init__(self, nav: xr.Dataset, *, message_type: _GPSMessage = "LNAV") -> None:
        if message_type not in ("LNAV", "CNAV", "CNV2"):
            raise ValueError("GPS message_type must be 'LNAV', 'CNAV' or 'CNV2'")
        self._message_type = message_type
        self._indices: dict[tuple[_Selection, bool], _Index] = {}
        self._empty = True
        if "sqrtA" not in nav:
            return
        rows = _OrbitRows(nav, gps_only=True)
        if not rows.size:
            return
        allowed = np.ones(rows.size, dtype=bool)
        if rows.message is not None:
            allowed &= rows.message == message_type
            if not allowed.any():
                return
        elif message_type != "LNAV":
            return

        self._sv = rows.sv
        self._toc = rows.toc
        self._reference, self._toe = rows.reference()
        self._orbit = rows.elements()
        self._clock = tuple(rows.get(name) for name in _CLOCK_FIELDS)
        self._tgd = rows.get("TGD", np.nan)
        health = rows.get("health", np.nan)
        if message_type == "CNAV":
            # RINEX encodes L1, L2 and L5 from MSB to LSB. Bit 2 in
            # the optional CNAV flags signals a navigation alert.
            flags = rows.get("CNAVFlags", np.nan)
            self._healthy = np.isin(health, [0, 1, 2, 3]) & (
                np.isnan(flags) | np.isin(flags, [0, 1, 2, 3])
            )
        else:
            self._healthy = health == 0
        if message_type != "LNAV":
            self._orbit["ADot"] = rows.get("ADot", np.nan)
            self._orbit["DeltaNDot"] = rows.get("DeltaNDot", np.nan)
            self._isc = rows.get("ISC_L1CA", np.nan)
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
            self._indices[key] = _Index(self._sv, epoch, allowed)
        return self._indices[key]

    def state(
        self,
        sv: ArrayLike,
        time: ArrayLike,
        *,
        max_age_s: float = 7200.0,
        healthy_only: bool = True,
        selection: _Selection = "nearest",
        velocity: bool = False,
    ) -> dict[str, np.ndarray]:
        """Evaluate GPS broadcasts at one or more GPST transmit times.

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
            Require health 0 for LNAV or CNV2 (L1C health). For CNAV,
            require the L1 health bit clear and no reported alert. This
            does not assess L2 or L5 signal availability.
        selection:
            ``"nearest"`` picks the closest Toe for offline work, preferring
            the earlier epoch on a tie. ``"available"`` picks the most recent
            reported message transmission at or before the query. It excludes
            unknown transmission times. For identical search keys the
            first eligible row in input order wins. Both policies filter
            invalid or disallowed records before checking the selected age.
        velocity:
            Return analytic ECEF velocity and the time derivative of the
            relativistic satellite clock model, using the same ephemeris.

        Returns
        -------
        dict
            ``position_m`` has the broadcast shape plus a final ECEF XYZ
            axis. ``clock_bias_s`` is satellite time minus GPST including
            the periodic relativistic correction. The separate ``tgd_s``
            is the broadcast group delay for L1 corrections, NaN if unknown.
            CNAV and CNV2 additionally return ``isc_l1ca_s``. For L1 C/A use
            ``clock_bias_s - tgd_s + isc_l1ca_s`` when both corrections are
            known. ``age_s`` is the absolute time since Toe. ``valid`` is a Boolean
            mask for usable positions and clocks. Unknown PRNs, missing
            ephemerides and stale results have False and NaN outputs.
            With ``velocity=True``, ``velocity_m_per_s`` has the same trailing
            XYZ axis as position. ``clock_drift_s_per_s`` is in seconds per
            second. Both rates are local to a single broadcast, so changes
            between messages do not produce velocity spikes.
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
        if velocity:
            result["velocity_m_per_s"] = np.full((*shape, 3), np.nan)
            result["clock_drift_s_per_s"] = np.full(shape, np.nan)
        if self._message_type != "LNAV":
            result["isc_l1ca_s"] = np.full(shape, np.nan)
        if self._empty or not times.size:
            return result
        index = self._index(selection, healthy_only)
        if not index.rows.size:
            return result

        rows, valid = index.select(labels, times, selection)
        tk = (times - self._reference[rows]) / np.timedelta64(1, "s")
        valid &= np.abs(tk) <= max_age_s
        if not valid.any():
            return result
        chosen = rows[valid]
        orbit = {name: values[chosen] for name, values in self._orbit.items()}
        (x, y, z, sin_e), rates = _position(orbit, tk[valid], self._toe[chosen], velocity=velocity)
        dt = (times[valid] - self._toc[chosen]) / np.timedelta64(1, "s")
        af0, af1, af2 = self._clock
        bias = af0[chosen] + dt * (af1[chosen] + dt * af2[chosen])
        relativity = _RELATIVITY * orbit["Eccentricity"] * orbit["sqrtA"]
        bias += relativity * sin_e
        if rates is not None:
            vx, vy, vz, sin_rate = rates
            drift = af1[chosen] + 2 * dt * af2[chosen] + relativity * sin_rate
            result["velocity_m_per_s"].reshape(-1, 3)[valid] = np.column_stack((vx, vy, vz))
            result["clock_drift_s_per_s"].ravel()[valid] = drift

        result["position_m"].reshape(-1, 3)[valid] = np.column_stack((x, y, z))
        result["clock_bias_s"].ravel()[valid] = bias
        result["tgd_s"].ravel()[valid] = self._tgd[chosen]
        if self._message_type != "LNAV":
            result["isc_l1ca_s"].ravel()[valid] = self._isc[chosen]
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
    message_type: _GPSMessage = "LNAV",
    velocity: bool = False,
) -> dict[str, np.ndarray]:
    """Return ECEF positions, clocks and ages from GPS at GPST transmit times.

    Select ``"LNAV"`` (default), ``"CNAV"`` or ``"CNV2"`` with ``message_type``.
    Set ``velocity=True`` for ECEF velocity and satellite clock drift.

    See :meth:`BroadcastEphemeris.state` for input broadcasting, ephemeris
    selection, units and missing values. Reuse a :class:`BroadcastEphemeris`
    when evaluating multiple epochs or refining light times iteratively.
    """
    return BroadcastEphemeris(nav, message_type=message_type).state(
        sv,
        time,
        max_age_s=max_age_s,
        healthy_only=healthy_only,
        selection=selection,
        velocity=velocity,
    )


__all__ = ["BroadcastEphemeris", "broadcast_state"]
