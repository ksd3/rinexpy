"""Select GPS or GLONASS broadcast ephemerides and evaluate them at signal transmit times.

See IS-GPS-200N, Sections 20.3.3.3.3.1 and 30.3.3.3.1.1.1 and Tables
20-IV and 30-II for the satellite clock and orbit models. See also
IS-GPS-800J Section 3.5.3.7.1 for CNAV-2 and RINEX 4.02 Tables A9-A11
for transmission times and health bits. GLONASS FDMA uses RINEX 4.02
Section 5.4.4 and Table A15 and GLONASS L1/L2 ICD 5.1 Appendix A.3.1.2.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from copy import deepcopy
from typing import Literal, NamedTuple

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from ._glonass_orbit import EARTH_RADIUS_M, MAX_AGE_S, FdmaOrbit
from ._nav import CLOCK_FIELDS, KEPLERIAN_FIELDS, glonass_frame_offset, utc_week_seconds
from .gpstime import _datetime_ns, utc_to_gpst
from .keplerian import (
    _GPS_GM,
    _WEEK_S,
    _check_nav_time,
    _check_time_system,
    _nav_field,
    _NavRows,
    _OrbitRows,
    _position,
)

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


class _Query(NamedTuple):
    """A full-sized validity mask plus compacted valid ephemeris queries."""

    valid: np.ndarray
    rows: np.ndarray
    times: np.ndarray
    offset_s: np.ndarray

    def outputs(self, *fields: str, velocity: bool) -> dict[str, np.ndarray]:
        shape = self.valid.shape
        result = {
            "position_m": np.full((*shape, 3), np.nan),
            "clock_bias_s": np.full(shape, np.nan),
            "age_s": np.full(shape, np.nan),
            "valid": self.valid,
        }
        result["age_s"].ravel()[self.valid.ravel()] = np.abs(self.offset_s)
        if velocity:
            result["velocity_m_per_s"] = np.full((*shape, 3), np.nan)
            result["clock_drift_s_per_s"] = np.full(shape, np.nan)
        for field in fields:
            result[field] = np.full(shape, np.nan)
        return result


class _Ephemeris:
    """Shared selection policy and indexing for each constellation's own time scale."""

    def __init__(self, system: Literal["GPS", "GLO"]) -> None:
        self._system = system
        self._indices: dict[tuple[_Selection, bool], _Index] = {}
        self._health_updates: _Index | None = None
        self._empty = True

    def _prepare(
        self,
        sv: np.ndarray,
        reference: np.ndarray,
        offset: np.ndarray,
        allowed: np.ndarray,
        healthy: np.ndarray,
    ) -> None:
        self._sv = sv
        self._reference = reference
        self._healthy = healthy
        self._allowed = allowed & ~np.isnat(reference)
        self._empty = not self._allowed.any()
        known = np.abs(offset) <= _WEEK_S / 2
        self._transmission = np.full(reference.size, np.datetime64("NaT", "ns"))
        self._transmission[known] = self._reference[known] + np.rint(offset[known] * 1e9).astype(
            "timedelta64[ns]"
        )
        if self._system == "GLO":
            # Assemble civil frame labels before mapping both endpoints to
            # continuous seconds. A leap can fall between the frame and tb.
            self._reference = np.asarray(utc_to_gpst(self._reference))
            self._transmission = np.asarray(utc_to_gpst(self._transmission))

    def _index(self, selection: _Selection, healthy_only: bool) -> _Index:
        key = selection, healthy_only
        if key not in self._indices:
            allowed = self._allowed & self._healthy if healthy_only else self._allowed
            epoch = self._transmission if selection == "available" else self._reference
            self._indices[key] = _Index(self._sv, epoch, allowed)
        return self._indices[key]

    def _times(self, time: ArrayLike) -> np.ndarray:
        if isinstance(time, (xr.DataArray, xr.Variable)):
            _check_time_system(self._system, time.attrs.get("time_system"))
            if isinstance(time, xr.DataArray) and "time_system" in time.coords:
                _check_time_system(self._system, time.coords["time_system"].values)
        times = np.asarray(time)
        if times.size and times.dtype.kind not in "MUSO":
            raise TypeError("time must contain datetimes, datetime64 values or ISO strings")
        times = _datetime_ns(time, utc=self._system == "GLO", allow_iso=True).view("datetime64[ns]")
        if self._system == "GLO":
            times = np.asarray(utc_to_gpst(times))
        return times

    def _select(
        self,
        sv: ArrayLike,
        time: ArrayLike,
        max_age_s: float,
        healthy_only: bool,
        selection: _Selection,
        selection_time: ArrayLike | None = None,
    ) -> _Query:
        if selection not in ("nearest", "available"):
            raise ValueError("selection must be 'nearest' or 'available'")
        if not np.isfinite(max_age_s) or max_age_s < 0:
            raise ValueError("max_age_s must be finite and nonnegative")
        times = self._times(time)
        if selection_time is None:
            labels, times = np.broadcast_arrays(np.asarray(sv, dtype=str), times)
            keys = times
        else:
            labels, times, keys = np.broadcast_arrays(
                np.asarray(sv, dtype=str), times, self._times(selection_time)
            )
            if np.any(keys > times):
                raise ValueError("selection_time must be at or before the evaluation time")
        shape = times.shape
        labels, times = labels.ravel(), times.ravel()
        index = None if self._empty or not times.size else self._index(selection, healthy_only)
        if index is None or not index.rows.size:
            return _Query(
                np.zeros(shape, dtype=bool), np.empty(0, dtype=np.intp), times[:0], np.empty(0)
            )

        rows, valid = index.select(labels, keys.ravel(), selection)
        if healthy_only and selection == "available" and self._health_updates is not None:
            # Look up failures separately. A bad health report on a duplicate
            # transmission must veto its healthy copy regardless of file order.
            # A held model (selection_time) must be usable through evaluation.
            failed, found = self._health_updates.select(labels, times, "available")
            valid &= ~found | (self._transmission[failed] < self._transmission[rows])
        if selection_time is not None:
            age = (keys.ravel() - self._reference[rows]) / np.timedelta64(1, "s")
            valid &= np.abs(age) <= max_age_s
        dt = (times - self._reference[rows]) / np.timedelta64(1, "s")
        valid &= np.abs(dt) <= max_age_s
        return _Query(valid.reshape(shape), rows[valid], times[valid], dt[valid])


# IS-GPS-200N Tables 20-I, 20-III, 30-I and 30-III. CNAV-2 uses
# the same bounds as CNAV (IS-GPS-800J Table 3.5-1). Convert semicircles
# to radians and allow for rounding in RINEX's D19.12 fields.
_LNAV_LIMITS = {
    "Eccentricity": 0.03,
    "M0": np.pi,
    "omega": np.pi,
    "Io": np.pi,
    "Omega0": np.pi,
    "DeltaN": np.pi * 2**-28,
    "IDOT": np.pi * 2**-30,
    "Cuc": 2**-14,
    "Cus": 2**-14,
    "Cic": 2**-14,
    "Cis": 2**-14,
    "Crc": 2**10,
    "Crs": 2**10,
}
_CIVIL_LIMITS = {
    **_LNAV_LIMITS,
    "Cuc": 2**-10,
    "Cus": 2**-10,
    "Cic": 2**-15,
    "Cis": 2**-15,
    "Crc": 2**15,
    "Crs": 2**15,
    "ADot": 2**3,
    "DeltaNDot": np.pi * 2**-35,
}
_RINEX_ROUNDING = 1 + 5e-12


def _gps_parameters_valid(
    orbit: dict[str, np.ndarray], clock: tuple[np.ndarray, ...], *, civil: bool
) -> np.ndarray:
    """Reject impossible orbit or clock values before selecting a message."""
    root = orbit["sqrtA"]
    rate = orbit["OmegaDot"]
    if civil:
        # Modern messages encode differences from reference A and Ω-dot.
        valid = (root >= np.sqrt(26_559_710 - 2**16) / _RINEX_ROUNDING) & (
            root <= np.sqrt(26_559_710 + 2**16) * _RINEX_ROUNDING
        )
        valid &= np.abs(rate + np.pi * 2.6e-9) <= np.pi * 2**-28 * _RINEX_ROUNDING
        limits = _CIVIL_LIMITS
        clock_limits = (2**-10, 2**-29, 2**-51)
    else:
        valid = (root >= 2530) & (root <= 8192)
        valid &= (rate >= -6.33e-7 * np.pi * _RINEX_ROUNDING) & (rate <= 0)
        limits = _LNAV_LIMITS
        clock_limits = (2**-10, 2**-28, 2**-48)
    for name, limit in limits.items():
        valid &= np.abs(orbit[name]) <= limit * _RINEX_ROUNDING
    for values, limit in zip(clock, clock_limits, strict=True):
        valid &= np.abs(values) <= limit * _RINEX_ROUNDING
    return valid


# IS-GPS-200N §30.3.3.1.1.2 and RINEX 4.02 Table A10 give message
# type 10 health bits in MSB-first order. A set bit means unavailable.
_CNAV_BANDS = {"L1": 4, "L2": 2, "L5": 1}
_CIVIL_ISC = {
    "isc_l1ca_s": "ISC_L1CA",
    "isc_l2c_s": "ISC_L2C",
    "isc_l5i5_s": "ISC_L5I5",
    "isc_l5q5_s": "ISC_L5Q5",
}

# IS-GPS-200N Tables 20-I and 20-III. RINEX gives angles in radians.
_LNAV_STEP = {
    "SVclockBias": 2**-31,
    "SVclockDrift": 2**-43,
    "SVclockDriftRate": 2**-55,
    "TGD": 2**-31,
    "sqrtA": 2**-19,
    "Eccentricity": 2**-33,
    **dict.fromkeys(("Crs", "Crc"), 2**-5),
    **dict.fromkeys(("Cuc", "Cus", "Cic", "Cis"), 2**-29),
    **dict.fromkeys(("M0", "Omega0", "Io", "omega"), np.pi * 2**-31),
    **dict.fromkeys(("DeltaN", "OmegaDot", "IDOT"), np.pi * 2**-43),
}


class LnavConflict(NamedTuple):
    """Conflicting copies of a GPS LNAV issue, with GPST timestamps.

    ``fields`` names the differing RINEX parameters. The transmission
    timestamps follow input order and may include NaT for unknowns.
    """

    sv: str
    toc: np.datetime64
    toe: np.datetime64
    iode: int
    iodc: int
    fields: tuple[str, ...]
    transmission_times: tuple[np.datetime64, ...]


class LnavOrbitCollision(NamedTuple):
    """A complete LNAV orbit model appearing under different physical PRNs.

    Each tuple follows input order. All epochs use GPST. The transmission
    time is NaT if unknown.
    """

    satellites: tuple[str, ...]
    toc: tuple[np.datetime64, ...]
    toe: tuple[np.datetime64, ...]
    transmission_times: tuple[np.datetime64, ...]


def _duplicates(keys: tuple[np.ndarray, ...]) -> Iterator[np.ndarray]:
    """Indices of each group with at least two equal keys, in stable order."""
    ordered = np.lexsort(keys)
    if ordered.size < 2:
        return
    same = np.ones(ordered.size - 1, dtype=bool)
    for values in keys:
        same &= values[ordered[1:]] == values[ordered[:-1]]
    if same.any():
        # Each run of k equal adjacent pairs represents k+1 messages.
        starts = np.flatnonzero(same & ~np.r_[False, same[:-1]])
        stops = np.flatnonzero(same & ~np.r_[same[1:], False]) + 2
        for start, stop in zip(starts, stops, strict=True):
            yield ordered[start:stop]


def _cnav_health_mask(message: str, bands: str | Collection[str] | None) -> int:
    if bands is None:
        return _CNAV_BANDS["L1"]
    if message != "CNAV":
        raise ValueError("cnav_health_bands requires message_type='CNAV'")
    mask = 0
    for band in (bands,) if isinstance(bands, str) else bands:
        if band not in _CNAV_BANDS:
            raise ValueError("cnav_health_bands must contain only L1, L2 or L5")
        mask |= _CNAV_BANDS[band]
    if not mask:
        raise ValueError("cnav_health_bands cannot be empty")
    return mask


class BroadcastEphemeris(_Ephemeris):
    """Index one GPS message family for repeated transmit-time queries.

    Parameters
    ----------
    nav:
        Dense or compact NAV dataset from any RINEX version. Duplicate
        satellite suffixes identify different broadcasts of one physical
        PRN. Mixed inputs are accepted. If present, ``time_system``
        metadata for GPS rows and query epochs must indicate GPS time.
    message_type:
        GPS navigation message family. Defaults to ``"LNAV"``.
        Select ``"CNAV"`` or ``"CNV2"`` for RINEX 4 civil navigation data
        with semi-major axis and mean motion derivatives. The message
        family is fixed for the lifetime of the index.
    cnav_health_bands:
        For CNAV only, choose the carriers whose message type 10 health
        bits must all be clear when ``healthy_only=True``. The default
        checks L1. Use e.g. ``("L1", "L2")`` for dual-frequency CNAV or
        ``"L5"`` to check L5 only. A clear bit does not guarantee support
        for a particular signal or availability of its bias estimate.
        See IS-GPS-200N §30.3.3.1.1.2 and RINEX 4.02 Table A10.
    exclude_lnav_conflicts:
        If True, remove every conflicting copy of the same GPS LNAV
        issue and complete orbit models shared across physical PRNs
        before selection. The default leaves all copies eligible.
        This optional check uses the complete file, including later
        transmissions, even with ``selection="available"``. It is for
        offline quality control. It may reduce coverage or lead to
        selection of an earlier eligible issue within the age limit.
    respect_health_updates:
        For ``selection="available"`` and ``healthy_only=True``, reject a
        healthy message if another otherwise eligible record for the
        same satellite and message family fails the health checks at
        the same transmission time or later, up to the evaluation time.
        This includes missing health, and CNAV alerts. A subsequent
        healthy broadcast can restore availability. When holding an
        earlier model via ``selection_time``, a health failure anywhere
        in the interval invalidates that model. Records without a
        transmission time cannot announce a change. The default False
        simply selects among healthy records. See IS-GPS-200N §§20.3.3.3.1.4
        and 20.3.4.4 for LNAV health and early cutovers.

    Attributes
    ----------
    attrs:
        Snapshot of the navigation time system and GPS ionosphere header,
        when available. Positioning can reuse the index after the input closes.
    lnav_conflicts:
        Tuple of :class:`LnavConflict` reports, one per contradictory issue.
        None if checking was disabled.
    lnav_orbit_collisions:
        Tuple of :class:`LnavOrbitCollision` reports, one per repeated
        model associated with multiple satellites.
        None if checking was disabled.
    lnav_unchecked_count:
        Number of otherwise usable rows with missing or out-of-range
        IODE or IODC. These cannot be grouped and remain eligible.
        None if checking was disabled.

    Notes
    -----
    The index is a snapshot. Incomplete orbit or clock models and values
    outside the broadcast parameter ranges are ineligible, even with
    ``healthy_only=False``. Construct another instance after adding
    navigation records or editing a dataset. Use :func:`broadcast_state`
    for a single call.

    A repeated LNAV issue has the same physical PRN, Toc, absolute Toe,
    IODE and IODC (IS-GPS-200N §20.3.4.4 and Table 6-I-1). The conflict
    check compares clock and orbit coefficients and known TGD values
    across structurally usable rows before health filtering. Differences
    smaller than half of the encoded step are tolerated for decimal
    rounding in RINEX. Health, accuracy and fit metadata are outside
    this check. No row is changed in the input dataset.

    The second check compares all fifteen orbital coefficients rounded
    to the steps in IS-GPS-200N Table 20-III. Different PRNs can have
    the same issue or clock, but a shared full set of orbital parameters
    suggests a mislabeled or spliced record. Exclude all such copies
    without trying to choose a correct one. This also excludes deliberate
    reuse of identical models across synthetic satellites.
    """

    def __init__(
        self,
        nav: xr.Dataset,
        *,
        message_type: _GPSMessage = "LNAV",
        cnav_health_bands: str | Collection[str] | None = None,
        exclude_lnav_conflicts: bool = False,
        respect_health_updates: bool = False,
    ) -> None:
        if message_type not in ("LNAV", "CNAV", "CNV2"):
            raise ValueError("GPS message_type must be 'LNAV', 'CNAV' or 'CNV2'")
        health_mask = _cnav_health_mask(message_type, cnav_health_bands)
        if exclude_lnav_conflicts and message_type != "LNAV":
            raise ValueError("exclude_lnav_conflicts requires message_type='LNAV'")
        self.lnav_conflicts: tuple[LnavConflict, ...] | None = (
            () if exclude_lnav_conflicts else None
        )
        self.lnav_orbit_collisions: tuple[LnavOrbitCollision, ...] | None = (
            () if exclude_lnav_conflicts else None
        )
        self.lnav_unchecked_count: int | None = 0 if exclude_lnav_conflicts else None
        self._message_type = message_type
        self._respect_health_updates = bool(respect_health_updates)
        self.attrs = {
            name: deepcopy(nav.attrs[name])
            for name in ("time_system", "ionospheric_corr_GPS")
            if name in nav.attrs
        }
        super().__init__("GPS")
        if not all(name in nav.variables for name in (*KEPLERIAN_FIELDS, *CLOCK_FIELDS)):
            return
        rows = _OrbitRows(nav, gps_only=True)
        if not rows.size:
            return
        _check_nav_time(nav, rows, self._system)
        allowed = np.ones(rows.size, dtype=bool)
        if rows.message is not None:
            allowed &= rows.message == message_type
            if not allowed.any():
                return
        elif message_type != "LNAV":
            return

        self._toc = rows.toc
        reference, self._toe = rows.reference()
        self._orbit = rows.elements()
        self._clock = tuple(rows.get(name).astype(float, copy=False) for name in CLOCK_FIELDS)
        self._tgd = rows.get("TGD", np.nan)
        health = rows.get("health", np.nan)
        if message_type == "CNAV":
            # Bit 2 in the optional flags signals a navigation alert.
            flags = rows.get("CNAVFlags", np.nan)
            acceptable = [i for i in range(8) if i & health_mask == 0]
            healthy = np.isin(health, acceptable) & (np.isnan(flags) | np.isin(flags, [0, 1, 2, 3]))
        else:
            healthy = health == 0
        if message_type != "LNAV":
            self._orbit["ADot"] = rows.get("ADot", np.nan)
            self._orbit["DeltaNDot"] = rows.get("DeltaNDot", np.nan)
            self._isc = {key: rows.get(name, np.nan) for key, name in _CIVIL_ISC.items()}
        allowed &= _gps_parameters_valid(self._orbit, self._clock, civil=message_type != "LNAV")
        # Reject inconsistent calendar/week pairings. Do not fold an old
        # ephemeris into the current week by taking time differences modulo 7d.
        age = (self._toc - reference) / np.timedelta64(1, "s")
        allowed &= np.abs(age) <= _WEEK_S / 2
        # Negative times and values just past the week end are legal.
        # Blanks and the RINEX unknown code 999999999.999 are not dates.
        offset = rows.get("TransTime", np.nan) - self._toe
        self._prepare(rows.sv, reference, offset, allowed, healthy)
        if exclude_lnav_conflicts:
            self._exclude_conflicts(rows.get("IODE", np.nan), rows.get("IODC", np.nan))
        if respect_health_updates:
            failed = _Index(self._sv, self._transmission, self._allowed & ~self._healthy)
            if failed.rows.size:
                self._health_updates = failed

    @property
    def respect_health_updates(self) -> bool:
        """Whether available-message queries use later satellite health reports."""
        return self._respect_health_updates

    def _exclude_conflicts(self, iode: np.ndarray, iodc: np.ndarray) -> None:
        """Find repeated issue keys before comparing individual model fields."""
        checked = self._allowed.copy()
        for code, limit in ((iode, 256), (iodc, 1024)):
            checked &= (code >= 0) & (code < limit) & (np.trunc(code) == code)
        self.lnav_unchecked_count = int(np.sum(self._allowed & ~checked))
        rows = np.flatnonzero(checked)
        if rows.size < 2:
            return

        keys = (iodc, iode, self._reference, self._toc, self._sv)
        fields = {
            **self._orbit,
            **dict(zip(CLOCK_FIELDS, self._clock, strict=True)),
            "TGD": self._tgd,
        }
        conflicts = []
        for indices in _duplicates(tuple(v[rows] for v in keys)):
            group = rows[indices]
            changed = []
            for key, step in _LNAV_STEP.items():
                values = fields[key][group]
                if key == "TGD":
                    values = values[np.isfinite(values)]
                if values.size > 1 and np.ptp(values) >= step / 2:
                    changed.append(key)
            if changed:
                i = group[0]
                conflicts.append(
                    LnavConflict(
                        str(self._sv[i]),
                        self._toc[i],
                        self._reference[i],
                        int(iode[i]),
                        int(iodc[i]),
                        tuple(changed),
                        tuple(self._transmission[group]),
                    )
                )
                self._allowed[group] = False
        self.lnav_conflicts = tuple(conflicts)
        orbit_keys = tuple(
            np.rint(self._orbit[name][rows] / _LNAV_STEP[name]) for name in KEPLERIAN_FIELDS
        )
        collisions = []
        for indices in _duplicates(orbit_keys):
            group = rows[indices]
            satellites = tuple(map(str, self._sv[group]))
            if len(set(satellites)) > 1:
                collisions.append(
                    LnavOrbitCollision(
                        satellites,
                        tuple(self._toc[group]),
                        tuple(self._reference[group]),
                        tuple(self._transmission[group]),
                    )
                )
                self._allowed[group] = False
        self.lnav_orbit_collisions = tuple(collisions)
        self._empty = not self._allowed.any()

    def state(
        self,
        sv: ArrayLike,
        time: ArrayLike,
        *,
        max_age_s: float = 7200.0,
        healthy_only: bool = True,
        selection: _Selection = "nearest",
        selection_time: ArrayLike | None = None,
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
            Naive GPST datetimes, datetime64 values or ISO strings at
            nanosecond resolution. Explicit UTC offsets are rejected.
            This is signal transmission time at the satellite. No receiver
            light-time, Earth rotation or GPS/UTC conversion is applied.
        max_age_s:
            Maximum absolute difference in seconds from the selected
            ephemeris reference epoch (Toe), inclusive.
        healthy_only:
            Require health 0 for LNAV or CNV2 (L1C health). For CNAV,
            require clear health bits for the selected carriers (default
            L1) and no reported alert.
        selection:
            ``"nearest"`` picks the closest Toe for offline work, preferring
            the earlier epoch on a tie. ``"available"`` picks the most recent
            reported message transmission at or before the query. It excludes
            unknown transmission times. For identical search keys the
            first eligible row in input order wins. Both policies filter
            invalid or disallowed records before checking the selected age.
        selection_time:
            Optionally select a broadcast at a previous GPST timestamp,
            then evaluate it at ``time``. Both must satisfy ``max_age_s``.
            This keeps a time difference on one orbit and clock model
            even if a new message arrives between the two observations.
            Broadcasts with ``time`` and ``sv``.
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
            CNAV and CNV2 additionally return inter-signal corrections
            ``isc_l1ca_s``, ``isc_l2c_s``, ``isc_l5i5_s`` and ``isc_l5q5_s``
            in seconds from the selected record. Missing values are NaN.
            For L1 C/A or L2C use ``clock_bias_s - tgd_s + isc_l1ca_s`` or
            ``clock_bias_s - tgd_s + isc_l2c_s`` when both corrections are
            known (IS-GPS-200N §30.3.3.3.1.1.1).
            ``age_s`` is the absolute time since Toe. ``valid`` is a Boolean
            mask for usable positions and clocks. Unknown PRNs, missing
            ephemerides and stale results have False and NaN outputs.
            With ``velocity=True``, ``velocity_m_per_s`` has the same trailing
            XYZ axis as position. ``clock_drift_s_per_s`` is in seconds per
            second. Both rates are local to a single broadcast, so changes
            between messages do not produce velocity spikes.
        """
        query = self._select(sv, time, max_age_s, healthy_only, selection, selection_time)
        corrections = () if self._message_type == "LNAV" else tuple(_CIVIL_ISC)
        result = query.outputs("tgd_s", *corrections, velocity=velocity)
        if not query.rows.size:
            return result
        chosen = query.rows
        valid = query.valid.ravel()
        orbit = {name: values[chosen] for name, values in self._orbit.items()}
        (x, y, z, sin_e), rates = _position(
            orbit, query.offset_s, self._toe[chosen], velocity=velocity
        )
        dt = (query.times - self._toc[chosen]) / np.timedelta64(1, "s")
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
        for key in corrections:
            result[key].ravel()[valid] = self._isc[key][chosen]
        return result


def broadcast_state(
    nav: xr.Dataset,
    sv: ArrayLike,
    time: ArrayLike,
    *,
    max_age_s: float = 7200.0,
    healthy_only: bool = True,
    selection: _Selection = "nearest",
    selection_time: ArrayLike | None = None,
    message_type: _GPSMessage = "LNAV",
    cnav_health_bands: str | Collection[str] | None = None,
    exclude_lnav_conflicts: bool = False,
    respect_health_updates: bool = False,
    velocity: bool = False,
) -> dict[str, np.ndarray]:
    """Return ECEF positions, clocks and ages from GPS at GPST transmit times.

    Select ``"LNAV"`` (default), ``"CNAV"`` or ``"CNV2"`` with ``message_type``.
    For CNAV, ``cnav_health_bands=("L1", "L2")`` checks both carriers
    with the default ``healthy_only=True``. For offline GPS LNAV checks
    set ``exclude_lnav_conflicts=True``. See :class:`BroadcastEphemeris`
    for the issue grouping rules and per-issue reports. With
    ``selection="available"``, set ``respect_health_updates=True`` to
    prevent fallback to a healthy model after an unhealthy transmission.
    Set ``velocity=True`` for ECEF velocity and satellite clock drift.

    See :meth:`BroadcastEphemeris.state` for input broadcasting, ephemeris
    selection, units and missing values. Reuse a :class:`BroadcastEphemeris`
    when evaluating multiple epochs or refining light times iteratively.
    """
    return BroadcastEphemeris(
        nav,
        message_type=message_type,
        cnav_health_bands=cnav_health_bands,
        exclude_lnav_conflicts=exclude_lnav_conflicts,
        respect_health_updates=respect_health_updates,
    ).state(
        sv,
        time,
        max_age_s=max_age_s,
        healthy_only=healthy_only,
        selection=selection,
        selection_time=selection_time,
        velocity=velocity,
    )


def _glonass_healthy(rows: _NavRows) -> np.ndarray:
    """GLONASS ICD 5.1 Table 5.1 and RINEX 4.02 Table A15."""
    health = rows.get("health", np.nan)
    flags = rows.get("HealthFlags", np.nan)
    status = rows.get("StatusFlags", np.nan)
    # AC=1 requires almanac health C=1. String 3 l(3) must be zero
    # only for GLO-M/K (bits 7-8 of the status word equal 01).
    modern = (status >= 128) & (status < 256)
    clear = np.isnan(flags) | np.isin(flags, [0, 1, 3])
    clear |= ~modern & np.isin(flags, [4, 5, 7])
    return (health == 0) & clear


class GlonassEphemeris(_Ephemeris):
    """Index GLONASS FDMA broadcasts for repeated state queries in UTC.

    Parameters
    ----------
    nav:
        Mixed or single-system NAV dataset, either dense or compact.
        GLONASS positions, velocities and accelerations must be in SI
        units, as returned by the RINEX readers. The dataset's version
        attribute distinguishes RINEX 2 frame times (seconds of UTC day)
        from RINEX 3 and 4 (seconds of UTC week). If present, ``time_system``
        metadata for GLONASS rows and query epochs must indicate GLO or UTC.
    legacy_day_frames:
        Some merged archives contain RINEX 2 seconds-of-day frame times
        among standard RINEX 3 or 4 seconds-of-week tags. Set True only
        for such files. If the week reading lies outside the longest
        GLONASS update interval, try seconds of day instead. The frame
        must fall within 30 minutes of tb. This affects only
        ``selection="available"`` and does not alter the source array.

    Notes
    -----
    The index is a snapshot. Rebuild it after editing the dataset.
    RINEX 4 CDMA messages (L1OC and L3OC) are excluded. FDMA reference
    epochs must be multiples of 15 minutes, the resolution of the
    broadcast tb field. Inspect :attr:`diagnostics` for rejected epochs.
    The raw navigation dataset is unchanged. Use :func:`glonass_state`
    for a single call.
    """

    def __init__(self, nav: xr.Dataset, *, legacy_day_frames: bool = False) -> None:
        super().__init__("GLO")
        self._diagnostics = dict.fromkeys(
            (
                "records",
                "off_grid_epochs",
                "usable",
                "healthy",
                "unavailable_frames",
                "day_frame_candidates",
                "recovered_day_frames",
            ),
            0,
        )
        if "X" not in nav:
            return
        template = _nav_field(nav, "X")
        rows = _NavRows(nav, template, np.isfinite(template.values), "R")
        if not rows.size:
            return
        _check_nav_time(nav, rows, self._system)
        initial = np.array(
            [rows.get(name, np.nan) for name in ("X", "Y", "Z", "dX", "dY", "dZ")], dtype=float
        )
        external = np.array([rows.get(name, np.nan) for name in ("dX2", "dY2", "dZ2")], dtype=float)
        self._bias = rows.get("SVclockBias", np.nan)
        self._drift = rows.get("SVrelFreqBias", np.nan)
        channel = rows.get("FreqNum", np.nan)
        self._channel = np.where(np.isin(channel, np.arange(-7, 14)), channel, np.nan)

        # Reject nonfinite, missing, or unencodable values before integration.
        # ICD 5.1 Table 4.5 specifies sign-magnitude widths and scale factors.
        allowed = (
            np.all(np.abs(initial[:3]) < 1000 * 2 ** (26 - 11), axis=0)
            & np.all(np.abs(initial[3:]) < 1000 * 2 ** (23 - 20), axis=0)
            & np.all(np.abs(external) < 1000 * 2 ** (4 - 30), axis=0)
            & (np.abs(self._bias) < 2**-9)
            & (np.abs(self._drift) < 2**-30)
            & (np.hypot.reduce(initial[:3], axis=0) > EARTH_RADIUS_M)
        )
        # ICD 5.1 Tables 4.3 and 4.5. The interval between updates may be
        # 30, 45 or 60 minutes, but tb itself has a 15-minute resolution.
        # Some merged archives repeat the same orbit at a shifted epoch,
        # which can move the selected satellite by kilometres.
        fdma = rows.message == "FDMA" if rows.message is not None else np.ones(rows.size, bool)
        aligned = rows.toc.view(np.int64) % 900_000_000_000 == 0
        allowed &= fdma & aligned
        healthy = _glonass_healthy(rows)

        version = float(nav.attrs.get("version", 3))
        tow = utc_week_seconds(rows.toc)
        frames = rows.get("MessageFrameTime", np.nan)
        offset = glonass_frame_offset(tow, frames, version=version)
        # tb is the midpoint of an interval of at most 60 minutes (ICD
        # 5.1 Table 4.3). Never use an impossible tag for causal lookup.
        outside = np.abs(offset) > 1800
        offset[outside] = np.nan
        candidates = 0
        if version >= 3 and outside.any():
            day = glonass_frame_offset(tow, frames, version=2)
            recoverable = allowed & outside & (np.abs(day) <= 1800)
            candidates = int(recoverable.sum())
            if legacy_day_frames:
                offset[recoverable] = day[recoverable]
        self._diagnostics.update(
            records=int(fdma.sum()),
            off_grid_epochs=int((fdma & ~aligned).sum()),
            usable=int(allowed.sum()),
            healthy=int((allowed & healthy).sum()),
            unavailable_frames=int((allowed & ~np.isfinite(offset)).sum()),
            day_frame_candidates=candidates,
            recovered_day_frames=candidates if legacy_day_frames else 0,
        )
        self._prepare(rows.sv, rows.toc, offset, allowed, healthy)
        self._orbit = FdmaOrbit(initial, external)

    @property
    def diagnostics(self) -> dict[str, int]:
        """Return counts of FDMA rows before duplicate or query-time filtering.

        ``records`` counts populated FDMA rows (finite X). ``off_grid_epochs``
        counts those without a valid quarter-hour UTC label. ``usable`` counts
        rows passing epoch, orbit and clock checks. ``healthy`` counts the
        subset passing the health checks as well.

        Among usable rows, ``unavailable_frames`` counts missing or implausible
        frame times after any recovery. ``day_frame_candidates`` counts rows
        with a plausible seconds-of-day interpretation only. The number
        actually reinterpreted is ``recovered_day_frames``.
        """
        return self._diagnostics.copy()

    def state(
        self,
        sv: ArrayLike,
        time: ArrayLike,
        *,
        max_age_s: float = MAX_AGE_S,
        healthy_only: bool = True,
        selection: _Selection = "nearest",
    ) -> dict[str, np.ndarray]:
        """Integrate FDMA ephemerides at one or more UTC transmission epochs.

        Parameters
        ----------
        sv:
            Physical PRNs, e.g. ``"R22"``. Broadcasts with ``time``. Duplicate
            suffixes in the source NAV grid refer to the same physical PRN.
        time:
            UTC datetimes, datetime64 values or ISO strings at nanosecond
            resolution. Naive inputs are UTC. Explicit offsets are converted
            to UTC. Convert GPST epochs to UTC first.
            Elapsed time includes intervening leap seconds (GLONASS ICD
            5.1 Appendix 2). The leap second itself has no datetime64 UTC
            label. Use ``gpst_to_utc(..., leap_second="nat")`` to mark it
            missing when converting a GPST grid.
        max_age_s:
            Maximum absolute time from the broadcast epoch, inclusive.
            The ICD model supports 0 through 900 seconds.
        healthy_only:
            Require the primary health bit clear. Also check almanac
            health when reported and the string 3 health bit on known
            GLONASS-M/K satellites, when extended flags are supplied.
        selection:
            ``"nearest"`` selects the closest broadcast epoch, preferring
            the earlier one on a tie. ``"available"`` selects the latest
            reported frame time at or before the query. Unknown times
            and frames outside the maximum update interval (tb ± 30 min)
            are excluded in this mode. Both policies keep the
            first eligible record on identical keys, then check its age.

        Returns
        -------
        dict
            ``position_m`` and ``velocity_m_per_s`` are PZ-90 ECEF vectors
            with a final XYZ axis. ``clock_bias_s`` and ``clock_drift_s_per_s``
            use the FDMA model -TauN + GammaN * (t - tb), relative to
            GLONASS system time. No TauC, inter-frequency delay, frame
            transformation or signal light-time correction is applied.
            ``frequency_channel`` is the reported integer (-7 to +13 for
            historical data), NaN if unknown. ``age_s`` is absolute time
            since the selected epoch. Invalid positions and clocks have
            ``valid=False`` and all numeric outputs set to NaN.

        Notes
        -----
        Uses fourth-order Runge-Kutta with signed steps of up to 60 s.
        The lunar and solar acceleration terms remain constant within
        the ±15 minute interval of GLONASS L1/L2 ICD 5.1 Appendix A.3.1.2.
        Dense grids and repeated calls reuse whole-minute states. The
        index retains at most one 6 MiB table of orbit checkpoints.
        """
        if max_age_s > MAX_AGE_S:
            raise ValueError("GLONASS max_age_s must be at most 900 seconds")
        query = self._select(sv, time, max_age_s, healthy_only, selection)
        result = query.outputs("frequency_channel", velocity=True)
        if not query.rows.size:
            return result

        chosen = query.rows
        valid = query.valid.ravel()
        state = self._orbit.evaluate(chosen, query.offset_s)
        drift = self._drift[chosen]
        result["position_m"].reshape(-1, 3)[valid] = state[:3].T
        result["velocity_m_per_s"].reshape(-1, 3)[valid] = state[3:].T
        result["clock_bias_s"].ravel()[valid] = self._bias[chosen] + query.offset_s * drift
        result["clock_drift_s_per_s"].ravel()[valid] = drift
        result["frequency_channel"].ravel()[valid] = self._channel[chosen]
        return result


def glonass_state(
    nav: xr.Dataset,
    sv: ArrayLike,
    time: ArrayLike,
    *,
    max_age_s: float = MAX_AGE_S,
    healthy_only: bool = True,
    selection: _Selection = "nearest",
    legacy_day_frames: bool = False,
) -> dict[str, np.ndarray]:
    """Return FDMA positions, velocities, clocks and channels at UTC epochs.

    See :meth:`GlonassEphemeris.state` for time scale, units and selection
    rules. See :class:`GlonassEphemeris` for ``legacy_day_frames`` and
    reuse the index when evaluating multiple epochs.
    """
    return GlonassEphemeris(nav, legacy_day_frames=legacy_day_frames).state(
        sv, time, max_age_s=max_age_s, healthy_only=healthy_only, selection=selection
    )


__all__ = [
    "BroadcastEphemeris",
    "GlonassEphemeris",
    "LnavConflict",
    "LnavOrbitCollision",
    "broadcast_state",
    "glonass_state",
]
