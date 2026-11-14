"""Compare co-registered GNSS orbits and satellite clocks at exact common epochs.

The reference orbit defines the radial, transverse and normal frame (RTN).
See CCSDS 500.0-G-2 section 4.3.6.4, Figure 4-4
https://ccsds.org/Pubs/500x0g2s.pdf

The Earth rotation rate follows IS-GPS-200N Table 20-IV
https://www.gps.gov/sites/default/files/2025-07/IS-GPS-200N.pdf
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

import numpy as np
import xarray as xr

from .clk import _SECONDS
from .gpstime import _datetime_ns
from .keplerian import _OMEGA_E
from .sp3 import _satellite_id, _xyz_order

_Variable = tuple[tuple[str, ...], np.ndarray, dict[str, str]]
_C = 299_792_458.0
_POSITION = {"m": 1.0, "km": 1000.0}
_VELOCITY = {"m/s": 1.0, "dm/s": 0.1, "km/s": 1000.0}


def _alignment(reference: xr.Dataset, candidate: xr.Dataset, key: str, assume_aligned: bool) -> str:
    tags = []
    for ds in reference, candidate:
        label = str(ds.attrs.get(key) or "").strip().upper()
        if key == "time_system" and label == "GPST":
            label = "GPS"
        if not label and not assume_aligned:
            raise ValueError(f"missing {key}, confirm the products are aligned before comparison")
        if label:
            tags.append(label)
    if len(set(tags)) > 1:
        raise ValueError(f"incompatible {key}: {tags}")
    return tags[0] if tags else ""


def _axes(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    if (
        "position" not in ds
        or "time" not in ds.coords
        or "sv" not in ds.coords
        or ds.time.dims != ("time",)
        or ds.sv.dims != ("sv",)
        or ds.sizes.get("ECEF") != 3
    ):
        raise ValueError("orbit products require position, time, sv and three ECEF components")
    times = _datetime_ns(ds.time.values, utc=False)
    if np.any(times == np.iinfo(np.int64).min) or np.unique(times).size != times.size:
        raise ValueError("orbit times must be unique and cannot contain NaT")
    labels = np.asarray([_satellite_id(s) for s in ds.sv.values.astype(str)], dtype=str)
    if np.unique(labels).size != labels.size:
        raise ValueError("duplicate satellite after SP3 ID normalization")
    return times, labels


def _subset(ds: xr.Dataset, times: np.ndarray, satellites: np.ndarray) -> xr.Dataset:
    """Skip copies for aligned daily grids and omit unused covariance fields."""
    indexers = {}
    for axis, keep in (("time", times), ("sv", satellites)):
        # Indices are unique and in bounds, so an increasing permutation
        # of the full axis is exactly the identity.
        if keep.size != ds.sizes[axis] or np.any(keep[1:] < keep[:-1]):
            indexers[axis] = keep
    if not indexers:
        return _xyz_order(ds)
    fields = [key for key in ("position", "velocity", "clock", "orbit_maneuver") if key in ds]
    return _xyz_order(ds[fields].isel(indexers))


def _values(ds: xr.Dataset, name: str, scales: dict[str, float]) -> np.ndarray:
    field = ds[name]
    units = str(field.attrs.get("units", "")).strip()
    if units not in scales:
        raise ValueError(f"missing or unsupported {name} units {units!r}")
    dims = ("time", "sv") if name == "clock" else ("time", "sv", "ECEF")
    if field.dims != dims:
        field = field.transpose(*dims)
    values = field.values.astype(float, copy=True)
    if name == "clock":
        # Both the six-digit and fractional SP3 placeholders are common.
        if scales[units] == 1e-6:
            values[(values >= 999999) & (values < 1000000)] = np.nan
        values[~np.isfinite(values)] = np.nan
    else:
        missing = ~np.isfinite(values).all(axis=-1)
        if name == "position" or ds.attrs.get("rinextype") == "sp3":
            missing |= (values == 0).all(axis=-1)
        values[missing] = np.nan
    values *= scales[units]
    return values


def _rotate(vectors: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotate ECEF vectors about Z into the axes of a neighboring epoch."""
    c = np.cos(angle)[:, None]
    s = np.sin(angle)[:, None]
    rotated = np.empty_like(vectors)
    x, y = vectors[..., 0], vectors[..., 1]
    rotated[..., 0] = c * x - s * y
    rotated[..., 1] = s * x + c * y
    rotated[..., 2] = vectors[..., 2]
    return rotated


def _unit(vectors: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    valid = np.isfinite(length) & (length > 0)
    return np.divide(vectors, length, out=np.full_like(vectors, np.nan), where=valid)


def _normal(
    ref: xr.Dataset,
    position: np.ndarray,
    times: np.ndarray,
    max_gap_s: float | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the normal to each instantaneous inertial orbit plane."""
    # Sorted timestamps. Unsigned subtraction also represents gaps across
    # 1970 longer than the largest signed nanosecond interval.
    steps = np.diff(times.astype(np.uint64)).astype(float) / 1e9
    if max_gap_s is None:
        nominal = float(ref.attrs.get("interval", 0))
        if not np.isfinite(nominal) or nominal <= 0:
            nominal = float(np.median(steps)) if steps.size else 1800.0
        max_gap_s = min(1800.0, nominal * 1.5)
    elif not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive and finite")

    source = np.zeros(position.shape[:-1], np.uint8)
    momentum = np.full_like(position, np.nan)
    if "velocity" in ref:
        velocity = _values(ref, "velocity", _VELOCITY)
        # Inertial velocity expressed on the ECEF axes at this epoch.
        velocity[..., 0] -= _OMEGA_E * position[..., 1]
        velocity[..., 1] += _OMEGA_E * position[..., 0]
        momentum = np.cross(position, velocity)
        source[np.isfinite(momentum).all(axis=-1) & np.any(momentum != 0, axis=-1)] = 1
    if steps.size and not source.all():
        # Express adjacent positions in a common inertial orientation.
        # r_i x ((r_next - r_i) / dt) reduces to r_i x r_next / dt.
        # The same chord supplies the backward estimate in the next axes.
        angle = _OMEGA_E * steps
        forward = np.cross(position[:-1], _rotate(position[1:], angle))
        forward /= steps[:, None, None]
        forward[steps > max_gap_s] = np.nan
        if "orbit_maneuver" in ref:
            maneuver = ref.orbit_maneuver.transpose("time", "sv").values
            forward[maneuver[1:].astype(bool)] = np.nan
        backward = _rotate(forward, -angle)
        good = np.asarray(np.isfinite(forward).all(axis=-1))

        # Use unequal-step central differences inside each continuous
        # arc, and a one-sided chord at either end.
        both = good[:-1] & good[1:] & (source[1:-1] == 0)
        if both.any():
            weight = (steps[:-1] / (steps[:-1] + steps[1:]))[:, None, None]
            centered = forward[1:] * weight + backward[:-1] * (1.0 - weight)
            momentum[1:-1][both] = centered[both]
            source[1:-1][both] = 2
        for side, estimate in ((slice(None, -1), forward), (slice(1, None), backward)):
            needed = good & (source[side] == 0)
            momentum[side][needed] = estimate[needed]
            source[side][needed] = 3
    normal = _unit(momentum)
    source[~np.isfinite(normal).all(axis=-1)] = 0
    return normal, source, max_gap_s


def _clocks(
    reference: xr.Dataset,
    candidate: xr.Dataset,
    groups: np.ndarray,
    systems: np.ndarray,
    align_clock: str,
    minimum: int,
) -> dict[str, _Variable]:
    """Compare satellite clock offsets in metres with a visible per-system datum."""
    if align_clock not in ("none", "constellation"):
        raise ValueError("align_clock must be 'none' or 'constellation'")
    if not isinstance(minimum, (int, np.integer)) or isinstance(minimum, bool) or minimum < 2:
        raise ValueError("min_clock_satellites must be an integer of at least two")

    if "clock" in reference and "clock" in candidate:
        raw = _values(candidate, "clock", _SECONDS)
        raw -= _values(reference, "clock", _SECONDS)
        raw *= _C
    else:
        raw = np.full((candidate.sizes["time"], groups.size), np.nan)
    adjusted = raw.copy()
    means = np.full((raw.shape[0], systems.size), np.nan)
    counts = np.empty(means.shape, np.int64)
    for i, system in enumerate(systems):
        columns = groups == system
        values = raw[:, columns]
        counts[:, i] = count = np.isfinite(values).sum(axis=1)
        np.divide(np.nansum(values, axis=1), count, out=means[:, i], where=count >= minimum)
        if align_clock == "constellation":
            adjusted[:, columns] = values - means[:, [i]]
    return {
        "clock_raw": _metres(raw),
        "clock_difference": _metres(adjusted),
        "clock_mean": (("time", "constellation"), means, {"units": "m"}),
        "clock_count": (("time", "constellation"), counts, {}),
    }


def _metres(values: np.ndarray) -> _Variable:
    dims = ("time", "sv") if values.ndim == 2 else ("time", "sv", "ECEF")
    return dims, values, {"units": "m"}


def compare_orbits(
    reference: xr.Dataset,
    candidate: xr.Dataset,
    *,
    align_clock: Literal["none", "constellation"] = "none",
    min_clock_satellites: int = 2,
    max_gap_s: float | None = None,
    assume_aligned: bool = False,
) -> xr.Dataset:
    """Compare two GNSS orbit products on their exact common times and satellites.

    All differences are candidate minus reference. The reference orbit
    defines the local radial, along-track and cross-track axes.

    Parameters
    ----------
    reference, candidate:
        Datasets such as :func:`rinexpy.load_sp3` results. Both require
        ``position(time, sv, ECEF)`` in m or km. Optional reference velocity
        is Earth-fixed in m/s, dm/s or km/s. Optional ``clock(time, sv)``
        can be in s, ms, us, ns or ps. Declare units on each variable.
        Numeric SP3-a labels are treated as GPS. Axis order is flexible.
    align_clock:
        ``"none"`` preserves raw clock differences. ``"constellation"``
        removes the arithmetic mean of finite clock differences at each
        epoch separately for each constellation. Both products must use
        compatible clock and signal bias conventions.
    min_clock_satellites:
        Minimum common clocks per epoch and constellation to estimate a
        mean. At least two are required. Insufficient groups have NaN
        means and NaN adjusted differences when alignment is enabled.
    max_gap_s:
        Largest adjacent reference interval for inferring the orbit plane
        when velocity is absent. Default is 1.5 times the reference
        interval (or median spacing) capped at 1800 seconds. Inference
        never bridges missing positions or a reported orbit maneuver.
    assume_aligned:
        Allow missing ``coord_sys`` and ``time_system`` attributes when the
        caller has independently confirmed both. Conflicting labels always
        raise. No terrestrial frame transformation, time conversion,
        interpolation, antenna offset or group delay correction is applied.

    Returns
    -------
    xarray.Dataset
        ``ecef_difference``, its norm ``orbit_error``, ``radial``,
        ``along_track``, ``cross_track``, ``clock_raw`` and the requested
        ``clock_difference`` are in metres. ``clock_mean`` and ``clock_count``
        describe the clock datum per time and constellation. Missing
        values remain NaN. ``frame_source`` identifies how the reference
        orbit plane was determined. Its codes are 0 for unavailable, 1
        for velocity, 2 for centered and 3 for one-sided differences.
        A radial difference remains available without a valid plane.

    Notes
    -----
    Uses the CCSDS 500.0-G-2 section 4.3.6.4 radial, transverse and
    normal frame. Radial points outward, normal follows inertial angular
    momentum, and along-track is normal cross radial. Earth rotation uses
    a constant rate about Z. Polar motion and variations in day length
    are ignored. Reported predictions and clock events are included.
    Orbit and clock errors are independent comparisons. A satellite with
    missing orbit data can still contribute to the clock mean.

    Examples
    --------
    Compare IGS rapid and final GPS products with a separate clock datum
    at each epoch. See benchmarks/compare_orbits.py for a full example.

    >>> from rinexpy import load_sp3
    >>> delta = compare_orbits(load_sp3("final.sp3.gz"),  # doctest: +SKIP
    ...                        load_sp3("rapid.sp3.gz"), align_clock="constellation")
    >>> (delta.radial ** 2).mean().item() ** 0.5  # doctest: +SKIP
    """
    frame = _alignment(reference, candidate, "coord_sys", assume_aligned)
    scale = _alignment(reference, candidate, "time_system", assume_aligned)
    ref_times, ref_labels = _axes(reference)
    test_times, test_labels = _axes(candidate)
    order = np.argsort(ref_times)
    ref_times = ref_times[order]
    times, left, right = np.intersect1d(
        ref_times, test_times, return_indices=True, assume_unique=True
    )
    svs, a, b = np.intersect1d(ref_labels, test_labels, return_indices=True, assume_unique=True)
    if not times.size or not svs.size:
        raise ValueError("orbit products have no common epochs or satellites")

    # Derive frames at the full cadence of the reference, even if the
    # candidate includes only sparse epochs or a single instant.
    ref = _subset(reference, order, a)
    test = _subset(candidate, right, b)
    position = _values(ref, "position", _POSITION)
    normal, source, limit = _normal(ref, position, ref_times, max_gap_s)
    if times.size != ref_times.size:
        position, normal, source = position[left], normal[left], source[left]
        if "clock" in ref:
            ref = ref[["clock"]].isel(time=left)
    radial = _unit(position)
    along = np.cross(normal, radial)
    delta = _values(test, "position", _POSITION)
    delta -= position

    def project(axis: np.ndarray) -> _Variable:
        return _metres(np.einsum("...i,...i->...", delta, axis))

    groups = svs.astype("U1")
    systems = np.unique(groups)
    clocks = _clocks(ref, test, groups, systems, align_clock, min_clock_satellites)
    return xr.Dataset(
        {
            "ecef_difference": _metres(delta),
            "orbit_error": _metres(np.linalg.norm(delta, axis=-1)),
            "radial": project(radial),
            "along_track": project(along),
            "cross_track": project(normal),
            "frame_source": (
                ("time", "sv"),
                source,
                {
                    "flag_values": np.arange(4, dtype=np.uint8),
                    "flag_meanings": "unavailable velocity centered one_sided",
                },
            ),
            **clocks,
        },
        coords={
            "time": times.view("datetime64[ns]"),
            "sv": svs,
            "ECEF": ["x", "y", "z"],
            "system": ("sv", groups),
            "constellation": systems,
        },
        attrs={
            "coord_sys": frame,
            "time_system": scale,
            "difference": "candidate minus reference",
            "orbit_frame": "CCSDS RTN",
            "clock_alignment": align_clock,
            "min_clock_satellites": min_clock_satellites,
            "max_gap_s": limit,
            "reference_agency": str(reference.attrs.get("agency", "")).strip(),
            "candidate_agency": str(candidate.attrs.get("agency", "")).strip(),
        },
    )


def sisre_weights(
    orbit_radius_m: float, *, elevation_deg: float, earth_radius_m: float = 6_371_000.0
) -> tuple[float, float]:
    """Compute orbit-error weights for uniformly distributed ground users.

    Integrate squared line-of-sight projections over the visible part of
    a spherical Earth. This implements the global averaging described
    around Eq. (4) of Montenbruck and Steigenberger (2025)
    https://doi.org/10.1007/s10291-024-01793-6

    Parameters
    ----------
    orbit_radius_m:
        Distance from Earth's center to the satellite in metres. Add the
        Earth radius to an altitude before calling.
    elevation_deg:
        Minimum satellite elevation at the receiver in degrees, from
        zero inclusive to ninety exclusive.
    earth_radius_m:
        Radius of the spherical user surface. The default rounds the
        mean radius to 6371 km.
        https://ssd.jpl.nasa.gov/planets/phys_par.html

    Returns
    -------
    w1, w2 : float
        RMS projection of a radial error and either orthogonal transverse
        error. These dimensionless weights satisfy w1² + 2 w2² = 1. Use
        them in :func:`sisre` for the selected orbit class and elevation
        mask. Actual users may be distributed unevenly or see local obstructions.

    Examples
    --------
    The nominal GPS radius in GPS SPS PS (2020), Table 3.2-3, and the
    paper's two-degree mask recover the published weights at three decimals.
    https://www.gps.gov/sites/default/files/2025-07/2020-SPS-performance-standard.pdf#page=50

    >>> gps = sisre_weights(26_559_800, elevation_deg=2)
    >>> tuple(round(x, 3) for x in gps)
    (0.98, 0.141)
    >>> leo = sisre_weights(6_371_000 + 400_000, elevation_deg=5)
    >>> geo = sisre_weights(42_164_000, elevation_deg=5)
    >>> leo[1] > gps[1] > geo[1]
    True
    """
    radius, earth = float(orbit_radius_m), float(earth_radius_m)
    if not math.isfinite(radius) or not 0 < earth < radius:
        raise ValueError("require finite orbit_radius_m > earth_radius_m > 0")
    if not 0 <= elevation_deg < 90:
        raise ValueError("elevation_deg must be in [0, 90)")
    angle = math.radians(elevation_deg)
    c, s = math.cos(angle), math.sin(angle)
    k = earth / radius
    h = (radius - earth) / radius

    # Surface area is uniform in u = 1 - cos(geocentric angle). Its upper
    # limit is U = 1 - cos(acos(k cos(e)) - e). Rationalize to avoid
    # cancellation at high masks and low orbit heights.
    denominator = h + k * s * s + s * math.sqrt(h * (1 + k) + (k * s) ** 2)
    cap = (h * c) ** 2 / denominator
    z = 2 * k * c * c / denominator  # 2 k U / h²

    # The squared transverse projection, summed over both axes, is
    # k² u(2-u)/(h²+2ku). Integrate from 0 to U, divide by U, and split
    # equally by azimuthal symmetry. For small z the equivalent power
    # series avoids subtracting two nearly equal quantities.
    if z < 0.01:
        series = 0.0
        for i in reversed(range(8)):
            series = 1 / (i + 2) - cap / (2 * (i + 3)) - z * series
        transverse = k * z * series
    else:
        transverse = k / 2 * ((2 + cap / z) * (1 - math.log1p(z) / z) - cap / 2)
    return math.sqrt(1 - transverse), math.sqrt(transverse / 2)


def sisre(
    differences: xr.Dataset,
    *,
    weights: Literal["gps_2deg"] | Mapping[str, tuple[float, float]],
) -> xr.Dataset:
    """Estimate signal-in-space range error from matched orbit and clock differences.

    Implements the epoch-wise global-average approximation in Equation (4)
    of Montenbruck and Steigenberger (2025), GPS Solutions 29:33.
    https://doi.org/10.1007/s10291-024-01793-6

    Parameters
    ----------
    differences:
        Output of :func:`compare_orbits`. Positions must refer to the same
        spacecraft point and both sets of clocks must already include the
        appropriate signal group-delay corrections. In particular, convert
        broadcast antenna phase centers and precise centers of mass to a
        common reference before drawing conclusions about broadcast accuracy.
    weights:
        Use ``"gps_2deg"`` for the paper's nominal GPS orbits with a
        two-degree elevation mask. The dimensionless pair is (0.980, 0.141).
        Otherwise provide a mapping from each constellation letter to
        its own (w1, w2) for the chosen orbit height and elevation mask.
        See :func:`sisre_weights` for orbit-specific values. For systems
        with multiple orbit classes compare each class with its own weights.

    Returns
    -------
    xarray.Dataset
        ``orbit_only`` and ``sisre`` in metres per epoch and satellite.
        The weights used are recorded as ``w1`` and ``w2``. Missing orbit
        components invalidate both estimates. Missing clocks or an
        unavailable clock datum invalidate only the combined estimate.

    Notes
    -----
    Let R, A and C denote the radial, along-track and cross-track
    differences. Let D be the clock difference in metres less its
    epoch-wise constellation mean. The approximation is

    ``SISRE² = w1² (R - D)² + w2² (A² + C²)``.

    The radial weight applies to the entire radial-minus-clock term.
    This function always removes the mean recorded by :func:`compare_orbits`,
    even if its ``clock_difference`` was left unadjusted. Select satellites
    before comparison to change the reference population. Selecting them
    afterward keeps the original datum. The orbit-only calculation uses
    D = 0. Results describe disagreement with the chosen reference and
    omit atmospheric, receiver and multipath errors.
    """
    if "system" not in differences.coords or differences.system.dims != ("sv",):
        raise ValueError("expected compare_orbits output with a system per satellite")
    groups = differences.system.values
    systems, inverse = np.unique(groups, return_inverse=True)
    if isinstance(weights, str):
        if weights != "gps_2deg" or np.any(systems != "G"):
            raise ValueError("the gps_2deg weights apply to GPS satellites only")
        parameters: Mapping[str, tuple[float, float]] = {"G": (0.980, 0.141)}
    elif isinstance(weights, Mapping):
        parameters = weights
    else:
        raise ValueError("weights must be gps_2deg or a mapping of constellation letters to pairs")
    if not systems.size or any(system not in parameters for system in systems):
        raise ValueError("specify a weight pair for each compared constellation")
    pairs = np.asarray([parameters[key] for key in systems], dtype=float)
    if (
        pairs.shape != (len(systems), 2)
        or not np.all(np.isfinite(pairs))
        or np.any((pairs <= 0) | (pairs > 1))
    ):
        raise ValueError("expected two finite positive weights no greater than one per system")
    w1, w2 = pairs[inverse].T

    def metres(name: str) -> np.ndarray:
        if name not in differences or differences[name].attrs.get("units") != "m":
            raise ValueError(f"expected {name} in metres")
        field = differences[name]
        if name == "clock_mean":
            field = field.sel(constellation=differences.system)
        return field.transpose("time", "sv").values

    transverse = w2 * np.hypot(metres("along_track"), metres("cross_track"))
    radial = metres("radial")
    clock = metres("clock_raw") - metres("clock_mean")
    return xr.Dataset(
        {
            "orbit_only": _metres(np.hypot(w1 * radial, transverse)),
            "sisre": _metres(np.hypot(w1 * (radial - clock), transverse)),
            "w1": ("sv", w1),
            "w2": ("sv", w2),
        },
        coords={
            "time": differences.time,
            "sv": differences.sv,
            "system": differences.system,
        },
        attrs={
            **differences.attrs,
            "clock_alignment": "constellation",
            "model": "Montenbruck and Steigenberger (2025), Eq. (4)",
        },
    )


__all__ = ["compare_orbits", "sisre", "sisre_weights"]
