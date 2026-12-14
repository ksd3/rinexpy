"""Geodetic and ionospheric helpers used by the positioning code.

Three independent groups of functions:

- :func:`ecef_to_lla` / :func:`lla_to_ecef`: WGS-84 conversions.
- :func:`azimuth_elevation`: receiver-to-satellite azimuth/elevation.
- :func:`dop`: GDOP/PDOP/HDOP/VDOP/TDOP from satellite line-of-sight matrix.
- :func:`klobuchar`: GPS L1 ionospheric delay from broadcast 8-coef model.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any, overload

import numpy as np

from . import _native

# WGS-84 ellipsoid
_WGS84_A = 6378137.0
_WGS84_F = 1 / 298.257223563
_WGS84_B = _WGS84_A * (1 - _WGS84_F)
_WGS84_E2 = 1 - (_WGS84_B / _WGS84_A) ** 2
_WGS84_AE2 = _WGS84_A * _WGS84_E2
_WGS84_BE2P = _WGS84_B * _WGS84_E2 / (1 - _WGS84_E2)

_SCALARS = (float, int, np.floating, np.integer)
_ArrayCoordinates = tuple[np.ndarray, np.ndarray, np.ndarray]

#: GPS L1 frequency in Hz.
_F1 = 1.57542e9


def _interior_latitude(p: float, z: float) -> float:
    """Bracket the same-hemisphere ellipsoid normal deep inside Earth."""
    lo, hi = 0.0, math.pi * 0.5
    for _ in range(54):
        phi = (lo + hi) * 0.5
        s, c = math.sin(phi), math.cos(phi)
        e2n = _WGS84_AE2 / math.sqrt(1.0 - _WGS84_E2 * s * s)
        if p * s > (abs(z) + e2n * s) * c:
            hi = phi
        else:
            lo = phi
    return math.copysign((lo + hi) * 0.5, z)


def _transform_coordinates(transform, x, y, z) -> _ArrayCoordinates:
    inputs = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    )
    block_size = 16_384
    if inputs[0].size <= block_size:
        return transform(*inputs)

    # Bound trigonometric temporaries on long tracks. The buffered
    # iterator also handles transposed XYZ and zero-stride broadcasts.
    shape = inputs[0].shape
    a = np.empty(inputs[0].size)
    b = np.empty_like(a)
    c = np.empty_like(a)
    start = 0
    for u, v, w in np.nditer(
        inputs, flags=["buffered", "external_loop"], order="C", buffersize=block_size
    ):
        end = start + u.size
        a[start:end], b[start:end], c[start:end] = transform(u, v, w)
        start = end
    return a.reshape(shape), b.reshape(shape), c.reshape(shape)


def _ecef_to_lla_arrays(x, y, z) -> _ArrayCoordinates:
    p = np.hypot(x, y)
    finite = np.isfinite(p) & np.isfinite(z)
    theta = np.arctan2(z, p * (1.0 - _WGS84_F))
    u = np.sin(theta)
    v = np.cos(theta)
    lat = np.asarray(np.arctan2(z + _WGS84_BE2P * u * u * u, p - _WGS84_AE2 * v * v * v))
    lon = np.degrees(np.arctan2(y, x))

    # The Bowring estimate becomes ambiguous deep inside the Earth.
    # Bracket only those points, preserving vector operations on tracks.
    interior = (p < 0.5 * _WGS84_A) & (np.abs(z) < 0.5 * _WGS84_A) & (z != 0) & (p != 0)
    for i in np.flatnonzero(interior):
        lat.flat[i] = _interior_latitude(p.flat[i], z.flat[i])

    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.sin(lat)
        c = np.cos(lat)
        d = 1.0 - _WGS84_E2 * s * s
        root = np.sqrt(d)
        alt = p * c + z * s - _WGS84_A * root
        n = _WGS84_A / root
        m = n * (1.0 - _WGS84_E2) / d
        lat += (z * c - p * s + _WGS84_E2 * n * s * c) / (m + alt)
        lat = np.degrees(lat)
    if np.any(z == 0):
        lat = np.where(z == 0, 0.0, lat)
        alt = np.where(z == 0, p - _WGS84_A, alt)
    if np.any(p == 0):
        lat = np.where(p == 0, np.where(z > 0, 90.0, -90.0), lat)
        alt = np.where(p == 0, np.abs(z) - _WGS84_B, alt)
    if finite.all():
        return np.asarray(lat), np.asarray(lon), np.asarray(alt)
    return (
        np.where(finite, lat, np.nan),
        np.where(finite, lon, np.nan),
        np.where(finite, alt, np.nan),
    )


@overload
def ecef_to_lla(x: float, y: float, z: float) -> tuple[float, float, float]: ...


@overload
def ecef_to_lla(x: np.ndarray, y: Any, z: Any) -> _ArrayCoordinates: ...


@overload
def ecef_to_lla(x: Any, y: np.ndarray, z: Any) -> _ArrayCoordinates: ...


@overload
def ecef_to_lla(x: Any, y: Any, z: np.ndarray) -> _ArrayCoordinates: ...


def ecef_to_lla(x, y, z) -> tuple[float, float, float] | _ArrayCoordinates:
    """Convert WGS-84 ECEF metres to geodetic latitude, longitude and height.

    Angles are in degrees and ellipsoidal height is in metres. The
    geocentre retains the historical south-pole convention. A non-finite
    coordinate produces three NaNs. Scalar inputs give three floats.
    Array inputs broadcast together and return three arrays of that
    shape. For an ``(n, 3)`` track use ``lat, lon, h = ecef_to_lla(*xyz.T)``.

    Start with Bowring's latitude, project height onto the ellipsoid
    normal and refine latitude with one Newton step. This avoids dividing
    by cos(latitude) near the poles and improves orbital-height accuracy.
    """
    if not (isinstance(x, _SCALARS) and isinstance(y, _SCALARS) and isinstance(z, _SCALARS)):
        return _transform_coordinates(_ecef_to_lla_arrays, x, y, z)
    x, y, z = float(x), float(y), float(z)
    p = math.hypot(x, y)
    if not (math.isfinite(p) and math.isfinite(z)):
        return math.nan, math.nan, math.nan
    lon = math.degrees(math.atan2(y, x))
    if p == 0:
        return (90.0 if z > 0 else -90.0), lon, abs(z) - _WGS84_B
    if z == 0:
        return 0.0, lon, p - _WGS84_A
    if p < 0.5 * _WGS84_A and abs(z) < 0.5 * _WGS84_A:
        lat = _interior_latitude(p, z)
    else:
        theta = math.atan2(z, p * (1.0 - _WGS84_F))
        u, v = math.sin(theta), math.cos(theta)
        lat = math.atan2(z + _WGS84_BE2P * u * u * u, p - _WGS84_AE2 * v * v * v)
    s, c = math.sin(lat), math.cos(lat)
    d = 1.0 - _WGS84_E2 * s * s
    root = math.sqrt(d)
    alt = p * c + z * s - _WGS84_A * root
    # The derivative of the northward displacement is -(M + height),
    # where M is the meridional radius of curvature.
    n = _WGS84_A / root
    m = n * (1.0 - _WGS84_E2) / d
    if m + alt > 0.0:
        lat += (z * c - p * s + _WGS84_E2 * n * s * c) / (m + alt)
    return math.degrees(lat), lon, alt


def _lla_to_ecef_arrays(lat_deg, lon_deg, alt) -> _ArrayCoordinates:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    finite = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
    with np.errstate(invalid="ignore"):
        s = np.sin(lat)
        n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * s * s)
        radius = (n + alt) * np.cos(lat)
        x = radius * np.cos(lon)
        y = radius * np.sin(lon)
        z = (n * (1.0 - _WGS84_E2) + alt) * s
    if finite.all():
        return np.asarray(x), np.asarray(y), np.asarray(z)
    return np.where(finite, x, np.nan), np.where(finite, y, np.nan), np.where(finite, z, np.nan)


@overload
def lla_to_ecef(lat_deg: float, lon_deg: float, alt: float) -> tuple[float, float, float]: ...


@overload
def lla_to_ecef(lat_deg: np.ndarray, lon_deg: Any, alt: Any) -> _ArrayCoordinates: ...


@overload
def lla_to_ecef(lat_deg: Any, lon_deg: np.ndarray, alt: Any) -> _ArrayCoordinates: ...


@overload
def lla_to_ecef(lat_deg: Any, lon_deg: Any, alt: np.ndarray) -> _ArrayCoordinates: ...


def lla_to_ecef(lat_deg, lon_deg, alt) -> tuple[float, float, float] | _ArrayCoordinates:
    """Convert geodetic latitude, longitude and ellipsoidal height to WGS-84 XYZ.

    Angles are in degrees, height and XYZ in metres. Scalar inputs give
    three floats. Array inputs broadcast together and return three arrays.
    A non-finite input produces three NaNs at that location.
    """
    if not (
        isinstance(lat_deg, _SCALARS)
        and isinstance(lon_deg, _SCALARS)
        and isinstance(alt, _SCALARS)
    ):
        return _transform_coordinates(_lla_to_ecef_arrays, lat_deg, lon_deg, alt)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    height = float(alt)
    if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(height)):
        return math.nan, math.nan, math.nan
    s = math.sin(lat)
    n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * s * s)
    radius = (n + height) * math.cos(lat)
    z = (n * (1.0 - _WGS84_E2) + height) * s
    return radius * math.cos(lon), radius * math.sin(lon), z


def azimuth_elevation(
    rx_ecef: tuple[float, float, float] | np.ndarray,
    sv_ecef: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute azimuth and elevation (in degrees) from a receiver to one or
    more satellites.

    Parameters
    ----------
    rx_ecef:
        Receiver ECEF positions in meters, shape ``(..., 3)``. A fixed
        receiver has shape ``(3,)``. For an array of satellite positions
        of shape ``(time, sv, 3)``, pass a matching receiver track as
        ``track[:, None, :]``.
    sv_ecef:
        Satellite ECEF positions, shape ``(..., 3)`` in meters.

    Returns
    -------
    az, el : ndarray
        Azimuth and elevation in degrees, with the broadcast leading
        shape. Azimuth is measured clockwise from north [0, 360).
        Elevation is in [-90, 90]. Negative values are below the horizon.
        Non-finite coordinates give NaN for both angles.
    """
    rx = np.asarray(rx_ecef, dtype=float)
    sv = np.asarray(sv_ecef, dtype=float)
    if rx.shape[-1:] != (3,) or sv.shape[-1:] != (3,):
        raise ValueError("expected (..., 3) receiver and satellite ECEF coordinates")
    if rx.ndim > 1:
        sv, rx = np.broadcast_arrays(sv, rx)
        angles = np.empty((2, math.prod(sv.shape[:-1])))
        for rows, enu in _local_blocks(sv, rx, inverse=False):
            angles[0, rows], angles[1, rows], _ = _enu_angles(*enu.T)
            _wrap_north(angles[0, rows])
        return angles[0].reshape(sv.shape[:-1]), angles[1].reshape(sv.shape[:-1])
    lat_deg, lon_deg, _ = ecef_to_lla(rx[0], rx[1], rx[2])
    if not math.isfinite(lat_deg):
        rx = np.full(3, np.nan)
    rotation = _enu_rotation(math.radians(lat_deg), math.radians(lon_deg))
    azimuth, elevation, _ = _receiver_geometry(rx, _without_infinity(sv), rotation)
    return _wrap_north(azimuth), elevation


def _wrap_north(azimuth):
    """A tiny negative azimuth can round to 360 when shifted into a positive range."""
    if isinstance(azimuth, np.ndarray):
        azimuth[azimuth == 360.0] = 0.0
    elif azimuth == 360.0:
        return np.float64(0.0)
    return azimuth


def _without_infinity(xyz: np.ndarray) -> np.ndarray:
    """Prevent inf * 0 and plausible finite atan2 results from missing coordinates."""
    if xyz.ndim == 1:
        if math.isinf(xyz[0]) or math.isinf(xyz[1]) or math.isinf(xyz[2]):
            return np.full(3, np.nan)
        return xyz
    invalid = np.isinf(xyz)
    if np.count_nonzero(invalid):
        return np.where(invalid, np.nan, xyz)
    return xyz


_NO_OFFSET = np.empty(0)


def _enu_angles(east, north, up):
    """Local direction angles and horizontal distance for each vector."""
    horiz = np.hypot(east, north)
    el = np.degrees(np.arctan2(up, horiz))
    az = np.degrees(np.arctan2(east, north)) % 360.0
    return az, el, horiz


def _receiver_geometry(
    rx: np.ndarray, sv: np.ndarray, rotation: np.ndarray, offset_enu: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute local angles and optional antenna displacement along each sight line."""
    if (
        _native.receiver_geometry is not None
        and sv.ndim >= 2
        and sv.flags.aligned
        and rx.flags.aligned
        and rotation.flags.aligned
        and (offset_enu is None or offset_enu.flags.aligned)
    ):
        rows = _native.receiver_geometry(
            rx,
            sv if sv.ndim == 2 else sv.reshape(-1, 3),
            rotation,
            _NO_OFFSET if offset_enu is None else offset_enu,
        )
        if sv.ndim > 2:
            rows = rows.reshape((rows.shape[0], *sv.shape[:-1]))
        return rows[0], rows[1], None if offset_enu is None else rows[2]

    enu = (sv - rx) @ rotation.T
    east, north, up = enu[..., 0], enu[..., 1], enu[..., 2]
    az, el, horiz = _enu_angles(east, north, up)
    if offset_enu is None:
        return az, el, None
    # Dot with the local unit vector directly. This is the projection
    # onto (sin az cos el, cos az cos el, sin el) without reconstructing it.
    length = np.hypot(horiz, up)
    projection = np.divide(
        enu @ offset_enu,
        length,
        out=np.full_like(length, offset_enu[1]),
        where=length != 0,
    )
    return az, el, projection


_DOP_NAMES = ("GDOP", "PDOP", "HDOP", "VDOP", "TDOP")
_DOP_BLOCK_LINKS = 32_768


def _dop_block(sv: np.ndarray, rx: np.ndarray, rotation: np.ndarray, min_up: float) -> np.ndarray:
    """Obtain the diagonal of (G.T @ G)^-1 without forming normal equations."""
    if _native.dop_qr is not None and sv.flags.aligned and rx.flags.aligned:
        single = sv.ndim == 2
        values = _native.dop_qr(
            sv[None] if single else sv,
            rx[None] if rx.ndim == 1 else rx,
            rotation[None] if rotation.ndim == 2 else rotation,
            min_up,
        )
        if values is not None:
            return values[0] if single else values
        # Marginal QR pivots require the full singular values below.
    if sv.shape[-2] < 4:
        return np.full((*sv.shape[:-2], 5), np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        delta = sv - rx[..., None, :]
        length = np.hypot(np.hypot(delta[..., 0], delta[..., 1]), delta[..., 2])
        enu = (delta / length[..., None]) @ rotation.swapaxes(-1, -2)
    valid = np.isfinite(enu).all(axis=-1) & (sv != 0).any(axis=-1) & (enu[..., 2] >= min_up)
    # A zero design row contributes no information and permits an entire
    # block to use a single batched SVD despite different visible sets.
    design = np.ones((*sv.shape[:-1], 4))
    design[..., :3] = enu
    design[~valid] = 0
    _, singular, right = np.linalg.svd(design, full_matrices=False)
    count = np.count_nonzero(valid, axis=-1)
    independent = (count >= 4) & (
        singular[..., -1] > singular[..., 0] * np.finfo(float).eps * count
    )
    # For G = U S V.T, the variance of each parameter is the squared
    # norm of the corresponding row of V S^-1. Lengths are nonnegative
    # even for nearly coplanar geometry.
    scale = np.where(independent[..., None], singular, np.nan)
    variance = np.square(right / scale[..., None]).sum(axis=-2)
    up, clock = variance[..., 2], variance[..., 3]
    horizontal = variance[..., 0] + variance[..., 1]
    position = horizontal + up
    return np.sqrt(np.stack((position + clock, position, horizontal, up, clock), axis=-1))


def _dop_frame(rx: np.ndarray) -> np.ndarray:
    """Local frame for one fixed receiver or a block of moving receivers."""
    if rx.ndim == 1:
        lat, lon, _ = ecef_to_lla(*rx)
        return _enu_rotation(math.radians(lat), math.radians(lon))
    latitudes, longitudes, _ = ecef_to_lla(rx[:, 0], rx[:, 1], rx[:, 2])
    phi, lam = np.radians(latitudes), np.radians(longitudes)
    sp, cp = np.sin(phi), np.cos(phi)
    sl, cl = np.sin(lam), np.cos(lam)
    return np.stack(
        (-sl, cl, np.zeros_like(phi), -sp * cl, -sp * sl, cp, cp * cl, cp * sl, sp),
        axis=-1,
    ).reshape(-1, 3, 3)


def dop(
    sv_ecef: np.ndarray,
    rx_ecef: tuple[float, float, float] | np.ndarray,
    *,
    elevation_mask_deg: float | None = None,
) -> dict[str, float] | dict[str, np.ndarray]:
    """Compute unweighted dilution of precision for a common receiver clock.

    Parameters
    ----------
    sv_ecef:
        Satellite ECEF positions in metres, shape ``(..., n_sv, 3)``.
        Non-finite positions, SP3 zero triplets and zero-length links are ignored.
    rx_ecef:
        Fixed receiver ECEF coordinates in metres, shape ``(3,)``, or
        moving receiver positions, shape ``(..., 3)``. Leading dimensions
        broadcast against the leading dimensions of the satellite array.
    elevation_mask_deg:
        Optional minimum elevation between -90 and 90 degrees. With
        no mask all valid directions contribute, including below the horizon.

    Returns
    -------
    dict
        Dimensionless ``GDOP``, ``PDOP``, ``HDOP``, ``VDOP`` and ``TDOP``
        for geometry, position, horizontal, vertical and clock uncertainty.
        A single epoch returns floats. A track returns arrays with the
        broadcast leading dimensions. All five values are NaN at epochs
        with fewer than four independent directions. Separate constellation
        clock offsets are not estimated.

    Examples
    --------
    To study a day's sky coverage at one station, pass the SP3 positions
    in metres with dimensions ``(time, sv, ECEF)`` and impose a horizon mask::

        sky = dop(positions_m, station_xyz_m, elevation_mask_deg=7)
        visible_hours = np.count_nonzero(np.isfinite(sky["PDOP"])) * interval_s / 3600
    """
    sv = np.asarray(sv_ecef, dtype=float)
    rx = np.asarray(rx_ecef, dtype=float)
    if sv.ndim < 2 or sv.shape[-1] != 3 or rx.shape[-1:] != (3,):
        raise ValueError("expected (..., n_sv, 3) satellite and (..., 3) receiver ECEF coordinates")
    min_up = -math.inf
    if elevation_mask_deg is not None:
        if (
            isinstance(elevation_mask_deg, bool)
            or not isinstance(elevation_mask_deg, _SCALARS)
            or not -90 <= elevation_mask_deg <= 90
        ):
            raise ValueError("elevation_mask_deg must be finite and between -90 and 90 degrees")
        if elevation_mask_deg > -90:
            # Keep the cutoff inclusive after ECEF normalization and
            # rotation, each of which can introduce a few rounding bits.
            min_up = math.sin(math.radians(elevation_mask_deg)) - 8 * math.ulp(1.0)
    fixed = rx.ndim == 1
    rotation = _dop_frame(rx) if fixed else None
    if sv.ndim == 2 and rotation is not None:
        values = _dop_block(sv, rx, rotation, min_up)
        return dict(zip(_DOP_NAMES, values.tolist(), strict=True))

    shape = np.broadcast_shapes(sv.shape[:-2], rx.shape[:-1])
    sv = np.broadcast_to(sv, (*shape, *sv.shape[-2:]))
    if not fixed:
        rx = np.broadcast_to(rx, (*shape, 3))
    size = math.prod(shape)
    result = np.empty((size, 5))
    block = max(1, _DOP_BLOCK_LINKS // max(1, sv.shape[-2]))
    # Avoid flattening a broadcast or transposed grid, which could first
    # materialize all stations and epochs. Gather only the current block.
    for start in range(0, size, block):
        stop = min(start + block, size)
        index: tuple[slice, ...] | tuple[np.ndarray, ...]
        if len(shape) == 1:
            index = (slice(start, stop),)
        else:
            index = np.unravel_index(np.arange(start, stop), shape)
        receivers = rx if fixed else rx[index]
        frame = rotation if rotation is not None else _dop_frame(receivers)
        result[start:stop] = _dop_block(sv[index], receivers, frame, min_up)
    return dict(zip(_DOP_NAMES, result.T.reshape(5, *shape), strict=True))


_Coefficients = tuple[float, float, float, float]


def _klobuchar_coefficients(values) -> _Coefficients:
    try:
        a, b, c, d = map(float, values)
    except (TypeError, ValueError) as exc:
        raise ValueError("expected four Klobuchar coefficients per set") from exc
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c) and math.isfinite(d)):
        raise ValueError("Klobuchar coefficients must be finite")
    return a, b, c, d


def _klobuchar_scalar(
    alpha: _Coefficients,
    beta: _Coefficients,
    lat: float,
    lon: float,
    azimuth: float,
    elevation: float,
    sow: float,
) -> float:
    if not (
        -90.0 <= lat <= 90.0
        and 0.0 <= elevation <= 90.0
        and math.isfinite(lon)
        and math.isfinite(azimuth)
        and math.isfinite(sow)
    ):
        return math.nan

    # IS-GPS-200 §20.3.3.5.2.5. The subionospheric point and geomagnetic
    # latitude are in semicircles. Trigonometric arguments are in radians.
    el = elevation / 180.0
    az = math.radians(azimuth)
    psi = 0.0137 / (el + 0.11) - 0.022
    phi = max(-0.416, min(0.416, lat / 180.0 + psi * math.cos(az)))
    lam = lon / 180.0 + psi * math.sin(az) / math.cos(phi * math.pi)
    phi += 0.064 * math.cos((lam - 1.617) * math.pi)
    local = (43_200.0 * lam + sow) % 86_400.0

    a, b, c, d = alpha
    amp = a + phi * (b + phi * (c + phi * d))
    a, b, c, d = beta
    period = a + phi * (b + phi * (c + phi * d))
    phase = math.tau * (local - 50_400.0) / max(72_000.0, period)
    delay = 5e-9
    if abs(phase) < 1.57 and amp > 0:
        square = phase * phase
        delay += amp * (1.0 + square * (-0.5 + square / 24.0))
    obliquity = 1.0 + 16.0 * (0.53 - el) ** 3
    return 299_792_458.0 * obliquity * delay


def _klobuchar_block(alpha, beta, lat, lon, azimuth, elevation, sow) -> np.ndarray:
    valid = (
        (np.abs(lat) <= 90)
        & (elevation >= 0)
        & (elevation <= 90)
        & np.isfinite(lon)
        & np.isfinite(azimuth)
        & np.isfinite(sow)
    )
    # Missing or below-horizon samples can produce undefined intermediate
    # values (e.g. the earth-centred angle at -19.8 degrees). Mask them last.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        el = elevation / 180.0
        az = np.radians(azimuth)
        psi = 0.0137 / (el + 0.11) - 0.022
        phi = np.clip(lat / 180.0 + psi * np.cos(az), -0.416, 0.416)
        lam = lon / 180.0 + psi * np.sin(az) / np.cos(phi * math.pi)
        phi += 0.064 * np.cos((lam - 1.617) * math.pi)
        local = (43_200.0 * lam + sow) % 86_400.0

        a, b, c, d = alpha
        amp = a + phi * (b + phi * (c + phi * d))
        a, b, c, d = beta
        period = a + phi * (b + phi * (c + phi * d))
        phase = math.tau * (local - 50_400.0) / np.maximum(72_000.0, period)
        square = phase * phase
        extra = amp * (1.0 + square * (-0.5 + square / 24.0))
        delay = 5e-9 + np.where((np.abs(phase) < 1.57) & (amp > 0), extra, 0.0)
        obliquity = 1.0 + 16.0 * (0.53 - el) ** 3
        return np.where(valid, 299_792_458.0 * obliquity * delay, np.nan)


def _klobuchar_epoch(alpha, beta, lat, lon, azimuth, elevation, sow) -> np.ndarray:
    """One receiver and time with short, equal-length angle vectors."""
    if _native.klobuchar_epoch is not None and azimuth.flags.aligned and elevation.flags.aligned:
        return _native.klobuchar_epoch(alpha, beta, lat, lon, azimuth, elevation, sow)
    return np.array(
        [
            _klobuchar_scalar(alpha, beta, lat, lon, az, el, sow)
            for az, el in zip(azimuth.tolist(), elevation.tolist(), strict=True)
        ]
    )


_Samples = float | np.ndarray


def klobuchar(
    alpha: _Coefficients,
    beta: _Coefficients,
    rx_lla: tuple[_Samples, _Samples, _Samples] | np.ndarray,
    sv_az_deg: _Samples,
    sv_el_deg: _Samples,
    gps_sec: _Samples,
) -> float | np.ndarray:
    """GPS broadcast Klobuchar ionospheric delay in metres at L1.

    Parameters
    ----------
    alpha, beta:
        Four finite coefficients each from the GPS NAV header
        (``ION ALPHA`` and ``ION BETA``, or ``GPSA`` and ``GPSB``).
        All-zero coefficients retain the five-nanosecond zenith delay term.
    rx_lla:
        Receiver geodetic position ``(lat_deg, lon_deg, alt_m)``. Supply
        a tuple of scalars or arrays, as returned by ``ecef_to_lla``,
        or an array with the three components along its final axis.
        The Klobuchar model does not use altitude.
    sv_az_deg, sv_el_deg:
        Satellite azimuth and elevation in degrees at the receiver.
    gps_sec:
        GPS seconds of week at observation time.

    Returns
    -------
    float or ndarray
        Delay to subtract from a code measurement. Invalid latitude,
        elevation outside 0 to 90 degrees or a non-finite angle or time
        gives NaN. Latitude, longitude, azimuth, elevation and time
        broadcast together. For angles of shape ``(epochs, satellites)``
        supply times as ``sow[:, None]`` and a fixed receiver or a track
        of shape ``(epochs, 1, 3)``.
    """
    alpha = _klobuchar_coefficients(alpha)
    beta = _klobuchar_coefficients(beta)
    if isinstance(rx_lla, np.ndarray) and rx_lla.shape[-1:] != (3,):
        raise ValueError("receiver coordinates need a final axis of length 3")
    lat: _Samples
    lon: _Samples
    if isinstance(rx_lla, np.ndarray) and rx_lla.ndim > 1:
        lat, lon = rx_lla[..., 0], rx_lla[..., 1]
    else:
        lat, lon = rx_lla[0], rx_lla[1]
    if isinstance(lat, _SCALARS) and isinstance(lon, _SCALARS) and isinstance(gps_sec, _SCALARS):
        if isinstance(sv_az_deg, _SCALARS) and isinstance(sv_el_deg, _SCALARS):
            return _klobuchar_scalar(
                alpha,
                beta,
                float(lat),
                float(lon),
                float(sv_az_deg),
                float(sv_el_deg),
                float(gps_sec),
            )
        # For one typical epoch the NumPy expression setup costs much
        # more than the actual arithmetic for the visible satellites.
        az, el = np.asarray(sv_az_deg, dtype=float), np.asarray(sv_el_deg, dtype=float)
        if az.ndim == 1 and az.size <= 64 and az.shape == el.shape:
            return _klobuchar_epoch(alpha, beta, float(lat), float(lon), az, el, float(gps_sec))

    samples = (lat, lon, sv_az_deg, sv_el_deg, gps_sec)
    inputs = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in samples))
    block_size = 16_384
    if inputs[0].size <= block_size:
        return _klobuchar_block(alpha, beta, *inputs)

    # Retain the output grid only. Orbit or receiver inputs can broadcast
    # across millions of station, epoch and satellite combinations.
    result = np.empty(inputs[0].size)
    start = 0
    for block in np.nditer(
        inputs, flags=["buffered", "external_loop"], order="C", buffersize=block_size
    ):
        end = start + block[0].size
        result[start:end] = _klobuchar_block(alpha, beta, *block)
        start = end
    return result.reshape(inputs[0].shape)


def standard_atmosphere(
    altitude_m: float,
) -> tuple[float, float, float]:
    """Return ICAO standard atmosphere (T_kelvin, P_hPa, e_water_hPa) at altitude.

    Parameters
    ----------
    altitude_m:
        Geodetic altitude in meters.

    Returns
    -------
    T, P, e:
        Temperature in Kelvin, pressure in hPa, partial water-vapour
        pressure in hPa. The water-vapour estimate is a coarse 50%-RH
        default at the surface temperature.
    """
    # Standard atmosphere lapse: T = T0 - 6.5e-3 * h, P = P0 * (T/T0)^5.26
    T0, P0 = 288.15, 1013.25
    T = T0 - 6.5e-3 * altitude_m
    P = P0 * (T / T0) ** 5.2561
    # 50% RH saturation vapour pressure (Magnus formula).
    es = 6.11 * 10 ** ((7.5 * (T - 273.15)) / (T - 35.85))
    e = 0.5 * es
    return T, P, e


def _troposphere_mask(requested: float, apply_tropo: bool) -> float:
    """Apply a lower bound for ground observations with tropospheric modelling.

    Niell (1996) describes data down to 3 degrees. The classical slant
    formula can even change sign closer to the horizon. An explicit
    negative cutoff in PPP retains synthetic, non-terrestrial geometry.
    """
    return max(float(requested), 3.0) if apply_tropo and requested >= 0 else float(requested)


def _mapping_days(times: np.ndarray, *, vienna: bool) -> np.ndarray:
    """Supply the fractional day argument on the observation GPS time scale."""
    dates = times.astype("datetime64[D]")
    fraction = (times - dates) / np.timedelta64(1, "D")
    # Niell uses the calendar day of year. TU Wien vmf1_ht.f instead
    # keeps a continuous seasonal cycle starting at MJD 44239.
    if vienna:
        days = dates - np.datetime64("1980-01-01")
    else:
        days = dates - dates.astype("datetime64[Y]")
    return days.astype(float) + 1.0 + fraction


def _zenith_hydrostatic_delay(pressure_hpa: float, lat_deg: float, altitude_m: float) -> float:
    """Saastamoinen hydrostatic delay in metres with the Davis gravity correction."""
    gravity = 1.0 - 0.00266 * math.cos(2 * math.radians(lat_deg)) - 0.00028e-3 * altitude_m
    return 0.0022768 * float(pressure_hpa) / gravity


# Niell (1996), tables 3 and 4, at 15, 30, 45, 60 and 75 degrees.
# Three hydrostatic means, three seasonal amplitudes and three wet terms.
_NIELL = np.array(
    [
        [1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3],
        [2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3],
        [62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3],
        [0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5],
        [0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5],
        [0.0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5],
        [5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4],
        [1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3],
        [4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2],
    ]
).T.tolist()
# Per interval, the difference between adjacent latitude rows supplies
# all nine slopes. Keep the small rows as Python floats for scalar queries.
_NIELL_STEPS = np.diff(_NIELL, axis=0).tolist()


def _mapping_pair(
    el_deg: float | np.ndarray,
    altitude_m: float,
    dry: tuple[float, float, float],
    wet: tuple[float, float, float],
) -> tuple[Any, Any]:
    """Evaluate the two mapping functions and Niell's height correction."""
    sine: float | np.ndarray
    # Most calls pass one Python angle or a vector for a station epoch.
    # Preserve NumPy's scalar handling for other numeric types.
    scalar = isinstance(el_deg, float) or (
        not isinstance(el_deg, np.ndarray) and np.isscalar(el_deg)
    )
    if scalar:
        if el_deg <= 0:
            return math.inf, math.inf
        sine = math.sin(math.radians(float(el_deg)))
    else:
        angles = np.asarray(el_deg, dtype=float)
        if _native.troposphere_mapping is not None:
            if angles.ndim == 1:
                factors = _native.troposphere_mapping(angles, altitude_m, *dry, *wet)
                return factors[0], factors[1]
            factors = _native.troposphere_mapping(angles.reshape(-1), altitude_m, *dry, *wet)
            return factors[0].reshape(angles.shape), factors[1].reshape(angles.shape)
        hidden = angles <= 0
        sine = np.sin(np.deg2rad(angles))
        # Use a safe placeholder in both continued fractions.
        sine = np.where(hidden, 1.0, sine)

    def mapping(a: float, b: float, c: float) -> Any:
        return (1 + a / (1 + b / (1 + c))) / (sine + a / (sine + b / (sine + c)))

    dm = 1 / sine - mapping(2.53e-5, 5.49e-3, 1.14e-3)
    m_h = mapping(*dry) + dm * (altitude_m / 1000.0)
    m_w = mapping(*wet)
    if scalar:
        return float(m_h), float(m_w)
    return np.where(hidden, np.inf, m_h), np.where(hidden, np.inf, m_w)


@overload
def niell_mapping(
    el_deg: float,
    lat_deg: float,
    altitude_m: float,
    doy: float,
) -> tuple[float, float]: ...


@overload
def niell_mapping(
    el_deg: np.ndarray,
    lat_deg: float,
    altitude_m: float,
    doy: float,
) -> tuple[np.ndarray, np.ndarray]: ...


def niell_mapping(
    el_deg: float | np.ndarray,
    lat_deg: float,
    altitude_m: float,
    doy: float,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Niell (1996) hydrostatic + wet mapping functions.

    Parameters
    ----------
    el_deg:
        One elevation in degrees or an array of elevations at this
        station. Each result has the same shape as the input.
    lat_deg:
        Receiver latitude in degrees.
    altitude_m:
        Receiver altitude in meters above sea level.
    doy:
        Fractional day of year, starting at 1 on January 1 at midnight.
        Used for seasonal interpolation of the hydrostatic coefficients.

    Returns
    -------
    m_dry, m_wet : float or ndarray
        Dimensionless mapping factors. Multiply zenith dry/wet delays by
        these to get slant delays. Returns ``(inf, inf)`` at or below the
        horizon.

    Notes
    -----
    Implements the Niell Mapping Function (NMF) as published in
    A. Niell, "Global mapping functions for the atmosphere delay at
    radio wavelengths", JGR 101 (B2), 1996. Independent of any external
    weather grid, accurate to ~few mm at zenith and a few cm at el=5°.
    """
    # Interpolate all nine coefficients once per station instead of
    # repeatedly allocating and searching the same five-point grid.
    if not math.isfinite(lat_deg):
        raise ValueError("receiver latitude must be finite")
    bin_pos = min(max(abs(float(lat_deg)) / 15.0 - 1, 0.0), 4.0)
    lower = min(int(bin_pos), 3)
    weight = bin_pos - lower
    row = _NIELL[lower]
    step = _NIELL_STEPS[lower]
    phase = (doy - 28) / 365.25 * math.tau
    season = math.cos(phase) * (-1 if lat_deg < 0 else 1)
    # Apply the seasonal amplitudes in columns 3 to 5 only to the dry part.
    dry = (
        row[0] + weight * step[0] - season * (row[3] + weight * step[3]),
        row[1] + weight * step[1] - season * (row[4] + weight * step[4]),
        row[2] + weight * step[2] - season * (row[5] + weight * step[5]),
    )
    wet = row[6] + weight * step[6], row[7] + weight * step[7], row[8] + weight * step[8]
    return _mapping_pair(el_deg, altitude_m, dry, wet)


@overload
def vmf1(
    a_h: float,
    a_w: float,
    el_deg: float,
    lat_deg: float,
    altitude_m: float,
    doy: float,
) -> tuple[float, float]: ...


@overload
def vmf1(
    a_h: float,
    a_w: float,
    el_deg: np.ndarray,
    lat_deg: float,
    altitude_m: float,
    doy: float,
) -> tuple[np.ndarray, np.ndarray]: ...


def vmf1(
    a_h: float,
    a_w: float,
    el_deg: float | np.ndarray,
    lat_deg: float,
    altitude_m: float,
    doy: float,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Vienna Mapping Function 1 (Boehm 2006) hydrostatic + wet mapping.

    Parameters
    ----------
    a_h, a_w:
        Hydrostatic and wet ``a`` coefficients at the receiver, typically
        from :func:`rinexpy.gpt2w` or the official VMF1 grid file.
    el_deg:
        One elevation in degrees or an array of elevations at this
        station. Each result has the same shape as the input.
    lat_deg:
        Receiver latitude in degrees (used in the seasonal ``c_h`` term).
    altitude_m:
        Receiver ellipsoidal height in meters (height correction
        for the hydrostatic mapping).
    doy:
        Fractional day number for the seasonal term in ``c_h``. For TU Wien
        gridded VMF1 use ``MJD - 44239 + 1`` as in ``vmf1_ht.f``. A calendar
        day of year is accepted as an approximation.

    Returns
    -------
    m_h, m_w : float or ndarray
        Dimensionless mapping factors. Multiply zenith dry/wet delays
        by these to get slant delays. Returns ``(inf, inf)`` at or
        below the horizon.

    Notes
    -----
    VMF1 is the IGS standard for cm-precision tropospheric correction.
    The ``a`` coefficients are time-varying and location-specific (use
    GPT2w empirical or VMF1 grid product); ``b``/``c`` coefficients are
    global constants except for the latitudinal+seasonal ``c_h`` term
    (Boehm et al., 2006, eq. 4-7).
    """
    # Latitudinal + seasonal c_h (eq. 7).
    if lat_deg < 0:
        psi = math.pi
        c10_h = 0.002
        c11_h = 0.007
    else:
        psi = 0.0
        c10_h = 0.001
        c11_h = 0.005
    c0_h = 0.062
    cos_phase = math.cos((doy - 28) / 365.25 * math.tau + psi)
    c_h = c0_h + ((cos_phase + 1) * c11_h / 2 + c10_h) * (1 - math.cos(math.radians(lat_deg)))

    return _mapping_pair(el_deg, altitude_m, (a_h, 0.0029, c_h), (a_w, 0.00146, 0.04391))


def _slant_delay(elevation: float, zenith: float) -> float:
    if elevation <= 0:
        return math.inf
    if not math.isfinite(elevation):
        return math.nan
    z = math.radians(90.0 - elevation)
    tangent = math.tan(z)
    return 0.002277 / math.cos(z) * (zenith - tangent * tangent)


@overload
def saastamoinen(
    el_deg: float,
    altitude_m: float,
    *,
    pressure_hpa: float | None = None,
    temperature_k: float | None = None,
    humidity_e_hpa: float | None = None,
) -> float: ...


@overload
def saastamoinen(
    el_deg: np.ndarray,
    altitude_m: float,
    *,
    pressure_hpa: float | None = None,
    temperature_k: float | None = None,
    humidity_e_hpa: float | None = None,
) -> np.ndarray: ...


def saastamoinen(
    el_deg: float | np.ndarray,
    altitude_m: float,
    *,
    pressure_hpa: float | None = None,
    temperature_k: float | None = None,
    humidity_e_hpa: float | None = None,
) -> float | np.ndarray:
    """Saastamoinen tropospheric delay model in meters.

    Parameters
    ----------
    el_deg:
        One elevation in degrees or an array of elevations at this
        station. Each result has the same shape as the input.
    altitude_m:
        Receiver altitude in meters above the WGS-84 ellipsoid.
    pressure_hpa, temperature_k, humidity_e_hpa:
        Surface pressure (hPa), temperature (K), and partial water-vapour
        pressure (hPa). Any unspecified value is filled from
        :func:`standard_atmosphere` at ``altitude_m``.

    Returns
    -------
    float or ndarray
        Slant tropospheric delay in meters. Returns ``inf`` for elevations
        at or below the horizon.

    Notes
    -----
    Implements the classical Saastamoinen (1972) wet+dry slant model:

        d = (0.002277 / cos z) * [P + (1255/T + 0.05) * e - tan^2 z]

    Here z = 90 - el. Near the horizon the tangent term can dominate
    pressure and produce a negative, unphysical delay. This function
    evaluates the classical expression directly. The positioning drivers
    apply their own elevation cutoffs.
    """
    t0, p0, e0 = standard_atmosphere(altitude_m)
    pressure = pressure_hpa if pressure_hpa is not None else p0
    temperature = temperature_k if temperature_k is not None else t0
    vapor = humidity_e_hpa if humidity_e_hpa is not None else e0
    zenith = pressure + (1255.0 / temperature + 0.05) * vapor
    if isinstance(el_deg, _SCALARS):
        return _slant_delay(float(el_deg), float(zenith))
    angles = np.asarray(el_deg, dtype=float)
    if angles.ndim == 1 and isinstance(zenith, _SCALARS):
        if _native.saastamoinen_slant is not None and angles.flags.aligned:
            return _native.saastamoinen_slant(angles, float(zenith))
        if angles.size <= 20:
            coefficient = float(zenith)
            return np.array([_slant_delay(el, coefficient) for el in angles.tolist()])
    z = np.deg2rad(np.where(np.isfinite(angles), 90.0 - angles, np.nan))
    delays = 0.002277 / np.cos(z) * (zenith - np.tan(z) ** 2)
    return np.where(angles <= 0, np.inf, delays)


def _enu_rotation(lat_rad: float, lon_rad: float) -> np.ndarray:
    """ECEF -> ENU rotation matrix at the given geodetic lat/lon."""
    sl, cl = math.sin(lat_rad), math.cos(lat_rad)
    sg, cg = math.sin(lon_rad), math.cos(lon_rad)
    return np.array(
        [
            [-sg, cg, 0.0],
            [-sl * cg, -sl * sg, cl],
            [cl * cg, cl * sg, sl],
        ]
    )


def _local_vectors(points, ref_ecef, *, inverse: bool) -> np.ndarray:
    """Transform positions or displacements in broadcast receiver frames."""
    ref = np.asarray(ref_ecef, dtype=float)
    xyz = np.asarray(points, dtype=float)
    if ref.shape[-1:] != (3,):
        raise ValueError(f"ref_ecef must have shape (..., 3), got {ref.shape}")
    if xyz.shape[-1:] != (3,):
        name = "enu" if inverse else "target_ecef"
        raise ValueError(f"{name} must have shape (..., 3), got {xyz.shape}")
    if ref.ndim == 1:
        lat, lon, _ = ecef_to_lla(ref[0], ref[1], ref[2])
        if not math.isfinite(lat):
            return np.full(xyz.shape, np.nan)
        rotation = _enu_rotation(math.radians(lat), math.radians(lon))
        if (
            xyz.size >= 3 * 256
            and _native.rotate_enu is not None
            and xyz.flags.c_contiguous
            and xyz.flags.aligned
            and ref.flags.aligned
        ):
            return _native.rotate_enu(
                xyz.reshape(1, -1, 3), ref[None, :], rotation[None, :, :], inverse
            ).reshape(xyz.shape)
        xyz = _without_infinity(xyz)
        if inverse:
            result = xyz @ rotation
            result += ref
            return result
        # Subtract before rotating to preserve short baselines.
        return (xyz - ref) @ rotation.T

    xyz, ref = np.broadcast_arrays(xyz, ref)
    result = np.empty((math.prod(xyz.shape[:-1]), 3))
    for rows, values in _local_blocks(xyz, ref, inverse=inverse):
        if values.size == result.size:
            return values.reshape(xyz.shape)
        result[rows] = values
    return result.reshape(xyz.shape)


_LOCAL_BLOCK_LINKS = 16_384


def _local_blocks(
    xyz: np.ndarray, ref: np.ndarray, *, inverse: bool
) -> Iterator[tuple[slice, np.ndarray]]:
    """Project broadcast positions without materializing entire intermediate tracks."""
    if not xyz.size:
        return
    # A (time, 1, 3) rover track and (time, sv, 3) satellite positions
    # share one rotation across every satellite at each epoch.
    grouped = ref.ndim > 2 and ref.strides[-2] == 0
    if grouped:
        ref = ref[..., 0, :]
    width = xyz.shape[-2] if grouped else 1
    shape = ref.shape[:-1]
    count = math.prod(shape)
    block = max(1, _LOCAL_BLOCK_LINKS // width)
    for start in range(0, count, block):
        stop = min(count, start + block)
        key: slice | tuple[np.ndarray, ...]
        if len(shape) == 1:
            key = slice(start, stop)
        else:
            # A broadcast grid may not have a contiguous flattened view.
            key = np.unravel_index(np.arange(start, stop), shape)
        origins = _without_infinity(ref[key])
        rotation = _dop_frame(origins)
        # A single station can also cover a full trajectory. In that
        # case block is one and we split the trajectory itself.
        for left in range(0, width, _LOCAL_BLOCK_LINKS):
            right = min(width, left + _LOCAL_BLOCK_LINKS)
            target = xyz[..., left:right, :] if grouped else xyz
            positions = target[key].reshape(stop - start, right - left, 3)
            if (
                positions.size >= 3 * 256
                and _native.rotate_enu is not None
                and positions.flags.c_contiguous
                and positions.flags.aligned
                and origins.flags.c_contiguous
                and origins.flags.aligned
            ):
                values = _native.rotate_enu(positions, origins, rotation, inverse)
            elif inverse:
                values = _without_infinity(positions) @ rotation
                values += origins[:, None, :]
            else:
                delta = _without_infinity(positions) - origins[:, None, :]
                values = delta @ rotation.swapaxes(1, 2)
            rows = slice(start * width + left, (stop - 1) * width + right)
            yield rows, values.reshape(-1, 3)


def ecef_to_enu(target_ecef, ref_ecef) -> np.ndarray:
    """Express ECEF positions as local east, north and up displacements.

    Both arguments are Cartesian coordinates in metres with shape
    ``(..., 3)``. Leading dimensions broadcast together. The result has
    the broadcast shape and gives the displacement from each WGS-84
    ``ref_ecef`` to the matching ``target_ecef`` in metres. Non-finite
    coordinates give three NaNs.

    For satellite positions with shape ``(time, sv, 3)`` and a receiver
    track with shape ``(time, 3)``, use
    ``ecef_to_enu(positions, track[:, None, :])``. A single receiver
    position with shape ``(3,)`` works for every target shape.
    """
    return _local_vectors(target_ecef, ref_ecef, inverse=False)


def enu_to_ecef(enu, ref_ecef) -> np.ndarray:
    """Convert local east, north and up displacements to ECEF positions.

    Inverse of :func:`ecef_to_enu`. The ``enu`` displacements and WGS-84
    ``ref_ecef`` positions are in metres with shape ``(..., 3)``. Leading
    dimensions broadcast together. The result has the broadcast shape
    and contains ECEF positions in metres. Non-finite coordinates give
    three NaNs.
    """
    return _local_vectors(enu, ref_ecef, inverse=True)


def _julian_date_utc(epoch) -> float:
    """Julian date (UTC) for a datetime / numpy.datetime64 / aware datetime."""
    from datetime import UTC

    if isinstance(epoch, np.datetime64):
        epoch = epoch.astype("datetime64[us]").tolist()
    if epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=UTC)
    epoch = epoch.astimezone(UTC)
    y = epoch.year
    m = epoch.month
    d = epoch.day + (epoch.hour + (epoch.minute + epoch.second / 60.0) / 60.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    A = y // 100
    B = 2 - A + A // 4
    import math

    return math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + B - 1524.5


def _gmst_rad(jd_ut1: float) -> float:
    """Greenwich Mean Sidereal Time (radians) at the given UT1 Julian date."""
    import math

    T = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * T * T
        - 6.2e-6 * T * T * T
    )
    return (gmst_sec / 86400.0 * 2.0 * math.pi) % (2.0 * math.pi)


def ecef_to_eci(pos_ecef, epoch, *, eop=None) -> np.ndarray:
    """Convert an ECEF position vector to ECI (TEME-style, low-precision).

    The transformation applied is

        v_ECI = R_z(-GMST(t_UT1)) @ W(t)^T @ v_ECEF

    where ``GMST(t_UT1)`` is the Greenwich Mean Sidereal Time at the
    UT1-corrected epoch and ``W(t)`` is the polar-motion rotation
    ``R_x(-y_p) R_y(-x_p)`` (only applied when ``eop`` is provided).

    Precision: sub-meter at the Earth surface without EOP, sub-cm with
    EOP. Note: this is the low-precision reduction; for sub-cm at GPS
    orbit altitudes precession and nutation also need to be applied
    (use an astronomy library for that).

    Parameters
    ----------
    pos_ecef:
        ``(3,)`` or ``(n, 3)`` ECEF position in meters.
    epoch:
        Observation epoch (``datetime`` or ``numpy.datetime64``).
    eop:
        Optional EOP dataset from :func:`rinexpy.eop.load_eop`. If
        provided, the UT1-UTC offset and polar-motion (x, y) at the
        epoch are applied; otherwise UT1 is assumed equal to UTC and
        polar motion is ignored.

    Returns
    -------
    ndarray
        ECI position, same shape as input.
    """
    import math

    pos = np.asarray(pos_ecef, dtype=float)
    jd_utc = _julian_date_utc(epoch)
    if eop is not None:
        from .eop import interp_eop

        e = interp_eop(eop, epoch)
        jd_ut1 = jd_utc + e["ut1_utc"] / 86400.0
        x_p = math.radians(e["x"] / 3600.0)
        y_p = math.radians(e["y"] / 3600.0)
    else:
        jd_ut1 = jd_utc
        x_p = 0.0
        y_p = 0.0
    gmst = _gmst_rad(jd_ut1)
    c, s = math.cos(gmst), math.sin(gmst)
    # Inverse of R_z(GMST) is R_z(-GMST) i.e. [[c, -s, 0], [s, c, 0]]
    R_eci_from_tirs = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    if x_p == 0.0 and y_p == 0.0:
        W_T = np.eye(3)
    else:
        # W^T = R_y(x_p) R_x(y_p), small rotations.
        cx, sx = math.cos(x_p), math.sin(x_p)
        cy, sy = math.cos(y_p), math.sin(y_p)
        Ry = np.array([[cx, 0.0, sx], [0.0, 1.0, 0.0], [-sx, 0.0, cx]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cy, -sy], [0.0, sy, cy]])
        W_T = Ry @ Rx
    M = R_eci_from_tirs @ W_T
    if pos.ndim == 1:
        if pos.shape != (3,):
            raise ValueError(f"pos_ecef must be (3,) or (n,3), got {pos.shape}")
        return M @ pos
    if pos.ndim == 2 and pos.shape[1] == 3:
        return (M @ pos.T).T
    raise ValueError(f"pos_ecef must be (3,) or (n,3), got {pos.shape}")


def eci_to_ecef(pos_eci, epoch, *, eop=None) -> np.ndarray:
    """Inverse of :func:`ecef_to_eci`.

    Same precision caveats apply.
    """
    import math

    pos = np.asarray(pos_eci, dtype=float)
    jd_utc = _julian_date_utc(epoch)
    if eop is not None:
        from .eop import interp_eop

        e = interp_eop(eop, epoch)
        jd_ut1 = jd_utc + e["ut1_utc"] / 86400.0
        x_p = math.radians(e["x"] / 3600.0)
        y_p = math.radians(e["y"] / 3600.0)
    else:
        jd_ut1 = jd_utc
        x_p = 0.0
        y_p = 0.0
    gmst = _gmst_rad(jd_ut1)
    c, s = math.cos(gmst), math.sin(gmst)
    R_tirs_from_eci = np.array(
        [
            [c, s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    if x_p == 0.0 and y_p == 0.0:
        W = np.eye(3)
    else:
        cx, sx = math.cos(x_p), math.sin(x_p)
        cy, sy = math.cos(y_p), math.sin(y_p)
        Ry = np.array([[cx, 0.0, -sx], [0.0, 1.0, 0.0], [sx, 0.0, cx]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cy, sy], [0.0, -sy, cy]])
        W = Rx @ Ry
    M = W @ R_tirs_from_eci
    if pos.ndim == 1:
        if pos.shape != (3,):
            raise ValueError(f"pos_eci must be (3,) or (n,3), got {pos.shape}")
        return M @ pos
    if pos.ndim == 2 and pos.shape[1] == 3:
        return (M @ pos.T).T
    raise ValueError(f"pos_eci must be (3,) or (n,3), got {pos.shape}")


def phase_wind_up_correction(
    sat_xhat,
    sat_yhat,
    rx_xhat,
    rx_yhat,
    los_rx_to_sat,
    *,
    previous_cycles: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Additive carrier phase wind-up correction in cycles (Wu et al. 1993).

    Add the returned value to the observed phase in cycles. Maintain one
    previous value per satellite and restart continuity after loss of
    lock. The equivalent range effect on a single frequency is this
    correction times the wavelength in metres.

    Parameters
    ----------
    sat_xhat, sat_yhat:
        Satellite body x and y axes in ECEF, shape ``(..., 3)``. The
        satellite z axis points toward Earth.
    rx_xhat, rx_yhat:
        Receiver antenna x and y axes in ECEF, shape ``(..., 3)``. Use
        north and west for the RTKLIB reference orientation. Rotating
        both receiver axes together changes the phase reference.
    los_rx_to_sat:
        Receiver-to-satellite vector in ECEF, shape ``(..., 3)``.
    previous_cycles:
        Last additive correction on each track. For a new arc use zero.
        A scalar broadcasts to all satellites.

    Returns
    -------
    float or ndarray
        Phase correction to add, with whole cycles chosen for continuity.
        Returns the previous value for undefined geometry. Batch axes are
        independent, so feed successive epochs in chronological order.

    Notes
    -----
    Wu's propagation direction points from transmitter to receiver.
    Here the input line of sight points the other way. This reverses
    both cross products and turns the modeled error into an additive
    correction. At a polarization null a co-oriented test antenna uses
    its projected x axis as the reference.
    """
    vectors = [
        np.asarray(v, dtype=float) for v in (sat_xhat, sat_yhat, rx_xhat, rx_yhat, los_rx_to_sat)
    ]
    if any(v.shape[-1:] != (3,) for v in vectors):
        raise ValueError("antenna axes and line of sight need three ECEF components")
    xs, ys, xr, yr, los = vectors
    norm = np.linalg.norm(los, axis=-1, keepdims=True)
    k = los / np.where(norm > 0, norm, 1.0)
    sat_projection = xs - k * np.sum(k * xs, axis=-1, keepdims=True)
    satellite = sat_projection + np.cross(k, ys)
    receiver = xr - k * np.sum(k * xr, axis=-1, keepdims=True) - np.cross(k, yr)
    satellite = np.where(
        np.sum(satellite**2, axis=-1, keepdims=True) < 1e-28, sat_projection, satellite
    )
    x = np.sum(satellite * receiver, axis=-1)
    y = np.sum(k * np.cross(satellite, receiver), axis=-1)
    fractional = np.arctan2(y, x) / math.tau
    previous = np.asarray(previous_cycles, dtype=float)
    continuous = fractional + np.rint(previous - fractional)
    valid = (norm[..., 0] > 0) & ((x != 0) | (y != 0)) & np.isfinite(fractional)
    result = np.where(valid, continuous, previous)
    return float(result) if result.ndim == 0 else result


__all__ = [
    "azimuth_elevation",
    "dop",
    "ecef_to_eci",
    "ecef_to_enu",
    "ecef_to_lla",
    "eci_to_ecef",
    "enu_to_ecef",
    "klobuchar",
    "lla_to_ecef",
    "niell_mapping",
    "phase_wind_up_correction",
    "saastamoinen",
    "standard_atmosphere",
    "vmf1",
]
