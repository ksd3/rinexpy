"""Optional ``rinexpy_native`` C++ extension dispatch.

This module is wholly optional. If ``rinexpy_native`` is not installed
(it ships as a separate compiled package), importing this module is
still safe — the public functions fall back to ``False`` /
``ImportError`` so callers can feature-test before dispatching.

The observation kernels decode fixed-width values with or without
the paired signal quality flags. Other kernels below accelerate the
positioning, interpolation and correction layers.

The fast path is **off by default** (the `rinexpy` install is
intentionally pure-Python). Opt in by either:

- installing the `rinexpy[native]` extra (which depends on
  ``rinexpy-native``) and calling ``rinexobs3(use_native=True)``;
- or setting ``RINEXPY_USE_NATIVE=1`` in the environment.
"""

from __future__ import annotations

import os

try:
    from rinexpy_native import decode_obs_batch as _decode_obs_batch

    _HAVE_NATIVE = True
except ImportError:  # pragma: no cover
    _HAVE_NATIVE = False
    _decode_obs_batch = None  # type: ignore[assignment]

try:
    from rinexpy_native import decode_obs_values as _decode_obs_values
except ImportError:  # pragma: no cover
    _decode_obs_values = None

try:
    from rinexpy_native import scan_clk_rows as scan_clk_rows
except ImportError:
    scan_clk_rows = None

try:
    from rinexpy_native import decode_clk_fields as decode_clk_fields
except ImportError:
    decode_clk_fields = None

try:
    from rinexpy_native import decode_sp3_fields as decode_sp3_fields
except ImportError:
    decode_sp3_fields = None

try:
    from rinexpy_native import format_obs_rows as format_obs_rows
except ImportError:
    format_obs_rows = None

try:
    from rinexpy_native import pack_obs3_rows as pack_obs3_rows
except ImportError:
    pack_obs3_rows = None


# Re-export the CRINEX kernels (small stateful classes) so the in-tree
# crinex.py decoder can use them via the canonical `_native` module.
try:
    from rinexpy_native import (  # type: ignore[attr-defined]
        CrinexChannel,
        CrinexSVDecoder,
        TextDiffState,
    )
except ImportError:  # pragma: no cover
    CrinexChannel = None  # type: ignore[assignment]
    CrinexSVDecoder = None  # type: ignore[assignment]
    TextDiffState = None  # type: ignore[assignment]

# crc24q was added in rinexpy-native >= 0.2.0; older wheels that only
# ship decode_obs_batch are still supported.
try:
    from rinexpy_native import crc24q as _crc24q  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _crc24q = None  # type: ignore[assignment]

# read_bits was added alongside crc24q.
try:
    from rinexpy_native import read_bits as _read_bits  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _read_bits = None  # type: ignore[assignment]

# Older kernels used the wrong covariance metric for correlated ambiguities.
try:
    from rinexpy_native import lambda_ils_reduced as _lambda_ils  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _lambda_ils = None  # type: ignore[assignment]

# Older MSM decoders consumed extra fields in five of the seven layouts.
try:
    from rinexpy_native import decode_msm_standard as _decode_msm  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _decode_msm = None  # type: ignore[assignment]

try:
    from rinexpy_native import decode_msm_message as decode_msm_message
except ImportError:
    decode_msm_message = None

try:
    from rinexpy_native._ext import _MsmTracks as MsmTracks
except ImportError:
    MsmTracks = None

# interpolate_sp3_lagrange follows decode_msm.
try:
    from rinexpy_native import (  # type: ignore[attr-defined]
        interpolate_sp3_lagrange as _interpolate_sp3_lagrange,
    )
except ImportError:  # pragma: no cover
    _interpolate_sp3_lagrange = None  # type: ignore[assignment]

try:
    from rinexpy_native import interpolate_ionex as _interpolate_ionex
except ImportError:  # Older wheels retain the NumPy interpolation path.
    _interpolate_ionex = None

try:
    from rinexpy_native import interpolate_ionex_sites as interpolate_ionex_sites
except ImportError:
    interpolate_ionex_sites = None

# GPS LNAV + BeiDou subframe decoders.
try:
    from rinexpy_native import (  # type: ignore[attr-defined]
        decode_beidou_d1_sf1 as _decode_beidou_d1_sf1,
        decode_beidou_d2_page1 as _decode_beidou_d2_page1,
        decode_lnav_subframe as _decode_lnav_subframe,
    )
except ImportError:  # pragma: no cover
    _decode_beidou_d1_sf1 = None  # type: ignore[assignment]
    _decode_beidou_d2_page1 = None  # type: ignore[assignment]
    _decode_lnav_subframe = None  # type: ignore[assignment]

# Generic Joseph-form scalar EKF update kernel.
try:
    from rinexpy_native import (  # type: ignore[attr-defined]
        kalman_scalar_update_sparse as _kalman_scalar_update_sparse,
    )
except ImportError:  # pragma: no cover
    _kalman_scalar_update_sparse = None  # type: ignore[assignment]

try:
    from rinexpy_native import kalman_correct_observations as kalman_correct_observations
except ImportError:
    kalman_correct_observations = None

# Older wheels provide only the scalar Joseph update.
try:
    from rinexpy_native import kalman_epoch_update as _kalman_epoch_update
except ImportError:  # pragma: no cover
    _kalman_epoch_update = None

try:
    from rinexpy_native import ppp_antenna_effects as ppp_antenna_effects
except ImportError:  # pragma: no cover
    ppp_antenna_effects = None

try:
    from rinexpy_native import saastamoinen_slant as saastamoinen_slant
except ImportError:
    saastamoinen_slant = None

try:
    from rinexpy_native import troposphere_mapping as troposphere_mapping
except ImportError:
    troposphere_mapping = None

try:
    from rinexpy_native import dop_qr as dop_qr
except ImportError:
    dop_qr = None

try:
    from rinexpy_native import klobuchar_epoch as klobuchar_epoch
except ImportError:
    klobuchar_epoch = None

try:
    from rinexpy_native import receive_frame as receive_frame
except ImportError:
    receive_frame = None

try:
    from rinexpy_native import receiver_geometry as receiver_geometry
except ImportError:
    receiver_geometry = None

try:
    from rinexpy_native import receiver_pcv as receiver_pcv
except ImportError:
    receiver_pcv = None

try:
    from rinexpy_native import ppp_prefit as ppp_prefit
except ImportError:
    ppp_prefit = None

try:
    from rinexpy_native import ppp_transmit_positions as ppp_transmit_positions
except ImportError:  # pragma: no cover
    ppp_transmit_positions = None


# Hatch filter.
try:
    from rinexpy_native import hatch_filter_native as _hatch_filter_native  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _hatch_filter_native = None  # type: ignore[assignment]


# Use the NumPy solver with older wheels whose kernel reported pre-fit
# residuals. Those residuals can trigger spurious RAIM exclusions.
try:
    from rinexpy_native import spp_solve_postfit as _spp_solve_native  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _spp_solve_native = None  # type: ignore[assignment]


# Older wheels lack the official GPT2w column layout and height reduction.
try:
    from rinexpy_native import gpt2w_surface as gpt2w_surface
except ImportError:
    gpt2w_surface = None


# Legacy geoid-first evaluator.
try:
    from rinexpy_native import gpt2w_eval_cell as _gpt2w_eval_cell  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _gpt2w_eval_cell = None  # type: ignore[assignment]


# SSR orbit + clock correction application kernels.
try:
    from rinexpy_native import (  # type: ignore[attr-defined]
        apply_ssr_orbit_correction as _apply_ssr_orbit_correction,
    )
except ImportError:  # pragma: no cover
    _apply_ssr_orbit_correction = None  # type: ignore[assignment]

try:
    from rinexpy_native import apply_ssr_clock_bias as _apply_ssr_clock_correction
except ImportError:  # Older wheels use a different sign and a half-scaled C2.
    _apply_ssr_clock_correction = None


def is_available() -> bool:
    """Return ``True`` if ``rinexpy_native`` is importable in this Python."""
    return _HAVE_NATIVE


def is_enabled() -> bool:
    """Return ``True`` if the native path should be used by default.

    Looks at the ``RINEXPY_USE_NATIVE`` env var: ``"1"``, ``"true"``,
    ``"yes"`` enable, anything else disables. Defaults to disabled.
    """
    if not _HAVE_NATIVE:
        return False
    return os.environ.get("RINEXPY_USE_NATIVE", "").lower() in {"1", "true", "yes"}


def decode_obs_batch(flat, n_lines: int, n_obs: int):
    """Wrapper that raises a friendly ImportError when the extension is absent."""
    if _decode_obs_batch is None:
        raise ImportError(
            "rinexpy_native is not installed; "
            "from the rinexpy checkout run `uv sync --extra native`."
        )
    return _decode_obs_batch(flat, n_lines, n_obs)


def decode_obs_values(flat, n_lines: int, n_obs: int):
    """Decode values only, also supporting older wheels that return triples."""
    if _decode_obs_values is None:
        return decode_obs_batch(flat, n_lines, n_obs)[:, ::3].copy()
    return _decode_obs_values(flat, n_lines, n_obs)


try:
    from rinexpy_native import ubx_checksum as ubx_checksum
except ImportError:
    ubx_checksum = None


def have_crc24q() -> bool:
    """Return ``True`` if the C++ ``crc24q`` kernel is available."""
    return _crc24q is not None


def crc24q(data: bytes) -> int:
    """RTCM3 CRC-24Q via the C++ kernel; raises if the extension is missing."""
    if _crc24q is None:
        raise ImportError(
            "rinexpy_native.crc24q is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _crc24q(data)


def have_read_bits() -> bool:
    """Return ``True`` if the C++ ``read_bits`` kernel is available."""
    return _read_bits is not None


def read_bits(data: bytes, start_bit: int, n_bits: int,
              is_signed: bool = False) -> int:
    """MSB-first bit extraction via the C++ kernel."""
    if _read_bits is None:
        raise ImportError(
            "rinexpy_native.read_bits is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _read_bits(data, start_bit, n_bits, is_signed)


def have_lambda_ils() -> bool:
    """Return ``True`` if the C++ LAMBDA ILS kernel is available."""
    return _lambda_ils is not None


def have_decode_msm() -> bool:
    """Return ``True`` if the C++ MSM decoder kernel is available."""
    return _decode_msm is not None


def decode_msm(body: bytes, msm_kind: int):
    """Full MSM4 / MSM7 frame decoder via the C++ kernel."""
    if _decode_msm is None:
        raise ImportError(
            "rinexpy_native.decode_msm is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _decode_msm(body, msm_kind)


def have_interpolate_sp3() -> bool:
    """Return ``True`` if the C++ Lagrange SP3 kernel is available."""
    return _interpolate_sp3_lagrange is not None


def interpolate_sp3_lagrange(src_t, pos, query, span: int):
    """Batched Lagrange SP3 interpolation via the C++ kernel."""
    if _interpolate_sp3_lagrange is None:
        raise ImportError(
            "rinexpy_native.interpolate_sp3_lagrange is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _interpolate_sp3_lagrange(src_t, pos, query, int(span))


def have_interpolate_ionex() -> bool:
    """Return whether the installed wheel can interpolate IONEX queries."""
    return _interpolate_ionex is not None


def interpolate_ionex(times, lat, lon, grid, t, y, x, limit: float, seam: bool, rotate: bool):
    """Interpolate one bounded block on a time by latitude by longitude grid."""
    if _interpolate_ionex is None:
        raise ImportError("this rinexpy-native wheel lacks IONEX interpolation")
    return _interpolate_ionex(times, lat, lon, grid, t, y, x, limit, bool(seam), bool(rotate))


def have_decode_lnav_subframe() -> bool:
    """Return ``True`` if the C++ GPS LNAV decoder is available."""
    return _decode_lnav_subframe is not None


def decode_lnav_subframe(words_bytes: bytes, expected_id: int):
    """Decode a GPS LNAV subframe via the C++ kernel.

    `words_bytes` is the 10 30-bit words packed as little-endian
    uint32 (40 bytes), typically produced by
    ``struct.pack('<10I', *words)``.
    """
    if _decode_lnav_subframe is None:
        raise ImportError(
            "rinexpy_native.decode_lnav_subframe is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _decode_lnav_subframe(words_bytes, int(expected_id))


def have_decode_beidou_d1_sf1() -> bool:
    """Return ``True`` if the C++ BeiDou D1 sf1 decoder is available."""
    return _decode_beidou_d1_sf1 is not None


def decode_beidou_d1_sf1(words_bytes: bytes):
    """Decode a BeiDou D1 subframe 1 via the C++ kernel.

    `words_bytes` is the 10 30-bit words packed as little-endian
    uint32 (40 bytes).
    """
    if _decode_beidou_d1_sf1 is None:
        raise ImportError(
            "rinexpy_native.decode_beidou_d1_sf1 is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _decode_beidou_d1_sf1(words_bytes)


def have_decode_beidou_d2_page1() -> bool:
    """Return ``True`` if the C++ BeiDou D2 page1 decoder is available."""
    return _decode_beidou_d2_page1 is not None


def have_kalman_scalar_update() -> bool:
    """Return ``True`` if the C++ scalar-update kernel is available."""
    return _kalman_scalar_update_sparse is not None


def have_kalman_epoch_update() -> bool:
    """Return whether the active filter backend can process an entire epoch."""
    return _kalman_epoch_update is not None and have_kalman_scalar_update()


def kalman_epoch_update(
    x, P, initialized, sv, code, phase, wet, isb, code_var: float, phase_var: float
) -> None:
    """Update an entire epoch in place using the native Joseph kernel."""
    if _kalman_epoch_update is None:
        raise ImportError("this rinexpy-native wheel lacks the epoch filter")
    _kalman_epoch_update(x, P, initialized, sv, code, phase, wet, isb, code_var, phase_var)


def kalman_scalar_update_sparse(x, P, h_indices, h_values,
                                innovation: float, r: float) -> None:
    """In-place Joseph-form scalar EKF update via the C++ kernel.

    Parameters
    ----------
    x, P:
        State vector ``(n,)`` and covariance ``(n, n)`` — both float64
        C-contiguous; modified in place.
    h_indices:
        ``(hn,)`` int32 array of column indices where H is nonzero.
    h_values:
        ``(hn,)`` float64 array of the corresponding H values.
    innovation:
        Pre-computed ``obs - pred`` (the prediction formula is
        filter-specific so the caller supplies the result).
    r:
        Measurement variance (``sigma^2``).
    """
    if _kalman_scalar_update_sparse is None:
        raise ImportError(
            "rinexpy_native.kalman_scalar_update_sparse is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    _kalman_scalar_update_sparse(
        x, P, h_indices, h_values, float(innovation), float(r),
    )


def have_hatch_filter() -> bool:
    """Return ``True`` if the C++ Hatch filter kernel is available."""
    return _hatch_filter_native is not None


def hatch_filter(pr, phi, slips, window: int):
    """Hatch filter via the C++ kernel."""
    if _hatch_filter_native is None:
        raise ImportError(
            "rinexpy_native.hatch_filter is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _hatch_filter_native(pr, phi, slips, int(window))


def have_spp_solve() -> bool:
    """Return ``True`` if the C++ SPP LSQ solver is available."""
    return _spp_solve_native is not None


def spp_solve(sv_ecef, pseudorange, init_xyz, tol: float, max_iter: int):
    """Iterative SPP via the C++ kernel."""
    if _spp_solve_native is None:
        raise ImportError(
            "rinexpy_native.spp_solve is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _spp_solve_native(sv_ecef, pseudorange, init_xyz,
                              float(tol), int(max_iter))


def have_gpt2w_eval() -> bool:
    """Return ``True`` if the C++ GPT2w kernel is available."""
    return _gpt2w_eval_cell is not None


def gpt2w_eval_cell(cells, w_lat: float, w_lon: float, doy: float,
                    altitude_m: float):
    """GPT2w cell evaluator via the C++ kernel."""
    if _gpt2w_eval_cell is None:
        raise ImportError(
            "rinexpy_native.gpt2w_eval_cell is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _gpt2w_eval_cell(cells, float(w_lat), float(w_lon),
                             float(doy), float(altitude_m))


def have_apply_ssr() -> bool:
    """Return ``True`` if the C++ SSR-application kernels are available."""
    return _apply_ssr_orbit_correction is not None


def apply_ssr_orbit_correction(r_in, v_in, rac0, racdot, elapsed_s: float):
    """In-place SSR orbit correction via the C++ kernel."""
    if _apply_ssr_orbit_correction is None:
        raise ImportError(
            "rinexpy_native.apply_ssr_orbit_correction is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _apply_ssr_orbit_correction(r_in, v_in, rac0, racdot,
                                       float(elapsed_s))


def apply_ssr_clock_correction(broadcast_clock_s: float, c0: float, c1: float,
                               c2: float, elapsed_s: float) -> float:
    """Add SSR to a clock bias, including on legacy orbit-only backends."""
    if _apply_ssr_clock_correction is None:
        delta_m = c0 + c1 * elapsed_s + c2 * elapsed_s * elapsed_s
        return broadcast_clock_s + delta_m / 299_792_458.0
    return _apply_ssr_clock_correction(
        float(broadcast_clock_s), float(c0), float(c1), float(c2),
        float(elapsed_s),
    )


def decode_beidou_d2_page1(words_bytes: bytes):
    """Decode a BeiDou D2 page 1 via the C++ kernel.

    `words_bytes` is the 10 30-bit words packed as little-endian
    uint32 (40 bytes).
    """
    if _decode_beidou_d2_page1 is None:
        raise ImportError(
            "rinexpy_native.decode_beidou_d2_page1 is not installed; "
            "rebuild rinexpy-native >= 0.2.0 via `uv sync --extra native`."
        )
    return _decode_beidou_d2_page1(words_bytes)


def lambda_ils(a_float, Q, n_cands: int, max_nodes: int,
               max_seconds: float | None):
    """LAMBDA branch-and-bound ILS via the C++ kernel.

    Returns ``(candidates, sq_errors, L, nodes_visited, aborted_reason)``
    where ``aborted_reason`` is ``0`` on completion, ``1`` for a
    ``max_nodes`` abort, ``2`` for ``max_seconds``. The Python wrapper
    in :mod:`rinexpy.lambda_ar` translates that into ``ILSAborted``.
    """
    if _lambda_ils is None:
        raise ImportError(
            "Rebuild rinexpy-native for the reduced LAMBDA search."
        )
    return _lambda_ils(a_float, Q, n_cands, max_nodes,
                       -1.0 if max_seconds is None else float(max_seconds))


__all__ = [
    "crc24q",
    "decode_msm",
    "decode_obs_batch",
    "decode_obs_values",
    "format_obs_rows",
    "have_crc24q",
    "have_decode_msm",
    "have_interpolate_ionex",
    "have_interpolate_sp3",
    "have_lambda_ils",
    "have_read_bits",
    "interpolate_ionex",
    "interpolate_sp3_lagrange",
    "is_available",
    "is_enabled",
    "lambda_ils",
    "read_bits",
]
