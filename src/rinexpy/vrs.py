"""Geometric virtual reference station (VRS) synthesis for network RTK.

Transfer the master carrier phase by the change in geometric range
divided by the wavelength. Interpolate code residuals, and optionally
ambiguity-aligned carrier residuals, from a network of bases. Receiver
clock and hardware bias alignment and interstation ambiguity resolution
must be done upstream before interpolating the respective measurements.

See Lachapelle and Alves (2002), Multiple Reference Station Approach:
Overview and Current Research, Journal of Global Positioning Systems
1(2), pp. 133-136, especially the network error model on p. 134.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geodesy import ecef_to_lla


def _plane_fit_residual(
    base_lats: np.ndarray,
    base_lons: np.ndarray,
    residuals: np.ndarray,
    rover_lat: float,
    rover_lon: float,
) -> float:
    """Fit residual = a + b*lat + c*lon to (n_bases) samples and evaluate
    at the rover. If fewer than 3 bases, returns the first base's
    residual unchanged (zeroth-order)."""
    n = base_lats.size
    if n < 3:
        return float(residuals[0])
    A = np.column_stack([np.ones(n), base_lats, base_lons])
    try:
        coeffs, *_ = np.linalg.lstsq(A, residuals, rcond=None)
    except np.linalg.LinAlgError:
        return float(residuals[0])
    return float(coeffs[0] + coeffs[1] * rover_lat + coeffs[2] * rover_lon)


def synthesize_vrs(
    bases: list[dict[str, Any]],
    rover_approx_pos: tuple[float, float, float],
    *,
    wavelength: float,
    phase_aligned: bool = False,
) -> dict[str, Any]:
    """Synthesize a VRS observation set at the rover's approximate
    position from a network of base stations.

    Parameters
    ----------
    bases:
        List of per-base dicts. The first base is treated as the
        *master* and its pseudoranges + phases are the VRS anchor.
        Every base dict must contain:

        - ``base_position``: ``(3,)`` ECEF position of the base (m).
        - ``sv_positions``: ``(n_sv, 3)`` satellite ECEF positions for
          the SVs common to this base. **Must be the same SV ordering
          on every base** so per-SV interpolation is well-defined.
        - ``pr``: ``(n_sv,)`` pseudorange in meters at this base.
        - ``phase``: ``(n_sv,)`` carrier phase in cycles at this base.
    rover_approx_pos:
        ``(x, y, z)`` ECEF approximate rover position (m). Typically
        ~10 km accuracy is enough.
    wavelength:
        Carrier wavelength in metres, shared by all satellites.
    phase_aligned:
        The default transfers the master carrier phases with their
        existing ambiguities. Set True only if clock and ambiguity
        differences have already been removed across receivers. This
        enables planar interpolation of carrier residuals as well as
        code residuals. Code residuals should share one clock datum.

    Returns
    -------
    dict
        ``{"base_position": rover_approx_pos, "sv_positions": ndarray,
        "pr": ndarray, "phase": ndarray}`` - a baseline-block suitable
        for handing to :func:`rinexpy.rtk.double_difference_solve` or
        :func:`rinexpy.rtk.rtk_fix`.
    """
    if not bases:
        raise ValueError("synthesize_vrs needs >= 1 base")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    rover = np.asarray(rover_approx_pos, dtype=float)
    master = bases[0]
    sv = np.asarray(master["sv_positions"], dtype=float)
    n_sv = sv.shape[0]
    pr_master = np.asarray(master["pr"], dtype=float)
    phase_master = np.asarray(master["phase"], dtype=float)
    base_positions = np.array([b["base_position"] for b in bases], dtype=float)
    if any(np.asarray(b["sv_positions"]).shape != sv.shape for b in bases):
        raise ValueError("all bases must share the same SV ordering and count")

    if pr_master.shape != (n_sv,) or phase_master.shape != (n_sv,):
        raise ValueError("master code and phase must have one value per satellite")
    if np.array_equal(rover, base_positions[0]):
        # A second receiver at the same antenna can still have a
        # different clock and different carrier ambiguities.
        return {
            "base_position": tuple(float(x) for x in rover),
            "sv_positions": sv.copy(),
            "pr": pr_master.copy(),
            "phase": phase_master.copy(),
        }

    coords = [ecef_to_lla(*p) for p in base_positions]
    lats, lons, _ = np.asarray(coords).T
    rover_lat, rover_lon, _ = ecef_to_lla(*rover)
    rho_rover = np.linalg.norm(sv - rover, axis=1)
    delta = rho_rover - np.linalg.norm(sv - base_positions[0], axis=1)
    pr_vrs = pr_master + delta
    phase_vrs = phase_master + delta / wavelength
    if len(bases) >= 3:
        satellites = np.asarray([b["sv_positions"] for b in bases], dtype=float)
        ranges = np.linalg.norm(satellites - base_positions[:, None], axis=-1)
        code = np.asarray([b["pr"] for b in bases], dtype=float) - ranges
        if phase_aligned:
            phase = np.asarray([b["phase"] for b in bases], dtype=float) - ranges / wavelength
        for i in range(n_sv):
            pr_vrs[i] = rho_rover[i] + _plane_fit_residual(
                lats, lons, code[:, i], rover_lat, rover_lon
            )
            if phase_aligned:
                phase_vrs[i] = rho_rover[i] / wavelength + _plane_fit_residual(
                    lats, lons, phase[:, i], rover_lat, rover_lon
                )

    return {
        "base_position": tuple(float(x) for x in rover),
        "sv_positions": sv.copy(),
        "pr": pr_vrs,
        "phase": phase_vrs,
    }


__all__ = ["synthesize_vrs"]
