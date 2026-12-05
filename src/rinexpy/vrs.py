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


def _plane_weights(bases: np.ndarray, rover: np.ndarray) -> np.ndarray | None:
    """Map any set of station residuals to a local planar fit at the rover."""
    if len(bases) < 3:
        return None
    lat, lon, _ = ecef_to_lla(*rover)
    coords = np.asarray([ecef_to_lla(*base)[:2] for base in bases])
    # Center at the target and keep a nearby latitude/longitude network
    # together when it straddles 180 degrees.
    coords[:, 0] -= lat
    coords[:, 1] = (coords[:, 1] - lon + 180.0) % 360.0 - 180.0
    design = np.column_stack((np.ones(len(bases)), coords))
    # Evaluation needs only the intercept. Solve for its weights once
    # rather than fitting separate coefficients to every measurement.
    weights, _, rank, _ = np.linalg.lstsq(design.T, [1.0, 0.0, 0.0], rcond=1e-12)
    return weights if rank == 3 else None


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
        - Optional ``sv``: satellite names, identical across stations.

        For a time series prefix all three measurement and satellite
        position shapes with the same epoch dimension. Station and rover
        positions stay fixed. Provide aligned timestamps and the same
        satellite order, using NaN for absent measurements. Where the
        network is incomplete or collinear, the corresponding measurement
        uses the master alone. Missing master values remain missing.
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
        :func:`rinexpy.rtk.rtk_fix`. If supplied, the common ``sv``
        labels are copied to the result.
    """
    if not bases:
        raise ValueError("synthesize_vrs needs >= 1 base")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    rover = np.asarray(rover_approx_pos, dtype=float)
    positions = np.asarray([base["base_position"] for base in bases], dtype=float)
    if (
        rover.shape != (3,)
        or positions.shape != (len(bases), 3)
        or not np.isfinite(rover).all()
        or not np.isfinite(positions).all()
    ):
        raise ValueError("station and rover positions must be finite (3,) vectors")
    data = [
        tuple(np.asarray(base[key], dtype=float) for key in ("sv_positions", "pr", "phase"))
        for base in bases
    ]
    sv, pr_master, phase_master = data[0]
    if sv.ndim not in (2, 3) or sv.shape[-1] != 3:
        raise ValueError("expected satellite positions of shape (sv, 3) or (time, sv, 3)")
    for sat, code, phase in data:
        if sat.shape != sv.shape or code.shape != sv.shape[:-1] or phase.shape != code.shape:
            raise ValueError("all stations need matching code, phase and satellite position shapes")
    labels = None
    if any("sv" in base for base in bases):
        labels = np.asarray(bases[0].get("sv"), dtype=str)
        if (
            labels.shape != (sv.shape[-2],)
            or np.any(np.char.str_len(np.char.strip(labels)) == 0)
            or np.unique(labels).size != labels.size
            or any("sv" not in base or not np.array_equal(labels, base["sv"]) for base in bases[1:])
        ):
            raise ValueError("all bases must supply the same unique satellite labels in order")

    if np.array_equal(rover, positions[0]):
        # A second receiver at the same antenna can still have a
        # different clock and different carrier ambiguities.
        pr_vrs, phase_vrs = pr_master.copy(), phase_master.copy()
    else:
        rho_master = np.linalg.norm(sv - positions[0], axis=-1)
        delta = np.linalg.norm(sv - rover, axis=-1) - rho_master
        pr_vrs = pr_master + delta
        phase_vrs = phase_master + delta / wavelength
        weights = _plane_weights(positions, rover)
        if weights is not None:
            # Interpolate differences relative to the master. Its own
            # difference is zero. Keep only one station's ranges at a time.
            code_delta = np.zeros_like(pr_master)
            phase_delta = np.zeros_like(phase_master) if phase_aligned else None
            for i, (sat, code, phase) in enumerate(data[1:], start=1):
                offset = np.linalg.norm(sat - positions[i], axis=-1) - rho_master
                code_delta += weights[i] * (code - pr_master - offset)
                if phase_delta is not None:
                    phase_delta += weights[i] * (phase - phase_master - offset / wavelength)
            np.add(pr_vrs, code_delta, out=pr_vrs, where=np.isfinite(code_delta))
            if phase_delta is not None:
                np.add(phase_vrs, phase_delta, out=phase_vrs, where=np.isfinite(phase_delta))

    return {
        **({"sv": labels.copy()} if labels is not None else {}),
        "base_position": tuple(float(x) for x in rover),
        "sv_positions": sv.copy(),
        "pr": pr_vrs,
        "phase": phase_vrs,
    }


__all__ = ["synthesize_vrs"]
