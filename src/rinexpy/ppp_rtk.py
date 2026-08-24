"""Fuse PPP and short-baseline RTK positions in a common ECEF frame.

The rover measurements can feed both estimates. Covariance intersection
handles unknown cross-correlation between the two position errors. For
independent measurements the ordinary joint information sum is available.

Reference: Julier & Uhlmann (1997), doi:10.1109/ACC.1997.609105.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .kalman_ztd import StaticPPPFilterZTD
from .multifreq import LAMBDA_L1
from .rtk import double_difference_solve


def _intersection_weight(ppp: np.ndarray, rtk: np.ndarray) -> float:
    """Choose the RTK information weight that minimizes the covariance determinant.

    In RTK-whitened axes let d be the eigenvalues of the PPP covariance.
    Minimizing the log determinant amounts to maximizing the concave sum
    of log(1 + w * (d - 1)). Its derivative is monotone on [0, 1].
    """
    lower = np.linalg.cholesky(rtk)
    whitened = np.linalg.solve(lower, ppp)
    whitened = np.linalg.solve(lower, whitened.T)
    eigenvalues = np.linalg.eigvalsh(whitened)
    if eigenvalues.min() < -1e-12 * max(1.0, eigenvalues.max()):
        raise ValueError("PPP position covariance must be positive semidefinite")
    shift = np.maximum(eigenvalues, 0) - 1
    if np.max(np.abs(shift)) < 1e-12:
        return 0.5
    if shift.sum() <= 0:
        return 0.0
    if np.all(eigenvalues > 0) and (shift / eigenvalues).sum() >= 0:
        return 1.0
    x, y, z = shift.tolist()
    low, high = 0.0, 1.0
    for _ in range(44):
        w = (low + high) / 2
        derivative = x / (1 + w * x) + y / (1 + w * y) + z / (1 + w * z)
        if derivative > 0:
            low = w
        else:
            high = w
    return (low + high) / 2


class PPPRTKFusion:
    """Combine a static PPP filter with a single-baseline rover estimate.

    PPP and RTK positions must describe the same physical point, frame
    and epoch. Their estimates remain separate until the output stage.
    Earlier versions assumed independent, diagonal position errors.
    The default now accounts for unknown correlation because both inputs
    commonly use observations from the same rover. Reliable uncertainties
    still require calibrated input covariances and controlled biases.

    Parameters
    ----------
    n_sv:
        Maximum number of tracked satellites.
    initial_position:
        ECEF starting guess.
    base_position:
        Optional base station ECEF. Required to call
        :meth:`update_rtk`; can be set later via the attribute of the
        same name.
    rtk_sigma_floor_m:
        Floor on the RTK position sigma (default 1 cm). The model
        ``sigma = floor + ppm_per_km * baseline_km / 1000`` grows
        linearly past the floor.
    rtk_sigma_ppm_per_km:
        ppm scale for the RTK sigma growth model. Default 1 ppm =
        1 mm / km, which is a typical short-baseline standard.
    fusion:
        `"intersection"` minimizes the determinant of a covariance
        intersection bound. It may choose one result outright when
        the other has less information. Use `"independent"` for an
        inverse-covariance sum only with independent position errors.
    **ppp_kwargs:
        Forwarded to :class:`StaticPPPFilterZTD`.
    """

    def __init__(
        self,
        n_sv: int,
        initial_position: tuple[float, float, float],
        *,
        base_position: tuple[float, float, float] | None = None,
        rtk_sigma_floor_m: float = 0.01,
        rtk_sigma_ppm_per_km: float = 1.0,
        fusion: Literal["intersection", "independent"] = "intersection",
        **ppp_kwargs,
    ) -> None:
        if fusion not in ("intersection", "independent"):
            raise ValueError("fusion must be 'intersection' or 'independent'")
        self.fusion = fusion
        self.ppp = StaticPPPFilterZTD(n_sv, initial_position, **ppp_kwargs)
        self.base_position = (
            np.asarray(base_position, dtype=float) if base_position is not None else None
        )
        self.rtk_position: np.ndarray | None = None
        self.rtk_covariance: np.ndarray | None = None
        self.rtk_sigma_m: float = float("inf")
        self.rtk_sigma_floor_m = float(rtk_sigma_floor_m)
        self.rtk_sigma_ppm_per_km = float(rtk_sigma_ppm_per_km)

    @property
    def baseline_km(self) -> float | None:
        """Rover-base distance in km from the latest RTK solution, or
        ``None`` if no RTK fix has been taken yet."""
        if self.base_position is None or self.rtk_position is None:
            return None
        d = self.rtk_position - self.base_position
        return float(np.linalg.norm(d) / 1000.0)

    def update_ppp(
        self,
        sv_ecef: np.ndarray,
        sat_clock_s: np.ndarray,
        pr_if: np.ndarray,
        phase_if: np.ndarray,
        wet_mapping: np.ndarray,
        *,
        tropo_apriori_m: np.ndarray | None = None,
    ) -> None:
        """Run one PPP measurement update.

        Same arguments as :meth:`StaticPPPFilterZTD.update`; this is a
        thin pass-through.
        """
        self.ppp.update(
            sv_ecef,
            sat_clock_s,
            pr_if,
            phase_if,
            wet_mapping=wet_mapping,
            tropo_apriori_m=tropo_apriori_m,
        )

    def update_rtk(
        self,
        rover_pr: np.ndarray,
        base_pr: np.ndarray,
        rover_phase: np.ndarray,
        base_phase: np.ndarray,
        sv_positions_ecef: np.ndarray,
        *,
        wavelength: float = LAMBDA_L1,
    ) -> dict:
        """Run one single-baseline RTK fix against the configured base.

        Returns the same dict as :func:`rinexpy.rtk.double_difference_solve`;
        the rover position is cached as the live RTK estimate and the
        RTK sigma model is evaluated against the resulting baseline.
        """
        if self.base_position is None:
            raise ValueError("base_position must be set before update_rtk()")
        result = double_difference_solve(
            rover_pr,
            base_pr,
            rover_phase,
            base_phase,
            sv_positions_ecef=sv_positions_ecef,
            base_position_ecef=tuple(np.asarray(self.base_position).tolist()),
            wavelength=wavelength,
        )
        self.rtk_position = np.array(result["rover_position"])
        b_km = self.baseline_km or 0.0
        # sigma = floor + ppm * baseline_km
        # ppm = mm/km, so 1 ppm = 1 mm/km = 1e-3 m/km
        self.rtk_sigma_m = self.rtk_sigma_floor_m + (self.rtk_sigma_ppm_per_km * 1e-3 * b_km)
        return result

    @property
    def ppp_position(self) -> tuple[float, float, float]:
        return self.ppp.position

    @property
    def ppp_sigma(self) -> tuple[float, float, float]:
        return self.ppp.position_sigma

    def _fused(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Combine full position covariances without inverting a singular PPP prior."""
        position = np.asarray(self.ppp.position)
        ppp = self.ppp.P[:3, :3]
        if self.rtk_position is None:
            return position, ppp.copy(), 0.0
        rtk = self.rtk_covariance
        if rtk is None:
            # Preserve scalar position estimates supplied by existing callers.
            if not np.isfinite(self.rtk_sigma_m):
                return position, ppp.copy(), 0.0
            if self.rtk_sigma_m <= 0:
                raise ValueError("rtk_sigma_m must be positive")
            rtk = np.eye(3) * self.rtk_sigma_m**2
        if self.fusion == "intersection":
            b = _intersection_weight(ppp, rtk)
            a = 1 - b
            if b == 0.0:
                return position, ppp.copy(), 0.0
            if a == 0.0:
                return np.asarray(self.rtk_position), rtk.copy(), 1.0
        else:
            a = b = 1.0
        # (a P^-1 + b R^-1)^-1 = P (a R + b P)^-1 R. The
        # covariance form also handles a precisely known PPP coordinate.
        product = np.linalg.solve(a * rtk + b * ppp, ppp.T).T
        gain = b * product
        covariance = product @ rtk
        fused = position + gain @ (self.rtk_position - position)
        weight = float(np.clip(gain.trace() / 3, 0.0, 1.0))
        return fused, (covariance + covariance.T) * 0.5, weight

    @property
    def fused_position(self) -> tuple[float, float, float]:
        """Combined ECEF position in metres, or PPP alone without RTK."""
        return tuple(self._fused()[0].tolist())

    @property
    def fused_covariance(self) -> np.ndarray:
        """Full covariance of the fused ECEF position in square metres."""
        return self._fused()[1]

    @property
    def fused_sigma(self) -> tuple[float, float, float]:
        """Per-axis standard deviations of the fused ECEF position in metres."""
        return tuple(np.sqrt(np.maximum(self.fused_covariance.diagonal(), 0)).tolist())

    @property
    def rtk_weight(self) -> float:
        """Average diagonal of the position gain on RTK, from zero to one."""
        return self._fused()[2]


__all__ = ["PPPRTKFusion"]
