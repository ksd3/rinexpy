"""Tightly-coupled GNSS / inertial navigation EKF.

The tightly-coupled filter accepts corrected GNSS pseudoranges.
Even a single visible satellite contributes information to the prior.
Per-satellite uncertainties let callers weight the measurements.

State vector (17 nominal scalars, 16 error-state dimensions):

    [ position_ecef (3)
      velocity_ecef (3)
      attitude_quaternion (4 nominal, 3 in error-state)
      accel_bias_body (3)
      gyro_bias_body (3)
      receiver_clock_bias_m (1) ]

The clock bias is carried in meters (i.e. ``c * dt_rx``) so the
pseudorange measurement model is

    rho_i = ||sv_i - p|| + b_rx + noise

with no need for the speed of light in the H matrix. Receiver clock
drift is modeled as a random walk; pass ``sigma_clock_drift_m_per_s``
to tune the process noise on the clock bias state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .imu import (
    GRAVITY_M_PER_S2,
    _skew,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_to_matrix,
)


@dataclass
class TightINS16:
    """16-state tightly-coupled GNSS/INS EKF.

    Public state:

    - ``position`` ``(3,)`` ECEF, meters.
    - ``velocity`` ``(3,)`` ECEF, m/s.
    - ``quaternion`` ``(4,)`` body-to-ECEF, Hamilton.
    - ``accel_bias`` ``(3,)`` body-frame, m/s².
    - ``gyro_bias`` ``(3,)`` body-frame, rad/s.
    - ``clock_bias_m`` (scalar) receiver clock bias in meters
      (``= c * dt_rx``).
    - ``P`` ``(16, 16)`` error-state covariance.

    Process noise spectral densities are the same set as
    :class:`rinexpy.imu.LooseINS15` plus
    ``sigma_clock_drift_m_per_s`` for the random-walk clock model.
    Supply gravity in the same frame as the positions. The default
    assumes a local frame with Z up. Set local gravity in ECEF when
    working with Earth-fixed pseudorange geometry.
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    clock_bias_m: float = 0.0
    P: np.ndarray = field(default_factory=lambda: np.eye(16) * 1e-3)

    sigma_accel: float = 0.05
    sigma_gyro: float = 0.005
    sigma_accel_bias_rw: float = 1e-4
    sigma_gyro_bias_rw: float = 1e-6
    sigma_clock_drift_m_per_s: float = 1.0
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -GRAVITY_M_PER_S2]))

    def predict(
        self,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
        dt: float,
    ) -> None:
        """Integrate one IMU sample and advance the error-state covariance."""
        a = np.asarray(accel_body, dtype=float) - self.accel_bias
        w = np.asarray(gyro_body, dtype=float) - self.gyro_bias
        R = quat_to_matrix(self.quaternion)
        a_nav = R @ a + self.gravity

        self.position = self.position + self.velocity * dt + 0.5 * a_nav * dt * dt
        self.velocity = self.velocity + a_nav * dt
        self.quaternion = quat_normalize(quat_mul(self.quaternion, quat_from_axis_angle(w * dt)))
        # clock_bias_m: random walk (constant drift), no deterministic update.

        F = np.zeros((16, 16))
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -R @ _skew(a)
        F[3:6, 9:12] = -R
        F[6:9, 6:9] = -_skew(w)
        F[6:9, 12:15] = -np.eye(3)
        # Clock bias has zero deterministic propagation; pure random walk.
        Phi = np.eye(16) + F * dt + 0.5 * F @ F * dt * dt

        Q = np.zeros((16, 16))
        Q[3:6, 3:6] = (self.sigma_accel**2) * dt * np.eye(3)
        Q[6:9, 6:9] = (self.sigma_gyro**2) * dt * np.eye(3)
        Q[9:12, 9:12] = (self.sigma_accel_bias_rw**2) * dt * np.eye(3)
        Q[12:15, 12:15] = (self.sigma_gyro_bias_rw**2) * dt * np.eye(3)
        Q[15, 15] = (self.sigma_clock_drift_m_per_s**2) * dt

        self.P = Phi @ self.P @ Phi.T + Q

    def update_pseudoranges(
        self,
        sv_ecef: np.ndarray,
        pseudoranges: np.ndarray,
        sigma_pr: float | np.ndarray = 5.0,
        *,
        skip_missing: bool = False,
    ) -> dict:
        """Apply a batch of pseudorange measurements at one epoch.

        For each satellite the measurement model is

            rho_i = ||sv_i - p|| + b_rx + epsilon_i

        with ``b_rx`` the receiver clock bias in meters. The
        Jacobian row for SV ``i`` is

            H_i = [ -u_i,  0_3,  0_3,  0_3,  0_3,  1 ]

        where ``u_i = (sv_i - p) / ||sv_i - p||`` is the unit
        line-of-sight from the receiver to the satellite. Joseph-form
        covariance update keeps ``P`` symmetric and positive-definite
        across long sequences.

        Parameters
        ----------
        sv_ecef:
            ``(n_sv, 3)`` satellite ECEF positions at signal emission
            time (caller is expected to have already applied the standard
            light-time / Earth-rotation correction).
        pseudoranges:
            ``(n_sv,)`` pseudoranges in metres corrected for satellite
            clocks, atmospheric delays and signal biases. All satellites
            must share the same receiver clock model.
        sigma_pr:
            Pseudorange 1-sigma noise (m). Scalar for an isotropic
            ``sigma^2 * I_n`` model, or a length-``n_sv`` array for
            elevation-weighted noise. Standard deviations must be positive.
        skip_missing:
            Omit rows with nonfinite coordinates, ranges or uncertainties.
            Useful with a fixed RINEX satellite axis. An entirely missing
            epoch leaves the filter unchanged. By default a missing input
            raises before changing the state.

        Returns
        -------
        dict
            Pre-fit ``residuals`` in metres, aligned to the original satellite
            order with NaN for skipped rows, and ``n_obs``, the count used.

        Raises
        ------
        ValueError
            If fewer than 1 satellite is supplied or the shapes don't match.
        """
        sv = np.asarray(sv_ecef, dtype=float)
        pr = np.asarray(pseudoranges, dtype=float)
        if sv.ndim != 2 or sv.shape[1] != 3:
            raise ValueError(f"sv_ecef must be (n_sv, 3); got {sv.shape}")
        if pr.shape != (sv.shape[0],):
            raise ValueError(f"pseudoranges must match sv count; got {pr.shape}")
        n = sv.shape[0]
        if n < 1:
            raise ValueError("update_pseudoranges needs >= 1 satellite")

        sigma = np.asarray(sigma_pr, dtype=float)
        if sigma.ndim and sigma.shape != (n,):
            raise ValueError(f"sigma_pr array must have shape ({n},)")
        valid = np.isfinite(pr) & np.isfinite(sv).all(axis=1) & np.isfinite(sigma)
        report = None
        if not valid.all():
            if not skip_missing:
                raise ValueError("nonfinite pseudorange input. Use skip_missing=True to omit gaps")
            report = np.full(n, np.nan)
            sv, pr = sv[valid], pr[valid]
            n = pr.size
            if not n:
                return {"residuals": report, "n_obs": 0}
            if sigma.ndim:
                sigma = sigma[valid]
        if np.any(sigma <= 0):
            raise ValueError("sigma_pr must be positive")

        diff = sv - self.position
        rho = np.linalg.norm(diff, axis=1)
        if not np.all(rho > 0):
            raise ValueError("a satellite must have a positive range from the receiver")
        u = diff / rho[:, None]  # unit line-of-sight
        predicted = rho + self.clock_bias_m
        residuals = pr - predicted

        # Only position and clock enter the measurement. For a large
        # batch, whiten and rotate [H_active | residual] together. Rows
        # after the first four then contain only state-independent noise,
        # even when the satellite geometry is rank deficient.
        if n >= 32:
            augmented = np.empty((n, 5))
            augmented[:, :3] = -u
            augmented[:, 3] = 1.0
            augmented[:, 4] = residuals
            augmented /= sigma[:, None] if sigma.ndim else sigma
            upper = np.asarray(np.linalg.qr(augmented, mode="r"))
            H = np.zeros((4, 16))
            H[:, :3] = upper[:4, :3]
            H[:, 15] = upper[:4, 3]
            innovation = upper[:4, 4]
            variance = 1.0
        else:
            H = np.zeros((n, 16))
            H[:, :3] = -u
            H[:, 15] = 1.0
            innovation = residuals
            variance = sigma * sigma

        cross = self.P @ H.T
        S = H @ cross
        S.flat[:: S.shape[0] + 1] += variance
        K = np.linalg.solve(S.T, cross.T).T
        dx = K @ innovation

        self.position += dx[0:3]
        self.velocity += dx[3:6]
        self.quaternion = quat_normalize(quat_mul(self.quaternion, quat_from_axis_angle(dx[6:9])))
        self.accel_bias += dx[9:12]
        self.gyro_bias += dx[12:15]
        self.clock_bias_m += float(dx[15])

        IKH = np.eye(16) - K @ H
        self.P = IKH @ self.P @ IKH.T + (K * variance) @ K.T
        if report is not None:
            report[valid] = residuals
            return {"residuals": report, "n_obs": n}
        return {"residuals": residuals, "n_obs": n}


__all__ = ["TightINS16"]
