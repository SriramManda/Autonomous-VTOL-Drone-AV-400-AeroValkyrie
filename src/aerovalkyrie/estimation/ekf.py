"""16-State Error-State Extended Kalman Filter (ESKF) for VTOL navigation.

State formulation extends Solà (2017) "Quaternion kinematics for the error-state Kalman filter":
- Nominal state: position (NED), velocity (NED), quaternion (Body->NED), accel bias,
  gyro bias, and barometer altitude bias.
- Error state (16): [dp(3), dv(3), dtheta(3), dba(3), dbg(3), db_baro(1)].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.dynamics.rigid_body import G_NED
from aerovalkyrie.estimation.sensors import MAG_REF_NED, SensorMeasurements
from aerovalkyrie.math_utils import quat_from_rotvec, quat_mul, quat_normalize, quat_to_dcm, skew


@dataclass(frozen=True)
class ESKFEstimate:
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    quat: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    baro_bias_m: float
    pos_std_m: np.ndarray
    vel_std_ms: np.ndarray
    att_std_rad: np.ndarray
    baro_bias_std_m: float
    pos_cov: np.ndarray


class ErrorStateEKF:
    """Multi-rate INS mechanization + 16-state ESKF measurement fusion."""

    def __init__(self) -> None:
        self.pos_ned = np.zeros(3, dtype=float)
        self.vel_ned = np.zeros(3, dtype=float)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.accel_bias = np.zeros(3, dtype=float)
        self.gyro_bias = np.zeros(3, dtype=float)
        self.baro_bias_m = 0.0
        self.cov = np.eye(16, dtype=float)
        self.rejected_updates = 0
        self.reset()

    def reset(
        self,
        pos_ned: np.ndarray | None = None,
        vel_ned: np.ndarray | None = None,
        quat: np.ndarray | None = None,
    ) -> None:
        self.pos_ned = np.zeros(3, dtype=float) if pos_ned is None else np.asarray(pos_ned, dtype=float).copy()
        self.vel_ned = np.zeros(3, dtype=float) if vel_ned is None else np.asarray(vel_ned, dtype=float).copy()
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float) if quat is None else quat_normalize(quat)
        self.accel_bias = np.zeros(3, dtype=float)
        self.gyro_bias = np.zeros(3, dtype=float)
        self.baro_bias_m = 0.0
        self.rejected_updates = 0

        self.cov = np.diag(
            [
                1.0, 1.0, 1.5,             # position (m^2)
                0.25, 0.25, 0.25,          # velocity ((m/s)^2)
                0.02, 0.02, 0.04,          # attitude (rad^2)
                0.05, 0.05, 0.05,          # accel bias
                0.002, 0.002, 0.002,       # gyro bias
                0.5,                       # barometer altitude bias (m^2)
            ]
        ).astype(float)

    def predict(self, accel_b: np.ndarray, gyro_b: np.ndarray, dt: float) -> None:
        a_corr = accel_b - self.accel_bias
        w_corr = gyro_b - self.gyro_bias

        r_nb = quat_to_dcm(self.quat)
        acc_ned = r_nb @ a_corr + G_NED

        # Nominal state propagation
        self.pos_ned = self.pos_ned + self.vel_ned * dt + 0.5 * acc_ned * (dt * dt)
        self.vel_ned = self.vel_ned + acc_ned * dt
        self.quat = quat_normalize(quat_mul(self.quat, quat_from_rotvec(w_corr * dt)))

        # Error-state transition Jacobian F_x (16x16)
        fx = np.eye(16, dtype=float)
        fx[0:3, 3:6] = np.eye(3) * dt
        fx[3:6, 6:9] = -r_nb @ skew(a_corr) * dt
        fx[3:6, 9:12] = -r_nb * dt
        fx[6:9, 6:9] = np.eye(3) - skew(w_corr) * dt
        fx[6:9, 12:15] = -np.eye(3) * dt

        # Process noise covariance Q_d matched to 50 Hz IMU mechanization & bias drift
        q_d = np.zeros((16, 16), dtype=float)
        q_d[0:3, 0:3] = np.eye(3) * ((0.35 ** 2) * dt)
        q_d[3:6, 3:6] = np.eye(3) * ((0.85 ** 2) * dt)
        q_d[6:9, 6:9] = np.eye(3) * ((0.045 ** 2) * dt)
        q_d[9:12, 9:12] = np.eye(3) * ((0.010 ** 2) * dt)
        q_d[12:15, 12:15] = np.eye(3) * ((0.0010 ** 2) * dt)
        q_d[15, 15] = (0.003 ** 2) * dt

        self.cov = fx @ self.cov @ fx.T + q_d
        self.cov = 0.5 * (self.cov + self.cov.T)

    def _inject_and_reset(self, dx: np.ndarray) -> None:
        self.pos_ned = self.pos_ned + dx[0:3]
        self.vel_ned = self.vel_ned + dx[3:6]
        self.quat = quat_normalize(quat_mul(self.quat, quat_from_rotvec(dx[6:9])))
        self.accel_bias = np.clip(self.accel_bias + dx[9:12], -1.5, 1.5)
        self.gyro_bias = np.clip(self.gyro_bias + dx[12:15], -0.15, 0.15)
        self.baro_bias_m = float(np.clip(self.baro_bias_m + dx[15], -10.0, 10.0))

        # Apply ESKF reset Jacobian G after Joseph-form covariance update
        g_mat = np.eye(16, dtype=float)
        g_mat[6:9, 6:9] = np.eye(3) - skew(0.5 * dx[6:9])
        self.cov = g_mat @ self.cov @ g_mat.T
        self.cov = 0.5 * (self.cov + self.cov.T)

    def _update_linear(
        self,
        residual: np.ndarray,
        h_mat: np.ndarray,
        r_mat: np.ndarray,
        chi2_gate: float | None = None,
    ) -> bool:
        s_mat = h_mat @ self.cov @ h_mat.T + r_mat
        if chi2_gate is not None:
            nis = float(residual.T @ np.linalg.solve(s_mat, residual))
            if not np.isfinite(nis) or nis > chi2_gate:
                self.rejected_updates += 1
                return False

        # Solve S K^T = H P instead of inverting S explicitly
        k_gain = np.linalg.solve(s_mat, h_mat @ self.cov).T
        dx = k_gain @ residual
        eye = np.eye(16, dtype=float)
        ik_h = eye - k_gain @ h_mat
        self.cov = ik_h @ self.cov @ ik_h.T + k_gain @ r_mat @ k_gain.T
        self._inject_and_reset(dx)
        return True

    def update(self, meas: SensorMeasurements, dt: float) -> ESKFEstimate:
        self.predict(meas.imu_accel_b, meas.imu_gyro_b, dt)

        if meas.gps_pos_ned is not None:
            h_pos = np.zeros((3, 16), dtype=float)
            h_pos[:, 0:3] = np.eye(3)
            r_pos = np.diag([0.65 ** 2, 0.65 ** 2, 1.15 ** 2])
            self._update_linear(meas.gps_pos_ned - self.pos_ned, h_pos, r_pos, chi2_gate=25.0)

        if meas.gps_vel_ned is not None:
            h_vel = np.zeros((3, 16), dtype=float)
            h_vel[:, 3:6] = np.eye(3)
            r_vel = np.eye(3) * (0.14 ** 2)
            self._update_linear(meas.gps_vel_ned - self.vel_ned, h_vel, r_vel, chi2_gate=25.0)

        if meas.baro_alt_m is not None:
            h_baro = np.zeros((1, 16), dtype=float)
            h_baro[0, 2] = -1.0
            h_baro[0, 15] = 1.0
            r_baro = np.array([[0.35 ** 2]], dtype=float)
            pred_alt = -float(self.pos_ned[2]) + self.baro_bias_m
            self._update_linear(np.array([meas.baro_alt_m - pred_alt]), h_baro, r_baro, chi2_gate=16.0)

        if meas.mag_b is not None:
            r_bn = quat_to_dcm(self.quat).T
            pred_mag_b = r_bn @ MAG_REF_NED
            # d(R_bn @ m_ned) / d(dtheta) = [R_bn @ m_ned]_x
            h_mag = np.zeros((3, 16), dtype=float)
            h_mag[:, 6:9] = skew(pred_mag_b)
            r_mag = np.eye(3) * (0.04 ** 2)
            self._update_linear(meas.mag_b - pred_mag_b, h_mag, r_mag, chi2_gate=25.0)

        diag = np.maximum(np.diag(self.cov), 0.0)
        return ESKFEstimate(
            pos_ned=self.pos_ned.copy(),
            vel_ned=self.vel_ned.copy(),
            quat=self.quat.copy(),
            accel_bias=self.accel_bias.copy(),
            gyro_bias=self.gyro_bias.copy(),
            baro_bias_m=float(self.baro_bias_m),
            pos_std_m=np.sqrt(diag[0:3]),
            vel_std_ms=np.sqrt(diag[3:6]),
            att_std_rad=np.sqrt(diag[6:9]),
            baro_bias_std_m=float(np.sqrt(diag[15])),
            pos_cov=self.cov[0:3, 0:3].copy(),
        )
