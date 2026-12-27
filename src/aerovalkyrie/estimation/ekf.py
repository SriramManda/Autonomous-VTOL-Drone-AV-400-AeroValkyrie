"""15-State Error-State Extended Kalman Filter (ESKF) for VTOL navigation.

State formulation follows Solà (2017) "Quaternion kinematics for the error-state Kalman filter":
- Nominal state: position (NED), velocity (NED), quaternion (Body->NED), accel bias, gyro bias.
- Error state (15): [dp(3), dv(3), dtheta(3), dba(3), dbg(3)].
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
    pos_std_m: np.ndarray
    vel_std_ms: np.ndarray
    att_std_rad: np.ndarray


class ErrorStateEKF:
    """Multi-rate INS mechanization + ESKF measurement fusion."""

    def __init__(self) -> None:
        self.pos_ned = np.zeros(3, dtype=float)
        self.vel_ned = np.zeros(3, dtype=float)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.accel_bias = np.zeros(3, dtype=float)
        self.gyro_bias = np.zeros(3, dtype=float)
        self.cov = np.eye(15, dtype=float)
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

        self.cov = np.diag(
            [
                0.5, 0.5, 0.5,             # position (m^2)
                0.2, 0.2, 0.2,             # velocity ((m/s)^2)
                0.02, 0.02, 0.04,          # attitude (rad^2)
                0.05, 0.05, 0.05,          # accel bias
                0.002, 0.002, 0.002,       # gyro bias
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

        # Error-state transition Jacobian F_x (15x15)
        fx = np.eye(15, dtype=float)
        fx[0:3, 3:6] = np.eye(3) * dt
        fx[3:6, 6:9] = -r_nb @ skew(a_corr) * dt
        fx[3:6, 9:12] = -r_nb * dt
        fx[6:9, 6:9] = np.eye(3) - skew(w_corr) * dt
        fx[6:9, 12:15] = -np.eye(3) * dt

        # Process noise covariance Q_d (tuned for conservative NEES / 3-sigma consistency)
        q_d = np.zeros((15, 15), dtype=float)
        q_d[0:3, 0:3] = np.eye(3) * ((0.22 ** 2) * dt)
        q_d[3:6, 3:6] = np.eye(3) * ((0.35 ** 2) * dt)
        q_d[6:9, 6:9] = np.eye(3) * ((0.025 ** 2) * dt)
        q_d[9:12, 9:12] = np.eye(3) * ((0.004 ** 2) * dt)
        q_d[12:15, 12:15] = np.eye(3) * ((0.0004 ** 2) * dt)

        self.cov = fx @ self.cov @ fx.T + q_d
        self.cov = 0.5 * (self.cov + self.cov.T)

    def _inject_and_reset(self, dx: np.ndarray, h_mat: np.ndarray, r_mat: np.ndarray) -> None:
        self.pos_ned = self.pos_ned + dx[0:3]
        self.vel_ned = self.vel_ned + dx[3:6]
        self.quat = quat_normalize(quat_mul(self.quat, quat_from_rotvec(dx[6:9])))
        self.accel_bias = self.accel_bias + dx[9:12]
        self.gyro_bias = self.gyro_bias + dx[12:15]

        # Ensure biases remain physically plausible
        self.accel_bias = np.clip(self.accel_bias, -1.5, 1.5)
        self.gyro_bias = np.clip(self.gyro_bias, -0.15, 0.15)

        # Joseph-form covariance update is already applied in caller; apply ESKF reset Jacobian G
        g_mat = np.eye(15, dtype=float)
        g_mat[6:9, 6:9] = np.eye(3) - skew(0.5 * dx[6:9])
        self.cov = g_mat @ self.cov @ g_mat.T
        self.cov = 0.5 * (self.cov + self.cov.T)

    def _update_linear(self, residual: np.ndarray, h_mat: np.ndarray, r_mat: np.ndarray) -> None:
        s_mat = h_mat @ self.cov @ h_mat.T + r_mat
        k_gain = self.cov @ h_mat.T @ np.linalg.inv(s_mat)
        dx = k_gain @ residual
        eye = np.eye(15, dtype=float)
        ik_h = eye - k_gain @ h_mat
        self.cov = ik_h @ self.cov @ ik_h.T + k_gain @ r_mat @ k_gain.T
        self._inject_and_reset(dx, h_mat, r_mat)

    def update(self, meas: SensorMeasurements, dt: float) -> ESKFEstimate:
        self.predict(meas.imu_accel_b, meas.imu_gyro_b, dt)

        if meas.gps_pos_ned is not None:
            h_pos = np.zeros((3, 15), dtype=float)
            h_pos[:, 0:3] = np.eye(3)
            r_pos = np.diag([0.65 ** 2, 0.65 ** 2, 1.15 ** 2])
            self._update_linear(meas.gps_pos_ned - self.pos_ned, h_pos, r_pos)

        if meas.gps_vel_ned is not None:
            h_vel = np.zeros((3, 15), dtype=float)
            h_vel[:, 3:6] = np.eye(3)
            r_vel = np.eye(3) * (0.14 ** 2)
            self._update_linear(meas.gps_vel_ned - self.vel_ned, h_vel, r_vel)

        if meas.baro_alt_m is not None:
            h_baro = np.zeros((1, 15), dtype=float)
            h_baro[0, 2] = -1.0
            r_baro = np.array([[0.32 ** 2]], dtype=float)
            pred_alt = -float(self.pos_ned[2])
            self._update_linear(np.array([meas.baro_alt_m - pred_alt]), h_baro, r_baro)

        if meas.mag_b is not None:
            r_bn = quat_to_dcm(self.quat).T
            pred_mag_b = r_bn @ MAG_REF_NED
            # d(R_bn @ m_ned) / d(dtheta) = [R_bn @ m_ned]_x
            h_mag = np.zeros((3, 15), dtype=float)
            h_mag[:, 6:9] = skew(pred_mag_b)
            r_mag = np.eye(3) * (0.04 ** 2)
            self._update_linear(meas.mag_b - pred_mag_b, h_mag, r_mag)

        diag = np.maximum(np.diag(self.cov), 0.0)
        return ESKFEstimate(
            pos_ned=self.pos_ned.copy(),
            vel_ned=self.vel_ned.copy(),
            quat=self.quat.copy(),
            accel_bias=self.accel_bias.copy(),
            gyro_bias=self.gyro_bias.copy(),
            pos_std_m=np.sqrt(diag[0:3]),
            vel_std_ms=np.sqrt(diag[3:6]),
            att_std_rad=np.sqrt(diag[6:9]),
        )
