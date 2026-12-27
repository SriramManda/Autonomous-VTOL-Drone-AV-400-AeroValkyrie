"""Realistic noisy/biased airborne navigation sensor suite."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.dynamics.rigid_body import G_NED, RigidBodyState
from aerovalkyrie.math_utils import quat_to_dcm


# Representative magnetic field unit vector (mid-latitude inclination ~52 deg)
MAG_REF_NED = np.array([0.615, 0.04, 0.788], dtype=float)
MAG_REF_NED = MAG_REF_NED / np.linalg.norm(MAG_REF_NED)


@dataclass(frozen=True)
class SensorMeasurements:
    imu_accel_b: np.ndarray        # Specific force in FRD (m/s^2)
    imu_gyro_b: np.ndarray         # Angular rate in FRD (rad/s)
    gps_pos_ned: np.ndarray | None
    gps_vel_ned: np.ndarray | None
    baro_alt_m: float | None
    mag_b: np.ndarray | None
    airspeed_ms: float


class SensorSuite:
    """Generates multi-rate noisy measurements with slowly drifting IMU biases."""

    def __init__(self, seed: int = 101, noise_scale: float = 1.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.noise_scale = float(noise_scale)
        self.accel_bias = np.array([0.08, -0.06, 0.05], dtype=float) * self.noise_scale
        self.gyro_bias = np.array([0.004, -0.003, 0.002], dtype=float) * self.noise_scale
        self.baro_bias_m = 0.25 * self.noise_scale
        self._step_count = 0

    def reset(self, seed: int | None = None, noise_scale: float | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if noise_scale is not None:
            self.noise_scale = float(noise_scale)
        self.accel_bias = self.rng.normal(0.0, 0.06 * self.noise_scale, size=3)
        self.gyro_bias = self.rng.normal(0.0, 0.003 * self.noise_scale, size=3)
        self.baro_bias_m = float(self.rng.normal(0.0, 0.25 * self.noise_scale))
        self._step_count = 0

    def sample(
        self,
        state: RigidBodyState,
        specific_force_true_b: np.ndarray,
        true_airspeed_ms: float,
        dt: float,
    ) -> SensorMeasurements:
        s = self.noise_scale
        self._step_count += 1

        # Slow random-walk bias drift
        self.accel_bias += self.rng.normal(0.0, 0.0005 * np.sqrt(dt) * s, size=3)
        self.gyro_bias += self.rng.normal(0.0, 0.00005 * np.sqrt(dt) * s, size=3)

        imu_accel = specific_force_true_b + self.accel_bias + self.rng.normal(0.0, 0.06 * s, size=3)
        imu_gyro = state.omega_b + self.gyro_bias + self.rng.normal(0.0, 0.004 * s, size=3)

        # GPS at 10 Hz (every 5 steps at 50 Hz)
        gps_pos = None
        gps_vel = None
        if self._step_count % 5 == 0:
            gps_pos = state.pos_ned + self.rng.normal(0.0, np.array([0.65, 0.65, 1.1]) * s)
            gps_vel = state.vel_ned + self.rng.normal(0.0, 0.12 * s, size=3)

        # Barometer & magnetometer at 25 Hz (every 2 steps at 50 Hz)
        baro_alt = None
        mag_b = None
        if self._step_count % 2 == 0:
            baro_alt = float(state.alt_agl_m + self.baro_bias_m + self.rng.normal(0.0, 0.22 * s))
            r_bn = quat_to_dcm(state.quat).T
            mag_raw = r_bn @ MAG_REF_NED + self.rng.normal(0.0, 0.015 * s, size=3)
            mag_b = mag_raw / max(float(np.linalg.norm(mag_raw)), 1e-6)

        pitot_va = float(max(0.0, true_airspeed_ms + self.rng.normal(0.0, 0.28 * s)))

        return SensorMeasurements(
            imu_accel_b=imu_accel,
            imu_gyro_b=imu_gyro,
            gps_pos_ned=gps_pos,
            gps_vel_ned=gps_vel,
            baro_alt_m=baro_alt,
            mag_b=mag_b,
            airspeed_ms=pitot_va,
        )


def compute_specific_force_body(
    aero_force_b: np.ndarray,
    prop_force_b: np.ndarray,
    mass_kg: float,
) -> np.ndarray:
    """Accelerometer measures non-gravitational specific force: (F_aero + F_prop) / m."""
    return (aero_force_b + prop_force_b) / mass_kg
