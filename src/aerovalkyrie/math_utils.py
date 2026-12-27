"""Aerospace reference-frame, unit-quaternion, and angular utilities.

Conventions:
- Inertial frame: NED (North, East, Down).
- Body frame: FRD (Forward, Right, Down).
- Quaternion q = [w, x, y, z] rotates vectors from Body (FRD) to Inertial (NED):
      v_ned = R_nb(q) @ v_body
- Euler angles follow ZYX (yaw psi, pitch theta, roll phi) aerospace sequence:
      R_nb = Rz(psi) @ Ry(theta) @ Rx(phi)
"""

from __future__ import annotations

import numpy as np


def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def wrap_pi(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric cross-product matrix [v]_x."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize a quaternion to unit length without flipping its hemisphere.

    Preserving hemisphere continuity is essential during RK4 integration so
    crossing yaw = +/-180 deg (where w crosses 0) never introduces an antipodal
    sign discontinuity.
    """
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / norm


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-10:
        half = 0.5 * rotvec
        return quat_normalize(np.array([1.0, half[0], half[1], half[2]], dtype=float))
    axis = rotvec / angle
    half_angle = 0.5 * angle
    s = np.sin(half_angle)
    return quat_normalize(np.array([np.cos(half_angle), axis[0] * s, axis[1] * s, axis[2] * s]))


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Return R_nb mapping Body (FRD) -> Inertial (NED)."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (rad) to unit quaternion [w, x, y, z]."""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=float,
        )
    )


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """Extract ZYX Euler angles (roll, pitch, yaw) in radians from quaternion."""
    w, x, y, z = quat_normalize(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = clamp(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


def quat_derivative(q: np.ndarray, omega_b: np.ndarray) -> np.ndarray:
    """Quaternion kinematics dq/dt = 0.5 * q (x) [0, omega_b]."""
    omega_q = np.array([0.0, omega_b[0], omega_b[1], omega_b[2]], dtype=float)
    return 0.5 * quat_mul(q, omega_q)
