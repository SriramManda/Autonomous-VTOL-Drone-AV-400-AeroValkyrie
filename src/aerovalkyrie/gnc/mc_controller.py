"""Cascaded multicopter position -> velocity -> attitude -> rate controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.dynamics.propulsion import PropulsionModel
from aerovalkyrie.math_utils import clamp, quat_to_euler, wrap_pi


@dataclass(frozen=True)
class MulticopterCommand:
    lift_throttles: np.ndarray
    total_thrust_n: float
    roll_cmd_rad: float
    pitch_cmd_rad: float
    yaw_cmd_rad: float


class MulticopterController:
    """Cascaded PID flight controller for hover, vertical takeoff, and precision landing."""

    def __init__(self, config: VehicleConfig, propulsion: PropulsionModel) -> None:
        self.cfg = config
        self.prop = propulsion
        self._alt_int = 0.0
        self._vel_n_int = 0.0
        self._vel_e_int = 0.0
        self._p_int = 0.0
        self._q_int = 0.0
        self._r_int = 0.0

    def reset(self) -> None:
        self._alt_int = 0.0
        self._vel_n_int = 0.0
        self._vel_e_int = 0.0
        self._p_int = 0.0
        self._q_int = 0.0
        self._r_int = 0.0

    def compute_position_hold(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        omega_b: np.ndarray,
        target_pos_ned: np.ndarray,
        target_yaw_rad: float,
        dt: float,
        max_horiz_speed_ms: float = 8.0,
        max_climb_ms: float = 4.2,
        max_descent_ms: float = 2.6,
        feedforward_vz_down_ms: float | None = None,
    ) -> MulticopterCommand:
        # Outer position -> desired NED velocity
        err_pos = target_pos_ned - pos_ned
        v_n_cmd = clamp(0.68 * float(err_pos[0]), -max_horiz_speed_ms, max_horiz_speed_ms)
        v_e_cmd = clamp(0.68 * float(err_pos[1]), -max_horiz_speed_ms, max_horiz_speed_ms)

        if feedforward_vz_down_ms is not None:
            v_d_cmd = float(feedforward_vz_down_ms)
        else:
            v_d_cmd = clamp(0.95 * float(err_pos[2]), -max_climb_ms, max_descent_ms)

        return self.compute_velocity(
            vel_ned=vel_ned,
            quat=quat,
            omega_b=omega_b,
            target_vel_ned=np.array([v_n_cmd, v_e_cmd, v_d_cmd], dtype=float),
            target_yaw_rad=target_yaw_rad,
            dt=dt,
        )

    def compute_velocity(
        self,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        omega_b: np.ndarray,
        target_vel_ned: np.ndarray,
        target_yaw_rad: float,
        dt: float,
        max_tilt_rad: float = 0.42,
    ) -> MulticopterCommand:
        err_v = target_vel_ned - vel_ned
        self._vel_n_int = clamp(self._vel_n_int + float(err_v[0]) * dt, -2.5, 2.5)
        self._vel_e_int = clamp(self._vel_e_int + float(err_v[1]) * dt, -2.5, 2.5)
        self._alt_int = clamp(self._alt_int + float(-err_v[2]) * dt, -4.0, 4.0)

        a_n = clamp(1.35 * float(err_v[0]) + 0.35 * self._vel_n_int, -5.0, 5.0)
        a_e = clamp(1.35 * float(err_v[1]) + 0.35 * self._vel_e_int, -5.0, 5.0)
        # Positive climb acceleration (upward) reduces z_ned velocity
        a_up = clamp(2.85 * float(-err_v[2]) + 0.65 * self._alt_int, -5.5, 7.5)

        roll, pitch, yaw = quat_to_euler(quat)
        cy, sy = np.cos(yaw), np.sin(yaw)

        # Rotate desired horizontal acceleration into heading frame
        a_fwd = cy * a_n + sy * a_e
        a_right = -sy * a_n + cy * a_e

        g = 9.80665
        # Positive pitch lifts nose up -> accelerates backward (-a_fwd), so pitch_cmd = -atan(a_fwd/g)
        pitch_cmd = clamp(float(-np.arctan2(a_fwd, g)), -max_tilt_rad, max_tilt_rad)
        # Positive roll dips right wing -> accelerates right (+a_right)
        roll_cmd = clamp(float(np.arctan2(a_right, g)), -max_tilt_rad, max_tilt_rad)

        tilt_cos = max(0.65, float(np.cos(roll) * np.cos(pitch)))
        total_thrust_n = clamp(
            self.cfg.mass_kg * (g + a_up) / tilt_cos,
            0.0,
            4.0 * self.cfg.propulsion.lift_max_thrust_per_motor_n * 0.95,
        )

        return self.compute_attitude(
            quat=quat,
            omega_b=omega_b,
            total_thrust_n=total_thrust_n,
            roll_cmd_rad=roll_cmd,
            pitch_cmd_rad=pitch_cmd,
            yaw_cmd_rad=target_yaw_rad,
            dt=dt,
        )

    def compute_attitude(
        self,
        quat: np.ndarray,
        omega_b: np.ndarray,
        total_thrust_n: float,
        roll_cmd_rad: float,
        pitch_cmd_rad: float,
        yaw_cmd_rad: float,
        dt: float,
    ) -> MulticopterCommand:
        roll, pitch, yaw = quat_to_euler(quat)

        e_roll = wrap_pi(roll_cmd_rad - roll)
        e_pitch = wrap_pi(pitch_cmd_rad - pitch)
        e_yaw = wrap_pi(yaw_cmd_rad - yaw)

        p_cmd = clamp(3.8 * e_roll, -2.2, 2.2)
        q_cmd = clamp(3.8 * e_pitch, -2.2, 2.2)
        r_cmd = clamp(2.0 * e_yaw, -1.2, 1.2)

        ep = p_cmd - float(omega_b[0])
        eq = q_cmd - float(omega_b[1])
        er = r_cmd - float(omega_b[2])

        self._p_int = clamp(self._p_int + ep * dt, -0.5, 0.5)
        self._q_int = clamp(self._q_int + eq * dt, -0.5, 0.5)
        self._r_int = clamp(self._r_int + er * dt, -0.4, 0.4)

        # Inertia-scaled torque commands (N*m)
        l_nm = clamp(self.cfg.ixx_kgm2 * (6.8 * ep + 1.4 * self._p_int), -28.0, 28.0)
        m_nm = clamp(self.cfg.iyy_kgm2 * (6.8 * eq + 1.4 * self._q_int), -28.0, 28.0)
        n_nm = clamp(self.cfg.izz_kgm2 * (3.6 * er + 0.6 * self._r_int), -10.0, 10.0)

        throttles = self.prop.allocate_lift_motors(total_thrust_n, l_nm, m_nm, n_nm)
        return MulticopterCommand(
            lift_throttles=throttles,
            total_thrust_n=float(total_thrust_n),
            roll_cmd_rad=float(roll_cmd_rad),
            pitch_cmd_rad=float(pitch_cmd_rad),
            yaw_cmd_rad=float(yaw_cmd_rad),
        )
