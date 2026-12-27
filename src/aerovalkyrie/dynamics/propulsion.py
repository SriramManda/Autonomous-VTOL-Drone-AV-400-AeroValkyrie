"""4+1 QuadPlane electric propulsion model (thrust, reaction torque, motor lag, power)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.math_utils import clamp


@dataclass(frozen=True)
class PropulsionOutput:
    force_b: np.ndarray
    moment_b: np.ndarray
    lift_thrusts_n: np.ndarray
    pusher_thrust_n: float
    electrical_power_w: float
    lift_power_w: float
    pusher_power_w: float


class PropulsionModel:
    """Models 4 boom-mounted vertical lift rotors plus 1 aft pusher propeller.

    Quad-X rotor indexing (FRD body frame):
      0: Front-Right (+fore, +half_span), CW  -> reaction torque -yaw
      1: Rear-Left   (-aft,  -half_span), CW  -> reaction torque -yaw
      2: Front-Left  (+fore, -half_span), CCW -> reaction torque +yaw
      3: Rear-Right  (-aft,  +half_span), CCW -> reaction torque +yaw
    """

    def __init__(self, config: VehicleConfig) -> None:
        self.cfg = config
        self.p = config.propulsion
        g = config.geometry

        self.rotor_positions = np.array(
            [
                [g.rotor_fore_arm_m, g.boom_half_span_m, g.rotor_vert_offset_m],
                [-g.rotor_aft_arm_m, -g.boom_half_span_m, g.rotor_vert_offset_m],
                [g.rotor_fore_arm_m, -g.boom_half_span_m, g.rotor_vert_offset_m],
                [-g.rotor_aft_arm_m, g.boom_half_span_m, g.rotor_vert_offset_m],
            ],
            dtype=float,
        )
        # Reaction torque sign around +z_b (yaw right positive)
        self.rotor_yaw_sign = np.array([-1.0, -1.0, 1.0, 1.0], dtype=float)

        # Mixer matrix B mapping [T0, T1, T2, T3] -> [T_total, L_roll, M_pitch, N_yaw]
        self.mixer = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                -self.rotor_positions[:, 1],
                self.rotor_positions[:, 0],
                self.rotor_yaw_sign * self.p.lift_torque_ratio_m,
            ],
            dtype=float,
        )
        self.mixer_inv = np.linalg.inv(self.mixer)

        # Actual lagged motor thrusts
        self.lift_thrusts_n = np.zeros(4, dtype=float)
        self.pusher_thrust_n = 0.0

    def reset(self, hover_initialized: bool = False) -> None:
        if hover_initialized:
            self.lift_thrusts_n[:] = self.cfg.weight_n / 4.0
        else:
            self.lift_thrusts_n[:] = 0.0
        self.pusher_thrust_n = 0.0

    def allocate_lift_motors(
        self, total_thrust_n: float, roll_nm: float, pitch_nm: float, yaw_nm: float
    ) -> np.ndarray:
        """Allocate desired lift wrench to normalized throttles in [0, 1]."""
        wrench = np.array([total_thrust_n, roll_nm, pitch_nm, yaw_nm], dtype=float)
        t_cmd = self.mixer_inv @ wrench
        max_t = self.p.lift_max_thrust_per_motor_n

        # Preserve attitude authority by shifting collective down slightly if top saturates
        peak = float(np.max(t_cmd))
        if peak > max_t and total_thrust_n > 0.0:
            t_cmd -= (peak - max_t) * 0.65
        t_cmd = np.clip(t_cmd, 0.0, max_t)
        return t_cmd / max_t

    def pusher_available_thrust(self, airspeed_ms: float) -> float:
        ratio = max(0.0, airspeed_ms) / self.p.pusher_pitch_speed_ms
        return float(self.p.pusher_max_static_thrust_n * max(0.0, 1.0 - ratio * ratio))

    def pusher_power_for_thrust(self, thrust_n: float, airspeed_ms: float, rho: float) -> float:
        """Electrical power (W) required by pusher prop for given thrust and airspeed."""
        t = max(0.0, thrust_n)
        if t < 1e-4:
            return 0.0
        a_disk = self.p.pusher_disk_area_m2
        v_h = np.sqrt(t / (2.0 * rho * a_disk))
        v_in = -0.5 * max(0.0, airspeed_ms) + np.sqrt((0.5 * max(0.0, airspeed_ms)) ** 2 + v_h * v_h)
        p_ideal = t * (max(0.0, airspeed_ms) + v_in)
        eta = self.p.pusher_prop_efficiency * self.p.pusher_esc_efficiency
        return float(p_ideal / eta)

    def lift_power_for_thrusts(
        self, thrusts_n: np.ndarray, climb_rate_body_ms: float, rho: float
    ) -> float:
        """Momentum-theory electrical power (W) for the 4 vertical lift rotors."""
        a_disk = self.p.lift_disk_area_m2
        fm = self.p.lift_figure_of_merit
        eta = self.p.lift_esc_efficiency
        total_w = 0.0
        for t_val in thrusts_n:
            t = max(0.0, float(t_val))
            if t < 1e-3:
                continue
            v_h = np.sqrt(t / (2.0 * rho * a_disk))
            # Axial climb correction (clamped to avoid vortex-ring-state singularity)
            v_c = clamp(climb_rate_body_ms, -0.8 * v_h, 15.0)
            p_hover = (t * v_h) / fm
            p_climb = 0.5 * t * (v_c + np.sqrt(v_c * v_c + 4.0 * v_h * v_h)) / (2.0 * fm)
            # Small profile drag penalty for spinning unloaded prop
            total_w += max(p_hover * 0.85, p_climb) / eta
        return float(total_w)

    def step(
        self,
        dt: float,
        lift_throttle_cmd: np.ndarray,
        pusher_throttle_cmd: float,
        v_air_b: np.ndarray,
        rho: float,
        voltage_scale: float = 1.0,
    ) -> PropulsionOutput:
        """Advance first-order motor dynamics and return body forces/moments + power."""
        v_scale = clamp(voltage_scale, 0.72, 1.08)
        cmd_norm = np.clip(lift_throttle_cmd, 0.0, 1.0)
        t_lift_target = cmd_norm * self.p.lift_max_thrust_per_motor_n * v_scale

        alpha_lift = float(dt / (self.p.lift_motor_tau_s + dt))
        self.lift_thrusts_n = self.lift_thrusts_n + alpha_lift * (t_lift_target - self.lift_thrusts_n)

        va_fwd = max(0.0, float(v_air_b[0]))
        t_push_target = clamp(pusher_throttle_cmd, 0.0, 1.0) * self.pusher_available_thrust(va_fwd) * v_scale
        alpha_push = float(dt / (self.p.pusher_motor_tau_s + dt))
        self.pusher_thrust_n = self.pusher_thrust_n + alpha_push * (t_push_target - self.pusher_thrust_n)

        # Total lift force acts along -z_b; pusher acts along +x_b
        wrench_lift = self.mixer @ self.lift_thrusts_n
        force_b = np.array([self.pusher_thrust_n, 0.0, -wrench_lift[0]], dtype=float)
        moment_b = np.array([wrench_lift[1], wrench_lift[2], wrench_lift[3]], dtype=float)

        climb_rate_b = -float(v_air_b[2])
        p_lift = self.lift_power_for_thrusts(self.lift_thrusts_n, climb_rate_b, rho)
        p_push = self.pusher_power_for_thrust(self.pusher_thrust_n, va_fwd, rho)

        return PropulsionOutput(
            force_b=force_b,
            moment_b=moment_b,
            lift_thrusts_n=self.lift_thrusts_n.copy(),
            pusher_thrust_n=float(self.pusher_thrust_n),
            electrical_power_w=p_lift + p_push,
            lift_power_w=p_lift,
            pusher_power_w=p_push,
        )
