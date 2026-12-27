"""Fixed-wing TECS energy controller + bank-to-turn attitude & surface loops."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.math_utils import clamp, quat_to_euler


@dataclass(frozen=True)
class FixedWingCommand:
    pusher_throttle: float
    elevator: float
    aileron: float
    rudder: float
    pitch_cmd_rad: float
    roll_cmd_rad: float


class FixedWingController:
    """Total Energy Control System (TECS) + cascaded fixed-wing attitude control.

    Note on control sign conventions matching AerodynamicsModel:
    - elevator > 0 -> trailing-edge down -> nose DOWN (cm_de < 0)
    - aileron  > 0 -> positive roll moment (+L, right wing down)
    - rudder   > 0 -> negative yaw moment (cn_dr < 0), so invert sign for +yaw damping
    """

    def __init__(self, config: VehicleConfig) -> None:
        self.cfg = config
        self._spd_int = 0.0
        self._alt_int = 0.0
        self._pitch_int = 0.0
        self._roll_int = 0.0

    def reset(self) -> None:
        self._spd_int = 0.0
        self._alt_int = 0.0
        self._pitch_int = 0.0
        self._roll_int = 0.0

    def compute(
        self,
        alt_m: float,
        airspeed_ms: float,
        vz_down_ms: float,
        quat: np.ndarray,
        omega_b: np.ndarray,
        target_alt_m: float,
        target_airspeed_ms: float,
        target_roll_rad: float,
        dt: float,
        override_pitch_rad: float | None = None,
        override_throttle: float | None = None,
    ) -> FixedWingCommand:
        roll, pitch, _ = quat_to_euler(quat)
        va = max(airspeed_ms, 5.0)
        climb_rate = -vz_down_ms

        # Desired climb rate from altitude error
        alt_err = target_alt_m - alt_m
        h_dot_cmd = clamp(0.28 * alt_err, -self.cfg.envelope.max_descent_rate_ms, self.cfg.envelope.max_climb_rate_ms)
        spd_err = target_airspeed_ms - airspeed_ms

        # Specific energy rates (m/s^2)
        g = 9.80665
        ste_err = (alt_err * g) / va + spd_err * 1.4
        sbe_err = (alt_err * g) / va - spd_err * 1.4

        self._spd_int = clamp(self._spd_int + ste_err * dt, -18.0, 18.0)
        self._alt_int = clamp(self._alt_int + sbe_err * dt, -14.0, 14.0)

        # Throttle manages total energy (altitude + speed)
        thr_trim = 0.34
        thr_cmd = thr_trim + 0.022 * ste_err + 0.004 * self._spd_int + 0.045 * (h_dot_cmd - climb_rate)
        pusher_thr = clamp(thr_cmd if override_throttle is None else override_throttle, 0.0, 1.0)

        # Pitch manages energy balance (trade airspeed for altitude)
        pitch_trim = 0.032
        pitch_cmd = pitch_trim + 0.011 * sbe_err + 0.0022 * self._alt_int + 0.042 * (h_dot_cmd - climb_rate)
        pitch_cmd = clamp(
            pitch_cmd if override_pitch_rad is None else override_pitch_rad,
            -0.24,
            self.cfg.envelope.max_pitch_rad,
        )

        roll_cmd = clamp(target_roll_rad, -self.cfg.envelope.max_bank_rad, self.cfg.envelope.max_bank_rad)

        # Inner attitude loops scaled smoothly with dynamic pressure
        q_scale = clamp((20.0 / va) ** 1.4, 0.55, 1.8)

        e_pitch = pitch_cmd - pitch
        self._pitch_int = clamp(self._pitch_int + e_pitch * dt, -0.35, 0.35)
        q_cmd = clamp(2.4 * e_pitch + 0.35 * self._pitch_int, -1.2, 1.2)
        eq = q_cmd - float(omega_b[1])
        # Negative sign because positive elevator produces nose-DOWN moment (cm_de < 0)
        elev_cmd = clamp(-(0.95 * eq + 0.15 * e_pitch) * q_scale, -1.0, 1.0)

        e_roll = roll_cmd - roll
        self._roll_int = clamp(self._roll_int + e_roll * dt, -0.25, 0.25)
        p_cmd = clamp(2.8 * e_roll + 0.2 * self._roll_int, -1.6, 1.6)
        ep = p_cmd - float(omega_b[0])
        ail_cmd = clamp((0.85 * ep + 0.15 * e_roll) * q_scale, -1.0, 1.0)

        # Turn coordination + yaw damping (invert sign because cn_dr < 0)
        r_coord = (g * np.tan(clamp(roll, -0.55, 0.55))) / va
        rud_cmd = clamp(-0.55 * (r_coord - float(omega_b[2])) * q_scale, -0.8, 0.8)

        return FixedWingCommand(
            pusher_throttle=float(pusher_thr),
            elevator=float(elev_cmd),
            aileron=float(ail_cmd),
            rudder=float(rud_cmd),
            pitch_cmd_rad=float(pitch_cmd),
            roll_cmd_rad=float(roll_cmd),
        )
