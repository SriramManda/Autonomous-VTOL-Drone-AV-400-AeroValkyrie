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
    """Lambregts Total Energy Control System (TECS) + cascaded fixed-wing attitude control.

    Uses true specific energy rate errors:
      STE_dot = (h_dot_cmd - h_dot)/V + (V_dot_cmd - V_dot)/g  -> throttle
      SBE_dot = (h_dot_cmd - h_dot)/V - (V_dot_cmd - V_dot)/g  -> pitch attitude

    Control sign conventions matching AerodynamicsModel:
    - elevator > 0 -> trailing-edge down -> nose DOWN (cm_de < 0)
    - aileron  > 0 -> positive roll moment (+L, right wing down)
    - rudder   > 0 -> trailing-edge left -> nose LEFT (cn_dr < 0), so invert sign for +yaw damping
    """

    def __init__(self, config: VehicleConfig) -> None:
        self.cfg = config
        self._ste_int = 0.0
        self._sbe_int = 0.0
        self._pitch_int = 0.0
        self._roll_int = 0.0
        self._prev_va: float | None = None
        self._va_dot_filt = 0.0

    def reset(self) -> None:
        self._ste_int = 0.0
        self._sbe_int = 0.0
        self._pitch_int = 0.0
        self._roll_int = 0.0
        self._prev_va = None
        self._va_dot_filt = 0.0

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
        g = 9.80665

        # Low-pass filtered airspeed derivative (suppresses Pitot measurement noise)
        if self._prev_va is None:
            va_dot_raw = 0.0
        else:
            va_dot_raw = clamp((airspeed_ms - self._prev_va) / max(dt, 1e-3), -10.0, 10.0)
        self._prev_va = float(airspeed_ms)
        alpha_f = float(dt / (0.35 + dt))
        self._va_dot_filt += alpha_f * (va_dot_raw - self._va_dot_filt)

        # Desired flight-path angle (h_dot_cmd / V) and longitudinal acceleration (V_dot_cmd / g)
        alt_err = target_alt_m - alt_m
        h_dot_cmd = clamp(0.30 * alt_err, -self.cfg.envelope.max_descent_rate_ms, self.cfg.envelope.max_climb_rate_ms)
        gamma_cmd = clamp(h_dot_cmd / va, -0.22, 0.25)
        gamma_act = clamp(climb_rate / va, -0.4, 0.4)

        spd_err = target_airspeed_ms - airspeed_ms
        v_dot_cmd = clamp(0.45 * spd_err, -2.5, 2.5)

        # Dimensionless Lambregts specific total & balance energy rate errors
        ste_dot_err = (gamma_cmd - gamma_act) + (v_dot_cmd - self._va_dot_filt) / g
        sbe_dot_err = (gamma_cmd - gamma_act) - (v_dot_cmd - self._va_dot_filt) / g

        # Anti-windup: integrate only when overrides are inactive
        if override_throttle is None:
            self._ste_int = clamp(self._ste_int + ste_dot_err * dt, -1.6, 1.6)
        if override_pitch_rad is None:
            self._sbe_int = clamp(self._sbe_int + sbe_dot_err * dt, -0.9, 0.9)

        # Equilibrium cruise thrust feed-forward (drag / available thrust at target speed)
        thr_ff = 0.22 + 0.004 * max(0.0, target_airspeed_ms - 18.0)
        thr_cmd = thr_ff + 1.15 * ste_dot_err + 0.28 * self._ste_int + 0.045 * spd_err
        pusher_thr = clamp(thr_cmd if override_throttle is None else override_throttle, 0.0, 1.0)

        # Pitch manages energy balance (trade speed for altitude)
        pitch_trim = 0.055
        pitch_cmd = pitch_trim + 0.72 * sbe_dot_err + 0.22 * self._sbe_int + 0.008 * alt_err - 0.016 * spd_err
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
