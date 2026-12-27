"""Full 6-DOF quaternion rigid-body equations of motion with RK4 integration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.dynamics.aerodynamics import AeroForces, AerodynamicsModel
from aerovalkyrie.dynamics.atmosphere import AtmosphereModel, DrydenWindModel
from aerovalkyrie.dynamics.propulsion import PropulsionModel, PropulsionOutput
from aerovalkyrie.math_utils import quat_derivative, quat_normalize, quat_to_dcm


G_NED = np.array([0.0, 0.0, 9.80665], dtype=float)


@dataclass
class RigidBodyState:
    pos_ned: np.ndarray      # [N, E, D] (m)
    vel_b: np.ndarray        # [u, v, w] body FRD velocity (m/s)
    quat: np.ndarray         # [w, x, y, z] Body -> NED unit quaternion
    omega_b: np.ndarray      # [p, q, r] body angular rates (rad/s)

    def copy(self) -> RigidBodyState:
        return RigidBodyState(
            pos_ned=self.pos_ned.copy(),
            vel_b=self.vel_b.copy(),
            quat=self.quat.copy(),
            omega_b=self.omega_b.copy(),
        )

    @property
    def alt_agl_m(self) -> float:
        return float(-self.pos_ned[2])

    @property
    def vel_ned(self) -> np.ndarray:
        return quat_to_dcm(self.quat) @ self.vel_b


@dataclass
class ControlInputs:
    lift_throttles: np.ndarray  # [T0, T1, T2, T3] normalized in [0, 1]
    pusher_throttle: float      # normalized in [0, 1]
    elevator: float             # normalized in [-1, 1]
    aileron: float              # normalized in [-1, 1]
    rudder: float               # normalized in [-1, 1]


class RigidBodyDynamics:
    """Integrates 6-DOF Newton-Euler equations in Body FRD / Inertial NED frames."""

    def __init__(
        self,
        config: VehicleConfig,
        atmosphere: AtmosphereModel,
        wind_model: DrydenWindModel,
        aero: AerodynamicsModel,
        propulsion: PropulsionModel,
    ) -> None:
        self.cfg = config
        self.mass = config.mass_kg
        self.inertia = config.inertia_matrix
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.atmosphere = atmosphere
        self.wind_model = wind_model
        self.aero = aero
        self.propulsion = propulsion

    def _derivatives(
        self,
        state: RigidBodyState,
        force_prop_b: np.ndarray,
        moment_prop_b: np.ndarray,
        controls: ControlInputs,
        wind_ned: np.ndarray,
        rho: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, AeroForces]:
        r_nb = quat_to_dcm(state.quat)
        r_bn = r_nb.T

        v_air_b = state.vel_b - r_bn @ wind_ned
        aero_out = self.aero.compute(
            v_air_b=v_air_b,
            omega_b=state.omega_b,
            rho=rho,
            delta_e_norm=controls.elevator,
            delta_a_norm=controls.aileron,
            delta_r_norm=controls.rudder,
        )

        g_b = r_bn @ (self.mass * G_NED)
        total_force_b = aero_out.force_b + force_prop_b + g_b
        total_moment_b = aero_out.moment_b + moment_prop_b

        pos_dot = r_nb @ state.vel_b
        vel_b_dot = (total_force_b / self.mass) - np.cross(state.omega_b, state.vel_b)
        quat_dot = quat_derivative(state.quat, state.omega_b)
        omega_dot = self.inertia_inv @ (
            total_moment_b - np.cross(state.omega_b, self.inertia @ state.omega_b)
        )
        return pos_dot, vel_b_dot, quat_dot, omega_dot, aero_out

    def step(
        self,
        state: RigidBodyState,
        controls: ControlInputs,
        dt: float,
        voltage_scale: float = 1.0,
    ) -> tuple[RigidBodyState, AeroForces, PropulsionOutput, np.ndarray, float]:
        """Advance rigid-body state by dt using RK4 with frozen actuator force over step."""
        alt_agl = max(0.0, state.alt_agl_m)
        atm = self.atmosphere.sample(alt_agl)
        r_nb = quat_to_dcm(state.quat)
        v_air_approx = state.vel_b - r_nb.T @ self.wind_model.steady_wind_ned
        va_approx = float(np.linalg.norm(v_air_approx))
        wind_ned = self.wind_model.step(dt, alt_agl, va_approx)

        v_air_b0 = state.vel_b - r_nb.T @ wind_ned
        prop_out = self.propulsion.step(
            dt=dt,
            lift_throttle_cmd=controls.lift_throttles,
            pusher_throttle_cmd=controls.pusher_throttle,
            v_air_b=v_air_b0,
            rho=atm.density_kgm3,
            voltage_scale=voltage_scale,
        )

        # Classic 4th-order Runge-Kutta integration
        k1p, k1v, k1q, k1w, aero_out = self._derivatives(
            state, prop_out.force_b, prop_out.moment_b, controls, wind_ned, atm.density_kgm3
        )
        s2 = RigidBodyState(
            pos_ned=state.pos_ned + 0.5 * dt * k1p,
            vel_b=state.vel_b + 0.5 * dt * k1v,
            quat=quat_normalize(state.quat + 0.5 * dt * k1q),
            omega_b=state.omega_b + 0.5 * dt * k1w,
        )
        k2p, k2v, k2q, k2w, _ = self._derivatives(
            s2, prop_out.force_b, prop_out.moment_b, controls, wind_ned, atm.density_kgm3
        )
        s3 = RigidBodyState(
            pos_ned=state.pos_ned + 0.5 * dt * k2p,
            vel_b=state.vel_b + 0.5 * dt * k2v,
            quat=quat_normalize(state.quat + 0.5 * dt * k2q),
            omega_b=state.omega_b + 0.5 * dt * k2w,
        )
        k3p, k3v, k3q, k3w, _ = self._derivatives(
            s3, prop_out.force_b, prop_out.moment_b, controls, wind_ned, atm.density_kgm3
        )
        s4 = RigidBodyState(
            pos_ned=state.pos_ned + dt * k3p,
            vel_b=state.vel_b + dt * k3v,
            quat=quat_normalize(state.quat + dt * k3q),
            omega_b=state.omega_b + dt * k3w,
        )
        k4p, k4v, k4q, k4w, _ = self._derivatives(
            s4, prop_out.force_b, prop_out.moment_b, controls, wind_ned, atm.density_kgm3
        )

        next_state = RigidBodyState(
            pos_ned=state.pos_ned + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
            vel_b=state.vel_b + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
            quat=quat_normalize(state.quat + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)),
            omega_b=state.omega_b + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w),
        )

        # Flat-ground contact constraint (z_ned <= 0)
        if next_state.pos_ned[2] > 0.0:
            next_state.pos_ned[2] = 0.0
            v_ned = next_state.vel_ned
            if v_ned[2] > 0.0:
                v_ned[2] = 0.0
                v_ned[0] *= 0.2
                v_ned[1] *= 0.2
                next_state.vel_b = quat_to_dcm(next_state.quat).T @ v_ned
            next_state.omega_b *= 0.3

        return next_state, aero_out, prop_out, wind_ned, atm.density_kgm3
