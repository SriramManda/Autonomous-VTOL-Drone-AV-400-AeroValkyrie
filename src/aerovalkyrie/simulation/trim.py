"""Fixed-wing steady-level trim solver and flight-envelope polar analyzer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.dynamics.aerodynamics import AerodynamicsModel
from aerovalkyrie.dynamics.atmosphere import AtmosphereModel
from aerovalkyrie.dynamics.propulsion import PropulsionModel
from aerovalkyrie.math_utils import clamp


@dataclass(frozen=True)
class TrimPoint:
    airspeed_ms: float
    altitude_m: float
    alpha_rad: float
    elevator_norm: float
    pusher_throttle: float
    thrust_n: float
    cl: float
    cd: float
    lift_to_drag: float
    electrical_power_w: float
    residual_norm: float


@dataclass(frozen=True)
class EnvelopePoint:
    airspeed_ms: float
    alpha_deg: float
    cl: float
    cd: float
    lift_to_drag: float
    drag_n: float
    pusher_power_w: float
    total_power_w: float
    endurance_min: float
    range_km: float
    converged: bool = True


def solve_level_trim(
    config: VehicleConfig,
    airspeed_ms: float,
    altitude_m: float = 100.0,
    base_altitude_msl_m: float = 1200.0,
) -> TrimPoint:
    """Solve 1-g steady level fixed-wing trim for (alpha, elevator, pusher_throttle)."""
    atm = AtmosphereModel(base_altitude_msl_m=base_altitude_msl_m).sample(altitude_m)
    aero = AerodynamicsModel(config)
    prop = PropulsionModel(config)
    weight = config.weight_n

    def residual(x: np.ndarray) -> np.ndarray:
        alpha, de_norm, thr = float(x[0]), float(x[1]), float(x[2])
        v_air_b = np.array([airspeed_ms * np.cos(alpha), 0.0, airspeed_ms * np.sin(alpha)], dtype=float)
        aero_out = aero.compute(
            v_air_b=v_air_b,
            omega_b=np.zeros(3),
            rho=atm.density_kgm3,
            delta_e_norm=de_norm,
            delta_a_norm=0.0,
            delta_r_norm=0.0,
        )
        t_avail = prop.pusher_available_thrust(airspeed_ms * np.cos(alpha))
        t_push = thr * t_avail

        # Rotate gravity into body frame (pitch == alpha in level flight)
        gx_b = -weight * np.sin(alpha)
        gz_b = weight * np.cos(alpha)

        fx_net = aero_out.force_b[0] + t_push + gx_b
        fz_net = aero_out.force_b[2] + gz_b
        my_net = aero_out.moment_b[1]
        return np.array([fx_net / weight, fz_net / weight, my_net / (weight * 0.15)], dtype=float)

    x0 = np.array([0.04, 0.0, 0.35], dtype=float)
    sol = least_squares(
        residual,
        x0,
        bounds=([-0.15, -1.0, 0.0], [0.28, 1.0, 1.0]),
        xtol=1e-10,
        ftol=1e-10,
    )
    alpha, de_norm, thr = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    v_air_b = np.array([airspeed_ms * np.cos(alpha), 0.0, airspeed_ms * np.sin(alpha)], dtype=float)
    aero_out = aero.compute(v_air_b, np.zeros(3), atm.density_kgm3, de_norm, 0.0, 0.0)
    t_push = thr * prop.pusher_available_thrust(airspeed_ms * np.cos(alpha))
    p_elec = prop.pusher_power_for_thrust(t_push, airspeed_ms, atm.density_kgm3)
    ld = aero_out.cl / max(aero_out.cd, 1e-6)

    return TrimPoint(
        airspeed_ms=float(airspeed_ms),
        altitude_m=float(altitude_m),
        alpha_rad=alpha,
        elevator_norm=de_norm,
        pusher_throttle=thr,
        thrust_n=float(t_push),
        cl=aero_out.cl,
        cd=aero_out.cd,
        lift_to_drag=float(ld),
        electrical_power_w=float(p_elec),
        residual_norm=float(np.linalg.norm(sol.fun)),
    )


def compute_flight_envelope(
    config: VehicleConfig,
    airspeeds_ms: np.ndarray | None = None,
    altitude_m: float = 100.0,
    base_altitude_msl_m: float = 1200.0,
    usable_soc: float = 0.80,
    residual_tol: float = 1e-3,
    include_unconverged: bool = False,
) -> list[EnvelopePoint]:
    """Sweep steady level flight across airspeeds to produce power/endurance/range curves.

    By default, non-converged (sub-stall) trim points where residual_norm >= residual_tol
    are excluded so envelope plots never display invalid clamped solutions.
    """
    if airspeeds_ms is None:
        airspeeds_ms = np.linspace(14.0, 31.0, 35)

    usable_energy_wh = config.battery.total_energy_wh * clamp(usable_soc, 0.1, 1.0)
    hotel_w = config.battery.avionics_power_w + config.battery.payload_power_w

    points: list[EnvelopePoint] = []
    for va in airspeeds_ms:
        trim = solve_level_trim(config, float(va), altitude_m, base_altitude_msl_m)
        converged = trim.residual_norm < residual_tol
        if not converged and not include_unconverged:
            continue
        total_w = trim.electrical_power_w + hotel_w
        endurance_h = usable_energy_wh / max(total_w, 1.0)
        range_km = (float(va) * endurance_h * 3600.0) / 1000.0
        points.append(
            EnvelopePoint(
                airspeed_ms=float(va),
                alpha_deg=float(np.rad2deg(trim.alpha_rad)),
                cl=trim.cl,
                cd=trim.cd,
                lift_to_drag=trim.lift_to_drag,
                drag_n=float(trim.thrust_n),
                pusher_power_w=trim.electrical_power_w,
                total_power_w=total_w,
                endurance_min=endurance_h * 60.0,
                range_km=range_km,
                converged=converged,
            )
        )
    return points
