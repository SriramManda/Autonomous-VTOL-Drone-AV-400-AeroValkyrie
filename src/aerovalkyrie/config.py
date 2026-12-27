"""Strongly typed configuration dataclasses and TOML loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VEHICLE_CONFIG = REPO_ROOT / "configs" / "av400_nominal.toml"
DEFAULT_MISSION_CONFIG = REPO_ROOT / "configs" / "mission_alpine_survey.toml"


@dataclass(frozen=True)
class GeometryConfig:
    wing_span_m: float
    wing_chord_m: float
    wing_area_m2: float
    boom_half_span_m: float
    rotor_fore_arm_m: float
    rotor_aft_arm_m: float
    rotor_vert_offset_m: float
    pusher_arm_m: float

    @property
    def aspect_ratio(self) -> float:
        return (self.wing_span_m ** 2) / self.wing_area_m2


@dataclass(frozen=True)
class AeroConfig:
    cl0: float
    cl_alpha: float
    cl_q: float
    cl_de: float
    cl_max: float
    cl_min: float
    alpha_stall_rad: float
    alpha_blend_rad: float
    cd0: float
    oswald_e: float
    cd_fuselage_flat_m2: float
    cd_wing_flat_m2: float
    cy_beta: float
    cy_r: float
    cy_dr: float
    cm0: float
    cm_alpha: float
    cm_q: float
    cm_de: float
    cl_beta: float
    cl_p: float
    cl_r: float
    cl_da: float
    cl_dr: float
    cn_beta: float
    cn_p: float
    cn_r: float
    cn_da: float
    cn_dr: float
    max_elev_rad: float
    max_ail_rad: float
    max_rud_rad: float


@dataclass(frozen=True)
class PropulsionConfig:
    num_lift_rotors: int
    lift_prop_diameter_m: float
    lift_max_thrust_per_motor_n: float
    lift_motor_tau_s: float
    lift_torque_ratio_m: float
    lift_figure_of_merit: float
    lift_esc_efficiency: float
    pusher_prop_diameter_m: float
    pusher_max_static_thrust_n: float
    pusher_pitch_speed_ms: float
    pusher_motor_tau_s: float
    pusher_prop_efficiency: float
    pusher_esc_efficiency: float

    @property
    def lift_disk_area_m2(self) -> float:
        return float(np.pi * (0.5 * self.lift_prop_diameter_m) ** 2)

    @property
    def pusher_disk_area_m2(self) -> float:
        return float(np.pi * (0.5 * self.pusher_prop_diameter_m) ** 2)


@dataclass(frozen=True)
class BatteryConfig:
    cells_series: int
    nominal_voltage_v: float
    full_voltage_v: float
    empty_voltage_v: float
    capacity_ah: float
    internal_resistance_ohm: float
    avionics_power_w: float
    payload_power_w: float
    thermal_mass_j_per_k: float
    thermal_conv_w_per_k: float
    ambient_temp_c: float

    @property
    def total_energy_wh(self) -> float:
        return self.nominal_voltage_v * self.capacity_ah


@dataclass(frozen=True)
class EnvelopeConfig:
    cruise_airspeed_ms: float
    min_fw_airspeed_ms: float
    max_airspeed_ms: float
    transition_start_ms: float
    transition_end_ms: float
    max_climb_rate_ms: float
    max_descent_rate_ms: float
    max_bank_rad: float
    max_pitch_rad: float


@dataclass(frozen=True)
class VehicleConfig:
    name: str
    configuration: str
    mass_kg: float
    ixx_kgm2: float
    iyy_kgm2: float
    izz_kgm2: float
    ixz_kgm2: float
    geometry: GeometryConfig
    aero: AeroConfig
    propulsion: PropulsionConfig
    battery: BatteryConfig
    envelope: EnvelopeConfig

    @property
    def inertia_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.ixx_kgm2, 0.0, -self.ixz_kgm2],
                [0.0, self.iyy_kgm2, 0.0],
                [-self.ixz_kgm2, 0.0, self.izz_kgm2],
            ],
            dtype=float,
        )

    @property
    def weight_n(self) -> float:
        return self.mass_kg * 9.80665


@dataclass(frozen=True)
class Waypoint:
    north_m: float
    east_m: float
    alt_m: float
    airspeed_ms: float

    @property
    def ned(self) -> np.ndarray:
        return np.array([self.north_m, self.east_m, -self.alt_m], dtype=float)


@dataclass(frozen=True)
class EnvironmentConfig:
    base_altitude_msl_m: float = 1200.0
    isa_temp_offset_c: float = 0.0
    steady_wind_north_ms: float = 0.0
    steady_wind_east_ms: float = 0.0
    steady_wind_down_ms: float = 0.0
    turbulence_intensity: str = "light"
    seed: int = 42

    @property
    def steady_wind_ned(self) -> np.ndarray:
        return np.array(
            [self.steady_wind_north_ms, self.steady_wind_east_ms, self.steady_wind_down_ms],
            dtype=float,
        )


@dataclass(frozen=True)
class MissionConfig:
    name: str
    cruise_altitude_m: float
    cruise_airspeed_ms: float
    loiter_radius_m: float
    loiter_duration_s: float
    transition_heading_deg: float
    takeoff_clearance_alt_m: float
    landing_transition_alt_m: float
    landing_acceptance_radius_m: float
    max_duration_s: float
    dt_s: float
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    waypoints: tuple[Waypoint, ...] = ()


def load_vehicle_config(path: str | Path | None = None) -> VehicleConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_VEHICLE_CONFIG
    with cfg_path.open("rb") as f:
        raw = tomllib.load(f)

    v = raw["vehicle"]
    return VehicleConfig(
        name=v["name"],
        configuration=v["configuration"],
        mass_kg=float(v["mass_kg"]),
        ixx_kgm2=float(v["ixx_kgm2"]),
        iyy_kgm2=float(v["iyy_kgm2"]),
        izz_kgm2=float(v["izz_kgm2"]),
        ixz_kgm2=float(v["ixz_kgm2"]),
        geometry=GeometryConfig(**{k: float(val) for k, val in raw["geometry"].items()}),
        aero=AeroConfig(**{k: float(val) for k, val in raw["aerodynamics"].items()}),
        propulsion=PropulsionConfig(
            num_lift_rotors=int(raw["propulsion"]["num_lift_rotors"]),
            **{
                k: float(val)
                for k, val in raw["propulsion"].items()
                if k != "num_lift_rotors"
            },
        ),
        battery=BatteryConfig(
            cells_series=int(raw["battery"]["cells_series"]),
            **{
                k: float(val)
                for k, val in raw["battery"].items()
                if k != "cells_series"
            },
        ),
        envelope=EnvelopeConfig(**{k: float(val) for k, val in raw["envelope"].items()}),
    )


def load_mission_config(path: str | Path | None = None) -> MissionConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_MISSION_CONFIG
    with cfg_path.open("rb") as f:
        raw = tomllib.load(f)

    m = raw["mission"]
    e = raw["environment"]
    items = raw["waypoints"]["items"]

    wps = tuple(
        Waypoint(
            north_m=float(row[0]),
            east_m=float(row[1]),
            alt_m=float(row[2]),
            airspeed_ms=float(row[3]),
        )
        for row in items
    )
    env = EnvironmentConfig(
        base_altitude_msl_m=float(e["base_altitude_msl_m"]),
        isa_temp_offset_c=float(e["isa_temp_offset_c"]),
        steady_wind_north_ms=float(e["steady_wind_north_ms"]),
        steady_wind_east_ms=float(e["steady_wind_east_ms"]),
        steady_wind_down_ms=float(e["steady_wind_down_ms"]),
        turbulence_intensity=str(e["turbulence_intensity"]),
        seed=int(e["seed"]),
    )
    return MissionConfig(
        name=str(m["name"]),
        cruise_altitude_m=float(m["cruise_altitude_m"]),
        cruise_airspeed_ms=float(m["cruise_airspeed_ms"]),
        loiter_radius_m=float(m["loiter_radius_m"]),
        loiter_duration_s=float(m["loiter_duration_s"]),
        transition_heading_deg=float(m["transition_heading_deg"]),
        takeoff_clearance_alt_m=float(m["takeoff_clearance_alt_m"]),
        landing_transition_alt_m=float(m["landing_transition_alt_m"]),
        landing_acceptance_radius_m=float(m["landing_acceptance_radius_m"]),
        max_duration_s=float(m["max_duration_s"]),
        dt_s=float(m["dt_s"]),
        environment=env,
        waypoints=wps,
    )
