"""Closed-loop 6-DOF autonomous VTOL mission simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import MissionConfig, VehicleConfig
from aerovalkyrie.dynamics.aerodynamics import AerodynamicsModel
from aerovalkyrie.dynamics.atmosphere import AtmosphereModel, DrydenWindModel
from aerovalkyrie.dynamics.battery import BatteryModel
from aerovalkyrie.dynamics.propulsion import PropulsionModel
from aerovalkyrie.dynamics.rigid_body import ControlInputs, RigidBodyDynamics, RigidBodyState
from aerovalkyrie.estimation.ekf import ErrorStateEKF
from aerovalkyrie.estimation.sensors import SensorSuite, compute_specific_force_body
from aerovalkyrie.gnc.flight_modes import FlightMode, MissionStateMachine
from aerovalkyrie.gnc.fw_controller import FixedWingController
from aerovalkyrie.gnc.guidance import L1Guidance
from aerovalkyrie.gnc.mc_controller import MulticopterController
from aerovalkyrie.gnc.transition import TransitionManager
from aerovalkyrie.math_utils import clamp, quat_from_euler, quat_to_dcm, quat_to_euler


@dataclass
class MissionTelemetry:
    time_s: np.ndarray
    pos_ned: np.ndarray
    est_pos_ned: np.ndarray
    vel_ned: np.ndarray
    est_vel_ned: np.ndarray
    euler_rad: np.ndarray
    est_euler_rad: np.ndarray
    omega_b: np.ndarray
    airspeed_ms: np.ndarray
    alpha_deg: np.ndarray
    beta_deg: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    lift_to_drag: np.ndarray
    wind_ned: np.ndarray
    lift_thrust_total_n: np.ndarray
    pusher_thrust_n: np.ndarray
    lift_power_w: np.ndarray
    pusher_power_w: np.ndarray
    total_power_w: np.ndarray
    battery_soc: np.ndarray
    battery_voltage_v: np.ndarray
    battery_temp_c: np.ndarray
    energy_used_wh: np.ndarray
    fw_blend: np.ndarray
    elevator_cmd: np.ndarray
    aileron_cmd: np.ndarray
    rudder_cmd: np.ndarray
    modes: list[str]
    eskf_pos_std_m: np.ndarray
    eskf_pos_nees: np.ndarray
    eskf_baro_bias_m: np.ndarray
    eskf_baro_bias_std_m: np.ndarray
    true_baro_bias_m: float


@dataclass
class MissionResult:
    telemetry: MissionTelemetry
    summary: dict[str, float | str | bool]


class MissionSimulator:
    """Runs an end-to-end autonomous QuadPlane mission with ESKF state feedback."""

    def __init__(self, vehicle: VehicleConfig, mission: MissionConfig) -> None:
        self.vehicle = vehicle
        self.mission = mission

    def run(
        self,
        initial_soc: float = 1.0,
        sensor_noise_scale: float = 1.0,
        use_eskf_feedback: bool = True,
    ) -> MissionResult:
        env = self.mission.environment
        dt = self.mission.dt_s
        n_steps = int(self.mission.max_duration_s / dt)

        atmosphere = AtmosphereModel(
            base_altitude_msl_m=env.base_altitude_msl_m,
            isa_temp_offset_c=env.isa_temp_offset_c,
        )
        wind_model = DrydenWindModel(
            steady_wind_ned=env.steady_wind_ned,
            intensity=env.turbulence_intensity,
            seed=env.seed,
        )
        aero = AerodynamicsModel(self.vehicle)
        prop = PropulsionModel(self.vehicle)
        battery = BatteryModel(self.vehicle, initial_soc=initial_soc)
        dynamics = RigidBodyDynamics(self.vehicle, atmosphere, wind_model, aero, prop)

        sensors = SensorSuite(seed=env.seed + 1000, noise_scale=sensor_noise_scale)
        eskf = ErrorStateEKF()
        fsm = MissionStateMachine(self.mission)
        l1 = L1Guidance(l1_period_s=15.0, l1_damping=0.75)
        mc = MulticopterController(self.vehicle, prop)
        fw = FixedWingController(self.vehicle)
        trans = TransitionManager(self.vehicle)

        init_yaw = float(np.deg2rad(self.mission.transition_heading_deg))
        init_quat = quat_from_euler(0.0, 0.0, init_yaw)
        state = RigidBodyState(
            pos_ned=np.array([0.0, 0.0, 0.0], dtype=float),
            vel_b=np.zeros(3, dtype=float),
            quat=init_quat,
            omega_b=np.zeros(3, dtype=float),
        )
        eskf.reset(pos_ned=state.pos_ned, vel_ned=np.zeros(3), quat=state.quat)

        # Pre-allocate telemetry buffers
        t_buf = np.zeros(n_steps, dtype=float)
        pos_buf = np.zeros((n_steps, 3), dtype=float)
        epos_buf = np.zeros((n_steps, 3), dtype=float)
        vel_buf = np.zeros((n_steps, 3), dtype=float)
        evel_buf = np.zeros((n_steps, 3), dtype=float)
        eul_buf = np.zeros((n_steps, 3), dtype=float)
        eeul_buf = np.zeros((n_steps, 3), dtype=float)
        omg_buf = np.zeros((n_steps, 3), dtype=float)
        va_buf = np.zeros(n_steps, dtype=float)
        alpha_buf = np.zeros(n_steps, dtype=float)
        beta_buf = np.zeros(n_steps, dtype=float)
        cl_buf = np.zeros(n_steps, dtype=float)
        cd_buf = np.zeros(n_steps, dtype=float)
        ld_buf = np.zeros(n_steps, dtype=float)
        wind_buf = np.zeros((n_steps, 3), dtype=float)
        t_lift_buf = np.zeros(n_steps, dtype=float)
        t_push_buf = np.zeros(n_steps, dtype=float)
        p_lift_buf = np.zeros(n_steps, dtype=float)
        p_push_buf = np.zeros(n_steps, dtype=float)
        p_tot_buf = np.zeros(n_steps, dtype=float)
        soc_buf = np.zeros(n_steps, dtype=float)
        volt_buf = np.zeros(n_steps, dtype=float)
        temp_buf = np.zeros(n_steps, dtype=float)
        eng_buf = np.zeros(n_steps, dtype=float)
        blend_buf = np.zeros(n_steps, dtype=float)
        de_buf = np.zeros(n_steps, dtype=float)
        da_buf = np.zeros(n_steps, dtype=float)
        dr_buf = np.zeros(n_steps, dtype=float)
        std_buf = np.zeros((n_steps, 3), dtype=float)
        nees_buf = np.zeros(n_steps, dtype=float)
        baro_bias_buf = np.zeros(n_steps, dtype=float)
        baro_bias_std_buf = np.zeros(n_steps, dtype=float)
        modes: list[str] = []

        last_spec_force = np.array([0.0, 0.0, -9.80665], dtype=float)
        last_va = 0.0
        max_alt_m = 0.0
        max_speed_ms = 0.0
        max_ld = 0.0
        distance_flown_m = 0.0
        transition_fwd_start: float | None = None
        transition_fwd_end: float | None = None
        rev_fw_latch = 1.0
        final_idx = n_steps

        for i in range(n_steps):
            t_now = i * dt
            meas = sensors.sample(state, last_spec_force, last_va, dt)
            est = eskf.update(meas, dt)

            if use_eskf_feedback:
                nav_pos = est.pos_ned
                nav_vel = est.vel_ned
                nav_quat = est.quat
                nav_omega = meas.imu_gyro_b - est.gyro_bias
                nav_va = meas.airspeed_ms
            else:
                nav_pos = state.pos_ned
                nav_vel = state.vel_ned
                nav_quat = state.quat
                nav_omega = state.omega_b
                nav_va = last_va

            prev_mode = fsm.mode
            mode = fsm.update(dt, nav_pos, nav_vel, nav_va)
            if mode == FlightMode.TRANSITION_FWD and prev_mode != FlightMode.TRANSITION_FWD:
                transition_fwd_start = t_now
            if prev_mode == FlightMode.TRANSITION_FWD and mode == FlightMode.CRUISE:
                transition_fwd_end = t_now
            if mode == FlightMode.TRANSITION_REV and prev_mode != FlightMode.TRANSITION_REV:
                rev_fw_latch = 0.65

            # Compute controls per flight mode
            nav_alt = -float(nav_pos[2])
            lift_cmd = np.zeros(4, dtype=float)
            pusher_cmd = 0.0
            elev_cmd = 0.0
            ail_cmd = 0.0
            rud_cmd = 0.0
            fw_w = 0.0

            if mode == FlightMode.PREFLIGHT:
                mc.reset()
                fw.reset()
                lift_cmd = np.zeros(4, dtype=float)

            elif mode == FlightMode.TAKEOFF_HOVER:
                target = np.array([0.0, 0.0, -self.mission.takeoff_clearance_alt_m], dtype=float)
                mc_out = mc.compute_position_hold(
                    nav_pos, nav_vel, nav_quat, nav_omega, target, init_yaw, dt, max_climb_ms=4.0
                )
                lift_cmd = mc_out.lift_throttles
                fw_w = 0.0

            elif mode == FlightMode.TRANSITION_FWD:
                # Hold climb/level altitude & heading on lift rotors while pusher accelerates past stall
                alt_target = self.mission.takeoff_clearance_alt_m + 6.0
                vz_target = clamp(-0.75 * (alt_target - nav_alt), -2.5, 1.5)
                mc_out = mc.compute_velocity(
                    vel_ned=nav_vel,
                    quat=nav_quat,
                    omega_b=nav_omega,
                    target_vel_ned=np.array(
                        [
                            float(nav_vel[0]),
                            float(nav_vel[1]),
                            vz_target,
                        ],
                        dtype=float,
                    ),
                    target_yaw_rad=init_yaw,
                    dt=dt,
                    max_tilt_rad=0.14,
                )
                # Keep wings level and gentle pitch-up during acceleration
                mc_att = mc.compute_attitude(
                    quat=nav_quat,
                    omega_b=nav_omega,
                    total_thrust_n=mc_out.total_thrust_n,
                    roll_cmd_rad=0.0,
                    pitch_cmd_rad=0.03,
                    yaw_cmd_rad=init_yaw,
                    dt=dt,
                )
                fw_out = fw.compute(
                    alt_m=nav_alt,
                    airspeed_ms=nav_va,
                    vz_down_ms=float(nav_vel[2]),
                    quat=nav_quat,
                    omega_b=nav_omega,
                    target_alt_m=alt_target,
                    target_airspeed_ms=self.mission.cruise_airspeed_ms,
                    target_roll_rad=0.0,
                    dt=dt,
                    override_pitch_rad=0.035,
                    override_throttle=0.95,
                )
                lift_cmd, pusher_cmd, elev_cmd, ail_cmd, rud_cmd, fw_w = trans.blend_controls(
                    airspeed_ms=nav_va,
                    mc_throttles=mc_att.lift_throttles,
                    pusher_throttle=fw_out.pusher_throttle,
                    elev=fw_out.elevator,
                    ail=fw_out.aileron,
                    rud=fw_out.rudder,
                )

            elif mode == FlightMode.CRUISE:
                wp = fsm.current_waypoint
                assert wp is not None
                roll_cmd = l1.track_line(
                    nav_pos, nav_vel, fsm.prev_waypoint_ned, wp.ned, self.vehicle.envelope.max_bank_rad
                )
                fw_out = fw.compute(
                    alt_m=nav_alt,
                    airspeed_ms=nav_va,
                    vz_down_ms=float(nav_vel[2]),
                    quat=nav_quat,
                    omega_b=nav_omega,
                    target_alt_m=wp.alt_m,
                    target_airspeed_ms=wp.airspeed_ms,
                    target_roll_rad=roll_cmd,
                    dt=dt,
                )
                pusher_cmd = fw_out.pusher_throttle
                elev_cmd = fw_out.elevator
                ail_cmd = fw_out.aileron
                rud_cmd = fw_out.rudder
                fw_w = 1.0

            elif mode == FlightMode.LOITER:
                loiter_center = np.array([150.0, -70.0, -self.mission.landing_transition_alt_m - 15.0])
                roll_cmd = l1.loiter_circle(
                    nav_pos,
                    nav_vel,
                    loiter_center,
                    radius_m=self.mission.loiter_radius_m,
                    clockwise=True,
                    max_bank_rad=self.vehicle.envelope.max_bank_rad,
                )
                fw_out = fw.compute(
                    alt_m=nav_alt,
                    airspeed_ms=nav_va,
                    vz_down_ms=float(nav_vel[2]),
                    quat=nav_quat,
                    omega_b=nav_omega,
                    target_alt_m=self.mission.landing_transition_alt_m + 15.0,
                    target_airspeed_ms=19.0,
                    target_roll_rad=roll_cmd,
                    dt=dt,
                )
                pusher_cmd = fw_out.pusher_throttle
                elev_cmd = fw_out.elevator
                ail_cmd = fw_out.aileron
                rud_cmd = fw_out.rudder
                fw_w = 1.0

            elif mode == FlightMode.TRANSITION_REV:
                # Cut pusher, bleed airspeed toward home pad while lifting on rotors
                to_home = fsm.home_ned[0:2] - nav_pos[0:2]
                heading_home = float(np.arctan2(to_home[1], to_home[0]))
                target = np.array([0.0, 0.0, -self.mission.landing_transition_alt_m], dtype=float)
                mc_out = mc.compute_position_hold(
                    nav_pos,
                    nav_vel,
                    nav_quat,
                    nav_omega,
                    target,
                    heading_home,
                    dt,
                    max_horiz_speed_ms=7.0,
                    max_descent_ms=2.2,
                )
                fw_out = fw.compute(
                    alt_m=nav_alt,
                    airspeed_ms=nav_va,
                    vz_down_ms=float(nav_vel[2]),
                    quat=nav_quat,
                    omega_b=nav_omega,
                    target_alt_m=self.mission.landing_transition_alt_m,
                    target_airspeed_ms=0.0,
                    target_roll_rad=0.0,
                    dt=dt,
                    override_pitch_rad=0.08,
                    override_throttle=0.0,
                )
                # Monotonically latch FW blend downward so wind gusts never re-engage the wing
                w_fw = min(rev_fw_latch, trans.fw_blend(nav_va) * 0.65)
                rev_fw_latch = w_fw
                w_mc = max(0.55, 1.0 - w_fw)
                lift_cmd = np.clip(mc_out.lift_throttles * w_mc, 0.0, 1.0)
                pusher_cmd = 0.0
                elev_cmd = fw_out.elevator * w_fw
                ail_cmd = fw_out.aileron * w_fw
                rud_cmd = fw_out.rudder * w_fw
                fw_w = w_fw

            elif mode == FlightMode.APPROACH_HOVER:
                target = np.array([0.0, 0.0, -min(max(nav_alt, 20.0), 34.0)], dtype=float)
                mc_out = mc.compute_position_hold(
                    nav_pos,
                    nav_vel,
                    nav_quat,
                    nav_omega,
                    target,
                    init_yaw,
                    dt,
                    max_horiz_speed_ms=11.0,
                    max_descent_ms=2.2,
                )
                lift_cmd = mc_out.lift_throttles
                fw_w = 0.0

            elif mode == FlightMode.LAND:
                # Smooth vertical descent with flare below 6 m AGL
                vz_down = 0.55 if nav_alt < 6.0 else 1.85
                target = np.array([0.0, 0.0, 0.0], dtype=float)
                mc_out = mc.compute_position_hold(
                    nav_pos,
                    nav_vel,
                    nav_quat,
                    nav_omega,
                    target,
                    init_yaw,
                    dt,
                    max_horiz_speed_ms=5.5,
                    feedforward_vz_down_ms=vz_down,
                )
                lift_cmd = mc_out.lift_throttles
                fw_w = 0.0

            elif mode == FlightMode.COMPLETED:
                lift_cmd = np.zeros(4, dtype=float)
                final_idx = i
                break

            controls = ControlInputs(
                lift_throttles=lift_cmd,
                pusher_throttle=pusher_cmd,
                elevator=elev_cmd,
                aileron=ail_cmd,
                rudder=rud_cmd,
            )

            v_scale = battery.voltage_v / self.vehicle.battery.nominal_voltage_v
            prev_pos = state.pos_ned.copy()
            state, aero_out, prop_out, wind_ned, _ = dynamics.step(state, controls, dt, voltage_scale=v_scale)
            bat_state = battery.step(dt, prop_out.electrical_power_w)

            last_spec_force = compute_specific_force_body(
                aero_out.force_b, prop_out.force_b, self.vehicle.mass_kg
            )
            last_va = aero_out.airspeed_ms

            distance_flown_m += float(np.linalg.norm(state.pos_ned - prev_pos))
            max_alt_m = max(max_alt_m, state.alt_agl_m)
            max_speed_ms = max(max_speed_ms, aero_out.airspeed_ms)
            ld_val = aero_out.cl / max(aero_out.cd, 1e-4) if fw_w > 0.85 else 0.0
            max_ld = max(max_ld, ld_val)

            t_buf[i] = t_now
            pos_buf[i] = state.pos_ned
            epos_buf[i] = est.pos_ned
            vel_buf[i] = state.vel_ned
            evel_buf[i] = est.vel_ned
            eul_buf[i] = quat_to_euler(state.quat)
            eeul_buf[i] = quat_to_euler(est.quat)
            omg_buf[i] = state.omega_b
            va_buf[i] = aero_out.airspeed_ms
            alpha_buf[i] = np.rad2deg(aero_out.alpha_rad)
            beta_buf[i] = np.rad2deg(aero_out.beta_rad)
            cl_buf[i] = aero_out.cl
            cd_buf[i] = aero_out.cd
            ld_buf[i] = ld_val
            wind_buf[i] = wind_ned
            t_lift_buf[i] = float(np.sum(prop_out.lift_thrusts_n))
            t_push_buf[i] = prop_out.pusher_thrust_n
            p_lift_buf[i] = prop_out.lift_power_w
            p_push_buf[i] = prop_out.pusher_power_w
            p_tot_buf[i] = bat_state.power_w
            soc_buf[i] = bat_state.soc
            volt_buf[i] = bat_state.voltage_v
            temp_buf[i] = bat_state.temp_c
            eng_buf[i] = bat_state.energy_used_wh
            blend_buf[i] = fw_w
            de_buf[i] = elev_cmd
            da_buf[i] = ail_cmd
            dr_buf[i] = rud_cmd
            std_buf[i] = est.pos_std_m
            e_pos = est.pos_ned - state.pos_ned
            nees_buf[i] = float(e_pos.T @ np.linalg.solve(est.pos_cov, e_pos))
            baro_bias_buf[i] = est.baro_bias_m
            baro_bias_std_buf[i] = est.baro_bias_std_m
            modes.append(mode.value)

        sl = slice(0, final_idx)
        telemetry = MissionTelemetry(
            time_s=t_buf[sl],
            pos_ned=pos_buf[sl],
            est_pos_ned=epos_buf[sl],
            vel_ned=vel_buf[sl],
            est_vel_ned=evel_buf[sl],
            euler_rad=eul_buf[sl],
            est_euler_rad=eeul_buf[sl],
            omega_b=omg_buf[sl],
            airspeed_ms=va_buf[sl],
            alpha_deg=alpha_buf[sl],
            beta_deg=beta_buf[sl],
            cl=cl_buf[sl],
            cd=cd_buf[sl],
            lift_to_drag=ld_buf[sl],
            wind_ned=wind_buf[sl],
            lift_thrust_total_n=t_lift_buf[sl],
            pusher_thrust_n=t_push_buf[sl],
            lift_power_w=p_lift_buf[sl],
            pusher_power_w=p_push_buf[sl],
            total_power_w=p_tot_buf[sl],
            battery_soc=soc_buf[sl],
            battery_voltage_v=volt_buf[sl],
            battery_temp_c=temp_buf[sl],
            energy_used_wh=eng_buf[sl],
            fw_blend=blend_buf[sl],
            elevator_cmd=de_buf[sl],
            aileron_cmd=da_buf[sl],
            rudder_cmd=dr_buf[sl],
            modes=modes[:final_idx],
            eskf_pos_std_m=std_buf[sl],
            eskf_pos_nees=nees_buf[sl],
            eskf_baro_bias_m=baro_bias_buf[sl],
            eskf_baro_bias_std_m=baro_bias_std_buf[sl],
            true_baro_bias_m=float(sensors.baro_bias_m),
        )

        pos_err_vec = telemetry.est_pos_ned - telemetry.pos_ned
        pos_err = np.linalg.norm(pos_err_vec, axis=1)
        within_3sig = np.abs(pos_err_vec) <= 3.0 * telemetry.eskf_pos_std_m
        landing_err = float(np.linalg.norm(state.pos_ned[0:2]))
        on_pad_limit_m = self.mission.landing_acceptance_radius_m + 1.0
        touchdown = fsm.mode == FlightMode.COMPLETED
        completed = bool(touchdown and landing_err <= on_pad_limit_m)
        final_mode_label = (
            "COMPLETED"
            if completed
            else ("OFF_PAD_LAND" if touchdown else fsm.mode.value)
        )
        cruise_mask = np.array([m == "CRUISE" for m in telemetry.modes], dtype=bool)
        mean_cruise_va = float(np.mean(telemetry.airspeed_ms[cruise_mask])) if np.any(cruise_mask) else 0.0
        trans_dur = (
            float(transition_fwd_end - transition_fwd_start)
            if transition_fwd_start is not None and transition_fwd_end is not None
            else -1.0
        )

        summary: dict[str, float | str | bool] = {
            "mission_name": self.mission.name,
            "completed": completed,
            "touchdown": touchdown,
            "final_mode": final_mode_label,
            "flight_time_s": float(telemetry.time_s[-1]) if final_idx > 0 else 0.0,
            "distance_flown_km": float(distance_flown_m / 1000.0),
            "max_altitude_m": float(max_alt_m),
            "max_airspeed_ms": float(max_speed_ms),
            "mean_cruise_airspeed_ms": mean_cruise_va,
            "peak_cruise_ld": float(max_ld),
            "forward_transition_time_s": trans_dur,
            "landing_error_m": landing_err,
            "energy_used_wh": float(battery.energy_used_wh),
            "final_soc_pct": float(battery.soc * 100.0),
            "min_battery_voltage_v": float(np.min(telemetry.battery_voltage_v)) if final_idx > 0 else 0.0,
            "peak_battery_temp_c": float(np.max(telemetry.battery_temp_c)) if final_idx > 0 else 0.0,
            "eskf_pos_rmse_m": float(np.sqrt(np.mean(pos_err ** 2))) if final_idx > 0 else 0.0,
            "eskf_mean_nees": float(np.mean(telemetry.eskf_pos_nees)) if final_idx > 0 else 0.0,
            "eskf_within_3sigma_pct": float(np.mean(within_3sig) * 100.0) if final_idx > 0 else 0.0,
            "eskf_rejected_updates": float(eskf.rejected_updates),
        }
        return MissionResult(telemetry=telemetry, summary=summary)
