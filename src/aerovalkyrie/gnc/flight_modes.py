"""Autonomous VTOL mission finite-state machine."""

from __future__ import annotations

from enum import Enum

import numpy as np

from aerovalkyrie.config import MissionConfig, Waypoint


class FlightMode(str, Enum):
    PREFLIGHT = "PREFLIGHT"
    TAKEOFF_HOVER = "TAKEOFF_HOVER"
    TRANSITION_FWD = "TRANSITION_FWD"
    CRUISE = "CRUISE"
    LOITER = "LOITER"
    TRANSITION_REV = "TRANSITION_REV"
    APPROACH_HOVER = "APPROACH_HOVER"
    LAND = "LAND"
    COMPLETED = "COMPLETED"


class MissionStateMachine:
    """Supervises autonomous QuadPlane phases from launch to precision landing."""

    def __init__(self, mission: MissionConfig) -> None:
        self.mission = mission
        self.mode = FlightMode.PREFLIGHT
        self.wp_index = 0
        self.mode_timer_s = 0.0
        self.total_time_s = 0.0
        self.home_ned = np.array([0.0, 0.0, 0.0], dtype=float)
        self.transition_heading_rad = float(np.deg2rad(mission.transition_heading_deg))

    def reset(self) -> None:
        self.mode = FlightMode.PREFLIGHT
        self.wp_index = 0
        self.mode_timer_s = 0.0
        self.total_time_s = 0.0

    def _set_mode(self, new_mode: FlightMode) -> None:
        if new_mode != self.mode:
            self.mode = new_mode
            self.mode_timer_s = 0.0

    @property
    def current_waypoint(self) -> Waypoint | None:
        if not self.mission.waypoints:
            return None
        idx = min(self.wp_index, len(self.mission.waypoints) - 1)
        return self.mission.waypoints[idx]

    @property
    def prev_waypoint_ned(self) -> np.ndarray:
        if self.wp_index <= 0 or not self.mission.waypoints:
            return self.home_ned.copy()
        return self.mission.waypoints[self.wp_index - 1].ned

    def update(
        self,
        dt: float,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        airspeed_ms: float,
    ) -> FlightMode:
        self.mode_timer_s += dt
        self.total_time_s += dt
        alt = -float(pos_ned[2])
        horiz_home = float(np.linalg.norm(pos_ned[0:2] - self.home_ned[0:2]))
        vz_down = float(vel_ned[2])

        if self.mode == FlightMode.PREFLIGHT:
            if self.mode_timer_s >= 1.0:
                self._set_mode(FlightMode.TAKEOFF_HOVER)

        elif self.mode == FlightMode.TAKEOFF_HOVER:
            if alt >= self.mission.takeoff_clearance_alt_m - 2.0 and abs(vz_down) < 2.2:
                self._set_mode(FlightMode.TRANSITION_FWD)

        elif self.mode == FlightMode.TRANSITION_FWD:
            if airspeed_ms >= 19.2 and self.mode_timer_s >= 2.0:
                self._set_mode(FlightMode.CRUISE)
            elif self.mode_timer_s >= 16.0:
                self._set_mode(FlightMode.CRUISE)

        elif self.mode == FlightMode.CRUISE:
            wp = self.current_waypoint
            if wp is None:
                self._set_mode(FlightMode.TRANSITION_REV)
            else:
                dist = float(np.linalg.norm(pos_ned[0:2] - wp.ned[0:2]))
                if dist <= 55.0:
                    if self.wp_index < len(self.mission.waypoints) - 1:
                        self.wp_index += 1
                    else:
                        self._set_mode(FlightMode.LOITER)

        elif self.mode == FlightMode.LOITER:
            if self.mode_timer_s >= self.mission.loiter_duration_s:
                # Start reverse transition when roughly aligned toward home
                to_home = self.home_ned[0:2] - pos_ned[0:2]
                dist_home = float(np.linalg.norm(to_home))
                if dist_home < 260.0 or self.mode_timer_s >= self.mission.loiter_duration_s + 14.0:
                    self._set_mode(FlightMode.TRANSITION_REV)

        elif self.mode == FlightMode.TRANSITION_REV:
            if (airspeed_ms <= 6.5 and self.mode_timer_s >= 2.5) or self.mode_timer_s >= 16.0:
                self._set_mode(FlightMode.APPROACH_HOVER)

        elif self.mode == FlightMode.APPROACH_HOVER:
            ground_speed = float(np.linalg.norm(vel_ned[0:2]))
            if horiz_home <= self.mission.landing_acceptance_radius_m + 3.0 and ground_speed < 1.2:
                self._set_mode(FlightMode.LAND)
            elif self.mode_timer_s >= 75.0:
                self._set_mode(FlightMode.LAND)

        elif self.mode == FlightMode.LAND:
            if alt <= 0.18 and abs(vz_down) < 0.8 and self.mode_timer_s >= 1.5:
                self._set_mode(FlightMode.COMPLETED)

        return self.mode
