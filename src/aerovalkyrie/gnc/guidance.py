"""Nonlinear L1 fixed-wing path guidance and hover setpoint generation."""

from __future__ import annotations

import numpy as np

from aerovalkyrie.math_utils import clamp, wrap_pi


class L1Guidance:
    """Park-Deyst-How (2004) nonlinear L1 lateral acceleration guidance law."""

    def __init__(self, l1_period_s: float = 16.0, l1_damping: float = 0.75) -> None:
        self.l1_period_s = float(l1_period_s)
        self.l1_damping = float(l1_damping)

    def _l1_dist(self, ground_speed_ms: float) -> float:
        vg = max(ground_speed_ms, 8.0)
        return float((1.0 / np.pi) * self.l1_damping * self.l1_period_s * vg)

    def track_line(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        wp_prev_ned: np.ndarray,
        wp_next_ned: np.ndarray,
        max_bank_rad: float = 0.61,
    ) -> float:
        """Compute desired roll angle (rad) to track segment wp_prev -> wp_next."""
        p = pos_ned[0:2]
        v = vel_ned[0:2]
        vg = max(float(np.linalg.norm(v)), 8.0)
        track_dir = wp_next_ned[0:2] - wp_prev_ned[0:2]
        seg_len = float(np.linalg.norm(track_dir))
        if seg_len < 1e-3:
            return self.steer_to_point(pos_ned, vel_ned, wp_next_ned, max_bank_rad)

        t_hat = track_dir / seg_len
        n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)  # +90 deg (right in NED)

        rel = p - wp_prev_ned[0:2]
        along = float(np.dot(rel, t_hat))
        cross = float(np.dot(rel, n_hat))

        l1_d = self._l1_dist(vg)
        lookahead_along = clamp(along + np.sqrt(max(l1_d * l1_d - cross * cross, 16.0)), 0.0, seg_len + l1_d)
        target_pt = wp_prev_ned[0:2] + lookahead_along * t_hat

        los = target_pt - p
        eta = wrap_pi(float(np.arctan2(los[1], los[0]) - np.arctan2(v[1], v[0])))
        eta = clamp(eta, -np.pi * 0.48, np.pi * 0.48)

        l1_actual = max(float(np.linalg.norm(los)), 12.0)
        lat_acc = 2.0 * (vg * vg / l1_actual) * np.sin(eta)
        phi_cmd = float(np.arctan(lat_acc / 9.80665))
        return clamp(phi_cmd, -max_bank_rad, max_bank_rad)

    def steer_to_point(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        target_ned: np.ndarray,
        max_bank_rad: float = 0.61,
    ) -> float:
        p = pos_ned[0:2]
        v = vel_ned[0:2]
        vg = max(float(np.linalg.norm(v)), 8.0)
        los = target_ned[0:2] - p
        eta = wrap_pi(float(np.arctan2(los[1], los[0]) - np.arctan2(v[1], v[0])))
        eta = clamp(eta, -np.pi * 0.48, np.pi * 0.48)
        l1_d = self._l1_dist(vg)
        lat_acc = 2.0 * (vg * vg / l1_d) * np.sin(eta)
        return clamp(float(np.arctan(lat_acc / 9.80665)), -max_bank_rad, max_bank_rad)

    def loiter_circle(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        center_ned: np.ndarray,
        radius_m: float,
        clockwise: bool = True,
        max_bank_rad: float = 0.61,
    ) -> float:
        """Compute desired bank angle (rad) to orbit a circle around center_ned."""
        p = pos_ned[0:2]
        v = vel_ned[0:2]
        vg = max(float(np.linalg.norm(v)), 8.0)
        r_vec = p - center_ned[0:2]
        dist = max(float(np.linalg.norm(r_vec)), 1.0)
        r_hat = r_vec / dist

        # Tangent vector (+clockwise in NED: North -> East is +90 deg)
        if clockwise:
            t_hat = np.array([-r_hat[1], r_hat[0]], dtype=float)
            dir_sign = 1.0
        else:
            t_hat = np.array([r_hat[1], -r_hat[0]], dtype=float)
            dir_sign = -1.0

        radial_err = dist - radius_m
        l1_d = self._l1_dist(vg)
        # Orbit tangent + radial correction vector
        course_target = np.arctan2(t_hat[1], t_hat[0]) - dir_sign * np.arctan(radial_err / max(0.5 * l1_d, 10.0))
        vel_course = np.arctan2(v[1], v[0])
        eta = clamp(wrap_pi(float(course_target - vel_course)), -1.1, 1.1)

        lat_acc = 2.0 * (vg * vg / l1_d) * np.sin(eta) + dir_sign * (vg * vg / max(radius_m, 25.0))
        return clamp(float(np.arctan(lat_acc / 9.80665)), -max_bank_rad, max_bank_rad)


def compute_hover_setpoint(
    target_ned: np.ndarray,
    yaw_rad: float,
) -> tuple[np.ndarray, float]:
    """Return clipped target NED position and desired heading for multicopter hover."""
    return np.asarray(target_ned, dtype=float).copy(), wrap_pi(yaw_rad)
