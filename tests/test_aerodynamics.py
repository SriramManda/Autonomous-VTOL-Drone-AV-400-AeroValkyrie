import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerovalkyrie.config import load_vehicle_config
from aerovalkyrie.dynamics.aerodynamics import AerodynamicsModel


class TestAerodynamics(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_vehicle_config()
        self.aero = AerodynamicsModel(self.cfg)

    def test_cruise_lift_to_drag_and_signs(self) -> None:
        # 22 m/s at 4 deg AoA
        va = 22.0
        alpha = np.deg2rad(4.0)
        v_air_b = np.array([va * np.cos(alpha), 0.0, va * np.sin(alpha)])
        out = self.aero.compute(v_air_b, np.zeros(3), 1.09, 0.0, 0.0, 0.0)
        self.assertGreater(out.lift_n, 100.0)
        self.assertGreater(out.drag_n, 5.0)
        self.assertGreater(out.cl / out.cd, 10.0)
        self.assertLess(out.force_b[2], 0.0)  # Lift points up (-z_b)

    def test_static_longitudinal_stability(self) -> None:
        cl_lo, _, cm_lo = self.aero.coefficients(np.deg2rad(0.0))
        cl_hi, _, cm_hi = self.aero.coefficients(np.deg2rad(6.0))
        self.assertGreater(cl_hi, cl_lo)
        self.assertLess(cm_hi, cm_lo)  # Cm_alpha < 0

    def test_post_stall_continuity_near_90_deg(self) -> None:
        v_vert = np.array([0.5, 0.0, 8.0])
        out = self.aero.compute(v_vert, np.zeros(3), 1.1, 0.0, 0.0, 0.0)
        self.assertTrue(np.all(np.isfinite(out.force_b)))
        self.assertTrue(np.all(np.isfinite(out.moment_b)))
        self.assertLess(out.force_b[2], 0.0)  # Drag resists downward motion (upward force)

    def test_control_surface_moment_signs(self) -> None:
        v_air = np.array([22.0, 0.0, 0.0])
        nose_down = self.aero.compute(v_air, np.zeros(3), 1.1, delta_e_norm=0.5, delta_a_norm=0.0, delta_r_norm=0.0)
        roll_right = self.aero.compute(v_air, np.zeros(3), 1.1, delta_e_norm=0.0, delta_a_norm=0.5, delta_r_norm=0.0)
        yaw_left = self.aero.compute(v_air, np.zeros(3), 1.1, delta_e_norm=0.0, delta_a_norm=0.0, delta_r_norm=0.5)
        self.assertLess(nose_down.moment_b[1], 0.0)   # +elev TE down -> -pitch moment
        self.assertGreater(roll_right.moment_b[0], 0.0)  # +ail -> +roll moment
        self.assertLess(yaw_left.moment_b[2], 0.0)    # +rud TE left -> -yaw moment (cn_dr < 0)

    def test_peak_cl_matches_stall_speed_envelope(self) -> None:
        alphas = np.linspace(0.0, np.deg2rad(20.0), 400)
        peak_cl = max(self.aero.coefficients(float(a))[0] for a in alphas)
        self.assertGreater(peak_cl, 1.25)
        # 1g stall speed at 1300 m MSL (rho ~ 1.079 kg/m^3) must stay below min_fw_airspeed_ms
        v_stall = np.sqrt(2.0 * self.cfg.weight_n / (1.079 * self.cfg.geometry.wing_area_m2 * peak_cl))
        self.assertLess(v_stall, self.cfg.envelope.min_fw_airspeed_ms)

    def test_dynamic_lift_incurs_drag_penalty(self) -> None:
        v_air = np.array([22.0, 0.0, 0.0])
        base = self.aero.compute(v_air, np.zeros(3), 1.1, delta_e_norm=0.0, delta_a_norm=0.0, delta_r_norm=0.0)
        elev = self.aero.compute(v_air, np.zeros(3), 1.1, delta_e_norm=0.5, delta_a_norm=0.0, delta_r_norm=0.0)
        self.assertGreater(elev.cd, base.cd)


if __name__ == "__main__":
    unittest.main()
