import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerovalkyrie.config import load_vehicle_config
from aerovalkyrie.dynamics.aerodynamics import AerodynamicsModel
from aerovalkyrie.dynamics.atmosphere import AtmosphereModel, DrydenWindModel
from aerovalkyrie.dynamics.battery import BatteryModel
from aerovalkyrie.dynamics.propulsion import PropulsionModel
from aerovalkyrie.dynamics.rigid_body import ControlInputs, RigidBodyDynamics, RigidBodyState
from aerovalkyrie.math_utils import quat_from_euler


class TestDynamics(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_vehicle_config()
        self.atm = AtmosphereModel(0.0)
        self.wind = DrydenWindModel(np.zeros(3), intensity="none")
        self.aero = AerodynamicsModel(self.cfg)
        self.prop = PropulsionModel(self.cfg)
        self.dyn = RigidBodyDynamics(self.cfg, self.atm, self.wind, self.aero, self.prop)

    def test_hover_mixer_equilibrium(self) -> None:
        throttles = self.prop.allocate_lift_motors(self.cfg.weight_n, 0.0, 0.0, 0.0)
        np.testing.assert_allclose(throttles, throttles[0], atol=1e-6)
        self.assertGreater(throttles[0], 0.35)
        self.assertLess(throttles[0], 0.70)

    def test_hover_force_balance_maintains_altitude(self) -> None:
        self.prop.reset(hover_initialized=True)
        state = RigidBodyState(
            pos_ned=np.array([0.0, 0.0, -50.0]),
            vel_b=np.zeros(3),
            quat=quat_from_euler(0.0, 0.0, 0.0),
            omega_b=np.zeros(3),
        )
        thr = self.prop.allocate_lift_motors(self.cfg.weight_n, 0.0, 0.0, 0.0)
        ctrl = ControlInputs(lift_throttles=thr, pusher_throttle=0.0, elevator=0.0, aileron=0.0, rudder=0.0)
        for _ in range(50):
            state, _, _, _, _ = self.dyn.step(state, ctrl, 0.02)
        self.assertAlmostEqual(state.alt_agl_m, 50.0, delta=0.15)

    def test_battery_discharge_and_voltage_sag(self) -> None:
        bat = BatteryModel(self.cfg, initial_soc=1.0)
        s0 = bat.step(1.0, 1500.0)
        s1 = bat.step(10.0, 1500.0)
        self.assertLess(s1.soc, s0.soc)
        self.assertLess(s1.voltage_v, s1.open_circuit_v)
        self.assertGreater(s1.energy_used_wh, s0.energy_used_wh)
        self.assertGreater(s1.voltage_v, self.cfg.battery.empty_voltage_v)

    def test_exact_momentum_theory_hover_and_climb_power(self) -> None:
        rho = 1.079
        thrusts = np.array([self.cfg.weight_n / 4.0] * 4)
        vh = np.sqrt(thrusts[0] / (2.0 * rho * self.cfg.propulsion.lift_disk_area_m2))
        expected_hover_w = (
            4.0 * (thrusts[0] * vh / self.cfg.propulsion.lift_figure_of_merit)
            / self.cfg.propulsion.lift_esc_efficiency
        )
        actual_hover_w = self.prop.lift_power_for_thrusts(thrusts, 0.0, rho)
        self.assertAlmostEqual(actual_hover_w, expected_hover_w, delta=0.5)
        climb_w = self.prop.lift_power_for_thrusts(thrusts, 2.0, rho)
        self.assertGreater(climb_w, actual_hover_w)


if __name__ == "__main__":
    unittest.main()
