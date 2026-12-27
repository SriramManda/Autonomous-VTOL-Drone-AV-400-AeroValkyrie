import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerovalkyrie.dynamics.rigid_body import RigidBodyState
from aerovalkyrie.estimation.ekf import ErrorStateEKF
from aerovalkyrie.estimation.sensors import SensorSuite
from aerovalkyrie.math_utils import quat_from_euler, quat_to_dcm


class TestESKF(unittest.TestCase):
    def test_eskf_converges_under_constant_velocity(self) -> None:
        sensors = SensorSuite(seed=77, noise_scale=1.0)
        eskf = ErrorStateEKF()
        dt = 0.02
        vel_ned = np.array([15.0, -3.0, 0.0])
        quat = quat_from_euler(0.0, 0.0, np.arctan2(vel_ned[1], vel_ned[0]))
        vel_b = quat_to_dcm(quat).T @ vel_ned

        state = RigidBodyState(
            pos_ned=np.array([0.0, 0.0, -80.0]),
            vel_b=vel_b,
            quat=quat,
            omega_b=np.zeros(3),
        )
        eskf.reset(pos_ned=np.array([2.5, -2.0, -82.0]), vel_ned=vel_ned, quat=quat)
        spec_force = quat_to_dcm(quat).T @ np.array([0.0, 0.0, -9.80665])

        errs = []
        for _ in range(250):
            state.pos_ned += vel_ned * dt
            meas = sensors.sample(state, spec_force, 15.3, dt)
            est = eskf.update(meas, dt)
            errs.append(float(np.linalg.norm(est.pos_ned - state.pos_ned)))

        self.assertLess(np.mean(errs[-50:]), 1.2)
        self.assertTrue(np.all(np.isfinite(eskf.cov)))
        self.assertEqual(eskf.cov.shape, (16, 16))
        self.assertLess(abs(eskf.baro_bias_m - sensors.baro_bias_m), 0.35)


if __name__ == "__main__":
    unittest.main()
