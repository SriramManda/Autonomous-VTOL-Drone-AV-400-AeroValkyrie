import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerovalkyrie.math_utils import (
    quat_from_euler,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    quat_to_euler,
    wrap_pi,
)


class TestMathUtils(unittest.TestCase):
    def test_euler_quaternion_roundtrip(self) -> None:
        cases = [
            (0.0, 0.0, 0.0),
            (0.25, -0.18, 1.12),
            (-0.42, 0.31, -2.35),
        ]
        for roll, pitch, yaw in cases:
            q = quat_from_euler(roll, pitch, yaw)
            r2, p2, y2 = quat_to_euler(q)
            self.assertAlmostEqual(roll, r2, places=6)
            self.assertAlmostEqual(pitch, p2, places=6)
            self.assertAlmostEqual(wrap_pi(yaw - y2), 0.0, places=6)

    def test_dcm_orthonormality(self) -> None:
        q = quat_from_euler(0.3, -0.2, 0.7)
        r = quat_to_dcm(q)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=10)

    def test_pitch_up_lifts_nose_toward_negative_down(self) -> None:
        q = quat_from_euler(0.0, np.deg2rad(15.0), 0.0)
        nose_ned = quat_to_dcm(q) @ np.array([1.0, 0.0, 0.0])
        self.assertLess(nose_ned[2], 0.0)  # Negative Down == Up

    def test_quat_mul_rotvec(self) -> None:
        q1 = quat_from_rotvec(np.array([0.0, 0.0, 0.4]))
        q2 = quat_from_rotvec(np.array([0.0, 0.0, -0.4]))
        prod = quat_normalize(quat_mul(q1, q2))
        np.testing.assert_allclose(prod, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
