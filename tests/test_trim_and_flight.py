import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerovalkyrie.config import load_vehicle_config
from aerovalkyrie.simulation.trim import compute_flight_envelope, solve_level_trim


class TestTrimAndEnvelope(unittest.TestCase):
    def test_cruise_trim_converges(self) -> None:
        cfg = load_vehicle_config()
        trim = solve_level_trim(cfg, airspeed_ms=22.0, altitude_m=100.0)
        self.assertLess(trim.residual_norm, 1e-4)
        self.assertGreater(trim.lift_to_drag, 12.0)
        self.assertGreater(trim.pusher_throttle, 0.05)
        self.assertLess(trim.pusher_throttle, 0.65)
        self.assertGreater(trim.electrical_power_w, 120.0)
        self.assertLess(trim.electrical_power_w, 450.0)

    def test_flight_envelope_range(self) -> None:
        cfg = load_vehicle_config()
        pts = compute_flight_envelope(cfg)
        self.assertGreater(max(p.range_km for p in pts), 60.0)
        self.assertGreater(max(p.endurance_min for p in pts), 55.0)
        self.assertTrue(all(p.converged for p in pts))
        # Sub-stall speeds must be marked non-converged when included
        all_pts = compute_flight_envelope(cfg, include_unconverged=True)
        self.assertFalse(all_pts[0].converged)


if __name__ == "__main__":
    unittest.main()
