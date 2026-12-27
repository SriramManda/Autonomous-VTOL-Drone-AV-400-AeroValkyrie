import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerovalkyrie.config import load_mission_config, load_vehicle_config
from aerovalkyrie.simulation.runner import MissionSimulator


class TestMissionE2E(unittest.TestCase):
    def test_autonomous_vtol_mission_completes(self) -> None:
        vehicle = load_vehicle_config()
        mission = load_mission_config()
        res = MissionSimulator(vehicle, mission).run(use_eskf_feedback=True)

        self.assertTrue(res.summary["completed"], f"Mission did not complete: {res.summary}")
        self.assertLess(res.summary["landing_error_m"], 5.0)
        self.assertGreater(res.summary["max_altitude_m"], 90.0)
        self.assertGreater(res.summary["peak_cruise_ld"], 10.0)
        self.assertLess(res.summary["eskf_pos_rmse_m"], 3.0)
        self.assertGreater(res.summary["final_soc_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()
