#!/usr/bin/env python3
"""Run closed-loop autonomous VTOL mission simulation and export figures + summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from aerovalkyrie.config import load_mission_config, load_vehicle_config
from aerovalkyrie.simulation.runner import MissionSimulator
from aerovalkyrie.viz.plotting import (
    plot_control_telemetry,
    plot_energy_aerodynamics,
    plot_eskf_estimation,
    plot_trajectory_3d,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AV-400 AeroValkyrie mission simulation.")
    parser.add_argument("--vehicle", type=Path, default=None, help="Path to vehicle TOML config.")
    parser.add_argument("--mission", type=Path, default=None, help="Path to mission TOML config.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "assets", help="Output folder for plots.")
    parser.add_argument("--summary-json", type=Path, default=REPO_ROOT / "outputs" / "mission_summary.json")
    parser.add_argument("--perfect-nav", action="store_true", help="Disable ESKF feedback (ground-truth state).")
    args = parser.parse_args()

    vehicle = load_vehicle_config(args.vehicle)
    mission = load_mission_config(args.mission)
    sim = MissionSimulator(vehicle, mission)
    result = sim.run(use_eskf_feedback=not args.perfect_nav)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_trajectory_3d(result, mission, args.out_dir / "sim_trajectory_3d.png")
    plot_control_telemetry(result, args.out_dir / "sim_control_telemetry.png")
    plot_energy_aerodynamics(result, args.out_dir / "sim_energy_aerodynamics.png")
    plot_eskf_estimation(result, args.out_dir / "sim_eskf_estimation.png")

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(result.summary, indent=2))
    print(json.dumps(result.summary, indent=2))


if __name__ == "__main__":
    main()
