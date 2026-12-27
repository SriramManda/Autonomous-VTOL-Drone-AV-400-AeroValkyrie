#!/usr/bin/env python3
"""Run Monte Carlo dispersion analysis across wind, mass, inertia, and sensor noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from aerovalkyrie.config import load_mission_config, load_vehicle_config
from aerovalkyrie.simulation.monte_carlo import run_monte_carlo
from aerovalkyrie.viz.plotting import plot_monte_carlo_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AV-400 Monte Carlo robustness analysis.")
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()

    vehicle = load_vehicle_config()
    mission = load_mission_config()
    mc = run_monte_carlo(vehicle, mission, n_trials=args.trials, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_monte_carlo_summary(mc, args.out_dir / "sim_monte_carlo.png")

    summary = {
        "n_trials": mc.n_trials,
        "completion_rate_pct": round(mc.completion_rate * 100.0, 1),
        "cep50_m": round(mc.cep50_m, 2),
        "cep95_m": round(mc.cep95_m, 2),
        "mean_energy_wh": round(float(np.mean(mc.energy_used_wh)), 2),
        "mean_flight_time_s": round(float(np.mean(mc.flight_times_s)), 1),
        "mean_eskf_rmse_m": round(float(np.mean(mc.eskf_rmse_m)), 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
