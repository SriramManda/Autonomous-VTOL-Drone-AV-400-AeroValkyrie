#!/usr/bin/env python3
"""Sweep steady-level fixed-wing trim across airspeed to compute L/D, power, range & endurance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from aerovalkyrie.config import load_vehicle_config
from aerovalkyrie.simulation.trim import compute_flight_envelope
from aerovalkyrie.viz.plotting import plot_flight_envelope


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze AV-400 AeroValkyrie flight envelope.")
    parser.add_argument("--vehicle", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()

    vehicle = load_vehicle_config(args.vehicle)
    points = compute_flight_envelope(vehicle, np.linspace(14.5, 31.0, 34))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_flight_envelope(points, args.out_dir / "sim_flight_envelope.png")

    best_ld = max(points, key=lambda p: p.lift_to_drag)
    min_pwr = min(points, key=lambda p: p.total_power_w)
    best_rng = max(points, key=lambda p: p.range_km)
    summary = {
        "best_ld": round(best_ld.lift_to_drag, 2),
        "best_ld_airspeed_ms": round(best_ld.airspeed_ms, 2),
        "min_power_w": round(min_pwr.total_power_w, 1),
        "min_power_airspeed_ms": round(min_pwr.airspeed_ms, 2),
        "max_endurance_min": round(min_pwr.endurance_min, 1),
        "max_range_km": round(best_rng.range_km, 1),
        "max_range_airspeed_ms": round(best_rng.airspeed_ms, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
