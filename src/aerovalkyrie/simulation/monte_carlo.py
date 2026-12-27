"""Monte Carlo dispersion analysis across wind, mass, CG, and sensor uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from aerovalkyrie.config import MissionConfig, VehicleConfig
from aerovalkyrie.simulation.runner import MissionSimulator


@dataclass(frozen=True)
class MonteCarloResult:
    n_trials: int
    completion_rate: float
    landing_errors_m: np.ndarray
    energy_used_wh: np.ndarray
    flight_times_s: np.ndarray
    eskf_rmse_m: np.ndarray
    cep50_m: float
    cep95_m: float


def run_monte_carlo(
    vehicle: VehicleConfig,
    mission: MissionConfig,
    n_trials: int = 16,
    seed: int = 2026,
) -> MonteCarloResult:
    rng = np.random.default_rng(seed)

    landing_errors = np.zeros(n_trials, dtype=float)
    energies = np.zeros(n_trials, dtype=float)
    times = np.zeros(n_trials, dtype=float)
    rmses = np.zeros(n_trials, dtype=float)
    completed_count = 0

    for k in range(n_trials):
        mass_scale = float(rng.uniform(0.95, 1.07))
        wind_n = float(rng.normal(mission.environment.steady_wind_north_ms, 1.8))
        wind_e = float(rng.normal(mission.environment.steady_wind_east_ms, 1.8))
        noise_scale = float(rng.uniform(0.8, 1.35))

        veh_k = replace(
            vehicle,
            mass_kg=vehicle.mass_kg * mass_scale,
            ixx_kgm2=vehicle.ixx_kgm2 * mass_scale,
            iyy_kgm2=vehicle.iyy_kgm2 * mass_scale,
            izz_kgm2=vehicle.izz_kgm2 * mass_scale,
        )
        env_k = replace(
            mission.environment,
            steady_wind_north_ms=wind_n,
            steady_wind_east_ms=wind_e,
            seed=int(seed + k * 17),
        )
        mis_k = replace(mission, environment=env_k)

        res = MissionSimulator(veh_k, mis_k).run(sensor_noise_scale=noise_scale)
        if bool(res.summary["completed"]):
            completed_count += 1
        landing_errors[k] = float(res.summary["landing_error_m"])
        energies[k] = float(res.summary["energy_used_wh"])
        times[k] = float(res.summary["flight_time_s"])
        rmses[k] = float(res.summary["eskf_pos_rmse_m"])

    return MonteCarloResult(
        n_trials=n_trials,
        completion_rate=completed_count / max(n_trials, 1),
        landing_errors_m=landing_errors,
        energy_used_wh=energies,
        flight_times_s=times,
        eskf_rmse_m=rmses,
        cep50_m=float(np.percentile(landing_errors, 50)),
        cep95_m=float(np.percentile(landing_errors, 95)),
    )
