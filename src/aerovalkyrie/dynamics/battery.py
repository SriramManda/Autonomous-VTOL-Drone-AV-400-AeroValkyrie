"""6S Li-Ion / LiPo hybrid battery electrical + thermal model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.math_utils import clamp


@dataclass(frozen=True)
class BatteryState:
    soc: float
    voltage_v: float
    open_circuit_v: float
    current_a: float
    power_w: float
    energy_used_wh: float
    temp_c: float


class BatteryModel:
    """Equivalent-circuit (OCV - I*R) battery pack with lumped thermal dynamics."""

    def __init__(self, config: VehicleConfig, initial_soc: float = 1.0) -> None:
        self.cfg = config.battery
        self.initial_soc = clamp(initial_soc, 0.05, 1.0)
        self.soc = self.initial_soc
        self.energy_used_wh = 0.0
        self.temp_c = self.cfg.ambient_temp_c
        self.current_a = 0.0
        self.voltage_v = self._ocv(self.soc)

    def reset(self, initial_soc: float | None = None, ambient_temp_c: float | None = None) -> None:
        self.soc = self.initial_soc if initial_soc is None else clamp(initial_soc, 0.05, 1.0)
        self.energy_used_wh = 0.0
        self.temp_c = self.cfg.ambient_temp_c if ambient_temp_c is None else float(ambient_temp_c)
        self.current_a = 0.0
        self.voltage_v = self._ocv(self.soc)

    def _ocv(self, soc: float) -> float:
        """Smooth nonlinear Li-Ion open-circuit voltage curve per pack."""
        s = clamp(soc, 0.0, 1.0)
        v_min = self.cfg.empty_voltage_v
        v_max = self.cfg.full_voltage_v
        # Steep drop below 15% SoC, mild plateau in 20-85%
        curve = 0.72 * s + 0.16 * (s ** 0.35) + 0.12 * (s ** 3.0)
        return float(v_min + (v_max - v_min) * curve)

    def step(self, dt: float, propulsion_power_w: float) -> BatteryState:
        p_total = max(0.0, propulsion_power_w) + self.cfg.avionics_power_w + self.cfg.payload_power_w
        ocv = self._ocv(self.soc)
        r_int = self.cfg.internal_resistance_ohm

        # Solve I * (ocv - I * R) = P_total via quadratic formula
        disc = max(0.0, ocv * ocv - 4.0 * r_int * p_total)
        current = (ocv - float(np.sqrt(disc))) / (2.0 * r_int)
        v_term = max(self.cfg.empty_voltage_v * 0.85, ocv - current * r_int)

        d_ah = current * dt / 3600.0
        self.soc = clamp(self.soc - d_ah / self.cfg.capacity_ah, 0.0, 1.0)
        self.energy_used_wh += p_total * dt / 3600.0
        self.current_a = float(current)
        self.voltage_v = float(v_term)

        # Joule heating minus convective cooling
        p_loss = current * current * r_int
        q_cool = self.cfg.thermal_conv_w_per_k * (self.temp_c - self.cfg.ambient_temp_c)
        self.temp_c += ((p_loss - q_cool) / self.cfg.thermal_mass_j_per_k) * dt

        return BatteryState(
            soc=self.soc,
            voltage_v=self.voltage_v,
            open_circuit_v=ocv,
            current_a=self.current_a,
            power_w=float(p_total),
            energy_used_wh=self.energy_used_wh,
            temp_c=float(self.temp_c),
        )
