"""ISA Standard Atmosphere (troposphere) and continuous Dryden wind turbulence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


G0 = 9.80665
R_AIR = 287.05287
GAMMA_AIR = 1.4
T0_ISA = 288.15
P0_ISA = 101325.0
LAPSE_RATE = -0.0065  # K / m (troposphere)


@dataclass(frozen=True)
class AtmosphereState:
    temperature_k: float
    pressure_pa: float
    density_kgm3: float
    speed_of_sound_ms: float


class AtmosphereModel:
    """International Standard Atmosphere (0 - 11 km) with optional ISA offset."""

    def __init__(self, base_altitude_msl_m: float = 0.0, isa_temp_offset_c: float = 0.0) -> None:
        self.base_altitude_msl_m = float(base_altitude_msl_m)
        self.isa_temp_offset_c = float(isa_temp_offset_c)

    def sample(self, alt_agl_m: float) -> AtmosphereState:
        h = max(0.0, min(11000.0, self.base_altitude_msl_m + alt_agl_m))
        t_isa = T0_ISA + LAPSE_RATE * h
        exponent = -G0 / (LAPSE_RATE * R_AIR)
        p = P0_ISA * (t_isa / T0_ISA) ** exponent
        t = t_isa + self.isa_temp_offset_c
        rho = p / (R_AIR * t)
        a = float(np.sqrt(GAMMA_AIR * R_AIR * t))
        return AtmosphereState(
            temperature_k=float(t),
            pressure_pa=float(p),
            density_kgm3=float(rho),
            speed_of_sound_ms=a,
        )


TURBULENCE_SIGMA_MAP = {
    "none": (0.0, 0.0, 0.0),
    "light": (0.85, 0.85, 0.45),
    "moderate": (1.85, 1.85, 0.95),
    "severe": (3.20, 3.20, 1.65),
}


class DrydenWindModel:
    """Steady wind plus MIL-F-8785C low-altitude linear Dryden gust shaping filters.

    Implements:
    - 1st-order Dryden longitudinal gust filter for u_g.
    - 2nd-order Dryden lateral/vertical gust filters for v_g, w_g using
      H(s) = sigma * sqrt(L / (pi*V)) * (1 + sqrt(3)*tau*s) / (1 + tau*s)^2
      integrated via sub-stepped state-space updates (zero rotational gusts p_g, q_g, r_g).
    """

    def __init__(
        self,
        steady_wind_ned: np.ndarray,
        intensity: str = "light",
        seed: int = 42,
    ) -> None:
        self.steady_wind_ned = np.asarray(steady_wind_ned, dtype=float).copy()
        if intensity not in TURBULENCE_SIGMA_MAP:
            raise ValueError(f"Unknown turbulence intensity '{intensity}'")
        self.sigma_u, self.sigma_v, self.sigma_w = TURBULENCE_SIGMA_MAP[intensity]
        self.intensity = intensity
        self.rng = np.random.default_rng(seed)

        # Internal shaping-filter states (1st-order u; 2nd-order v, w)
        self._u_g = 0.0
        self._v_x1 = 0.0
        self._v_x2 = 0.0
        self._w_x1 = 0.0
        self._w_x2 = 0.0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._u_g = 0.0
        self._v_x1 = 0.0
        self._v_x2 = 0.0
        self._w_x1 = 0.0
        self._w_x2 = 0.0

    @staticmethod
    def _step_second_order(
        x1: float, x2: float, sigma: float, tau: float, dt: float, noise: float
    ) -> tuple[float, float, float]:
        """Advance 2nd-order Dryden filter H(s) = sigma*sqrt(tau/pi)*(1 + sqrt(3)*tau*s)/(1 + tau*s)^2.

        Uses exact continuous-time white-noise scaling (1/sqrt(dt)) with sub-stepping for stability.
        """
        n_sub = max(1, int(np.ceil(dt / 0.01)))
        h = dt / n_sub
        inv_tau = 1.0 / tau
        sqrt3_tau = float(np.sqrt(3.0)) * tau
        # White noise scaled for continuous-time unit PSD across full step
        w = noise / float(np.sqrt(dt))
        for _ in range(n_sub):
            dx1 = x2
            dx2 = -2.0 * inv_tau * x2 - (inv_tau * inv_tau) * x1 + (inv_tau * inv_tau) * w
            x1 += h * dx1
            x2 += h * dx2
        # Exact analytical stationary variance check:
        # Var(x1 + sqrt(3)*tau*x2) = (1/(2*pi*tau)) * int (1 + 3*u^2)/(1 + u^2)^2 du = 1/tau
        out = sigma * float(np.sqrt(tau)) * (x1 + sqrt3_tau * x2)
        return x1, x2, out

    def step(self, dt: float, alt_agl_m: float, airspeed_ms: float) -> np.ndarray:
        """Advance Dryden gust state and return total wind vector in NED (m/s)."""
        if self.sigma_u == 0.0 and self.sigma_v == 0.0 and self.sigma_w == 0.0:
            return self.steady_wind_ned.copy()

        v_eff = max(airspeed_ms, 5.0)
        h = max(alt_agl_m, 10.0)
        l_u = h / ((0.177 + 0.000823 * h) ** 1.2)
        l_v = l_u
        l_w = h

        tau_u = max(l_u / v_eff, 0.25)
        tau_v = max(l_v / v_eff, 0.25)
        tau_w = max(l_w / v_eff, 0.25)

        a_u = float(np.exp(-dt / tau_u))
        self._u_g = a_u * self._u_g + self.sigma_u * np.sqrt(1.0 - a_u * a_u) * self.rng.standard_normal()
        self._v_x1, self._v_x2, v_g = self._step_second_order(
            self._v_x1, self._v_x2, self.sigma_v, tau_v, dt, float(self.rng.standard_normal())
        )
        self._w_x1, self._w_x2, w_g = self._step_second_order(
            self._w_x1, self._w_x2, self.sigma_w, tau_w, dt, float(self.rng.standard_normal())
        )

        # Soften gusts right on the ground for realistic pad startup
        ground_fade = float(np.clip(alt_agl_m / 6.0, 0.0, 1.0))
        gust_ned = ground_fade * np.array([self._u_g, v_g, w_g], dtype=float)
        return self.steady_wind_ned + gust_ned
