"""Airspeed-scheduled QuadPlane transition authority blender."""

from __future__ import annotations

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.math_utils import clamp


class TransitionManager:
    """Computes smooth lift-rotor vs fixed-wing authority blending across transition.

    blend = 0.0 -> pure multicopter (hover/takeoff/landing)
    blend = 1.0 -> pure fixed-wing (cruise/loiter)
    """

    def __init__(self, config: VehicleConfig) -> None:
        self.v_start = config.envelope.transition_start_ms
        self.v_end = config.envelope.transition_end_ms

    def fw_blend(self, airspeed_ms: float) -> float:
        """Smooth cubic Hermite blend factor in [0, 1] as a function of airspeed."""
        x = clamp((airspeed_ms - self.v_start) / max(self.v_end - self.v_start, 1e-3), 0.0, 1.0)
        return float(x * x * (3.0 - 2.0 * x))

    def lift_weight(self, airspeed_ms: float) -> float:
        return 1.0 - self.fw_blend(airspeed_ms)

    def blend_controls(
        self,
        airspeed_ms: float,
        mc_throttles: np.ndarray,
        pusher_throttle: float,
        elev: float,
        ail: float,
        rud: float,
    ) -> tuple[np.ndarray, float, float, float, float, float]:
        w_fw = self.fw_blend(airspeed_ms)
        w_mc = 1.0 - w_fw
        lift_out = np.clip(mc_throttles * w_mc, 0.0, 1.0)
        return (
            lift_out,
            clamp(pusher_throttle, 0.0, 1.0),
            clamp(elev * w_fw, -1.0, 1.0),
            clamp(ail * w_fw, -1.0, 1.0),
            clamp(rud * w_fw, -1.0, 1.0),
            w_fw,
        )
