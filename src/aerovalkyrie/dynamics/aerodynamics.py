"""Fixed-wing + post-stall blended aerodynamics model for the AV-400 QuadPlane."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerovalkyrie.config import VehicleConfig
from aerovalkyrie.math_utils import clamp


@dataclass(frozen=True)
class AeroForces:
    force_b: np.ndarray
    moment_b: np.ndarray
    airspeed_ms: float
    alpha_rad: float
    beta_rad: float
    cl: float
    cd: float
    cm: float
    lift_n: float
    drag_n: float
    q_bar_pa: float


class AerodynamicsModel:
    """Computes full-envelope aerodynamic forces and moments in body FRD frame.

    Includes:
    - Attached-flow linear lift, parabolic induced drag, and stability derivatives
    - Smooth sigmoid blending into flat-plate post-stall lift/drag (Beard & McLain)
    - Low-speed broadside parasitic drag for realistic VTOL hover/descent in wind
    """

    def __init__(self, config: VehicleConfig) -> None:
        self.cfg = config
        self.aero = config.aero
        self.geom = config.geometry
        self.ar = self.geom.aspect_ratio

    def _stall_blend(self, alpha: float) -> float:
        a0 = self.aero.alpha_stall_rad
        w = max(self.aero.alpha_blend_rad, 1e-3)
        pos = np.exp(clamp(-(alpha - a0) / w, -40.0, 40.0))
        neg = np.exp(clamp((alpha + a0) / w, -40.0, 40.0))
        return float((1.0 + pos + neg) / ((1.0 + pos) * (1.0 + neg)))

    def coefficients(self, alpha: float, beta: float = 0.0) -> tuple[float, float, float]:
        """Return steady static (CL, CD, Cm) at given AoA and sideslip."""
        sigma = self._stall_blend(alpha)

        cl_lin = self.aero.cl0 + self.aero.cl_alpha * alpha
        cl_lin = clamp(cl_lin, self.aero.cl_min, self.aero.cl_max)
        cl_fp = 2.0 * np.sign(alpha) * (np.sin(alpha) ** 2) * np.cos(alpha)
        cl = (1.0 - sigma) * cl_lin + sigma * cl_fp

        cd_ind = (cl_lin ** 2) / (np.pi * self.ar * self.aero.oswald_e)
        cd_att = self.aero.cd0 + cd_ind
        cd_fp = 2.0 * (np.sin(alpha) ** 2) + self.aero.cd0
        cd = (1.0 - sigma) * cd_att + sigma * cd_fp

        cm_att = self.aero.cm0 + self.aero.cm_alpha * alpha
        cm_fp = -0.22 * np.sin(2.0 * alpha)
        cm = (1.0 - sigma) * cm_att + sigma * cm_fp
        return float(cl), float(cd), float(cm)

    def compute(
        self,
        v_air_b: np.ndarray,
        omega_b: np.ndarray,
        rho: float,
        delta_e_norm: float,
        delta_a_norm: float,
        delta_r_norm: float,
    ) -> AeroForces:
        """Compute body-frame aerodynamic forces (N) and moments (N*m).

        Control inputs are normalized in [-1, 1]:
        - delta_e_norm > 0: trailing-edge down (nose-down moment via cm_de < 0)
        - delta_a_norm > 0: positive roll command (right-wing down, +L via cl_da > 0)
        - delta_r_norm > 0: trailing-edge left (nose-left yaw moment via cn_dr < 0)
        """
        u, v, w = float(v_air_b[0]), float(v_air_b[1]), float(v_air_b[2])
        p, q, r = float(omega_b[0]), float(omega_b[1]), float(omega_b[2])

        va_sq = u * u + v * v + w * w
        va = float(np.sqrt(va_sq))
        if va < 0.05:
            return AeroForces(
                force_b=np.zeros(3),
                moment_b=np.zeros(3),
                airspeed_ms=va,
                alpha_rad=0.0,
                beta_rad=0.0,
                cl=0.0,
                cd=0.0,
                cm=0.0,
                lift_n=0.0,
                drag_n=0.0,
                q_bar_pa=0.0,
            )

        alpha = float(np.arctan2(w, u))
        beta = float(np.arcsin(clamp(v / va, -1.0, 1.0)))

        # Surface deflections (rad)
        de = clamp(delta_e_norm, -1.0, 1.0) * self.aero.max_elev_rad
        da = clamp(delta_a_norm, -1.0, 1.0) * self.aero.max_ail_rad
        dr = clamp(delta_r_norm, -1.0, 1.0) * self.aero.max_rud_rad

        b = self.geom.wing_span_m
        c = self.geom.wing_chord_m
        s = self.geom.wing_area_m2
        q_bar = 0.5 * rho * va_sq

        va_norm = max(va, 2.5)
        p_hat = p * b / (2.0 * va_norm)
        q_hat = q * c / (2.0 * va_norm)
        r_hat = r * b / (2.0 * va_norm)

        cl_static, cd_static, cm_static = self.coefficients(alpha, beta)
        sigma = self._stall_blend(alpha)
        att = 1.0 - sigma

        cl_dyn = att * (self.aero.cl_q * q_hat + self.aero.cl_de * de)
        cl = cl_static + cl_dyn
        # Include induced drag from dynamic/elevator lift plus small surface deflection drag
        # so pitch rate and elevator deflections never generate free lift without drag penalty.
        cd_ind_static = ((cl_static ** 2) / (np.pi * self.ar * self.aero.oswald_e)) * att
        cd_ind_total = ((cl ** 2) / (np.pi * self.ar * self.aero.oswald_e)) * att
        cd_ctrl = 0.008 * (de * de + da * da + dr * dr) * att
        cd = cd_static + max(0.0, cd_ind_total - cd_ind_static) + cd_ctrl
        cy = self.aero.cy_beta * beta + self.aero.cy_r * r_hat + self.aero.cy_dr * dr

        lift = q_bar * s * cl
        drag = q_bar * s * cd
        side = q_bar * s * cy

        ca, sa = np.cos(alpha), np.sin(alpha)
        fx_wing = lift * sa - drag * ca
        fz_wing = -lift * ca - drag * sa
        fy_wing = side

        # Additional vertical/broadside hover drag when airspeed is dominated by w or v
        hover_drag_y = -0.5 * rho * self.aero.cd_fuselage_flat_m2 * abs(v) * v
        hover_drag_z = -0.5 * rho * self.aero.cd_wing_flat_m2 * abs(w) * w * sigma

        force_b = np.array([fx_wing, fy_wing + hover_drag_y, fz_wing + hover_drag_z], dtype=float)

        # Fade surface and lateral static-stability terms smoothly in deep stall / hover
        # so omnidirectional wind in vertical descent produces no spurious moments.
        cm = cm_static + self.aero.cm_q * q_hat * (0.25 + 0.75 * att) + self.aero.cm_de * de * att
        cl_m = (
            self.aero.cl_beta * beta * att
            + self.aero.cl_p * p_hat * (0.25 + 0.75 * att)
            + self.aero.cl_r * r_hat * att
            + self.aero.cl_da * da * att
            + self.aero.cl_dr * dr * att
        )
        cn_m = (
            self.aero.cn_beta * beta * att
            + self.aero.cn_p * p_hat * att
            + self.aero.cn_r * r_hat * (0.25 + 0.75 * att)
            + self.aero.cn_da * da * att
            + self.aero.cn_dr * dr * att
        )

        # Note: in our FRD sign convention, positive da_norm rolls right (+L),
        # positive dr_norm yaws nose right (+N). In config, cn_dr is negative so invert dr
        # when mapping normalized command if needed: keep standard sign in config?
        # Check: in av400_nominal.toml, cl_da = +0.26, cn_dr = -0.14. So rudder command is
        # standard aerospace trailing-edge-left positive -> nose right with negative dr.
        # Compute aerodynamic torque:
        moment_b = np.array(
            [
                q_bar * s * b * cl_m,
                q_bar * s * c * cm,
                q_bar * s * b * cn_m,
            ],
            dtype=float,
        )

        return AeroForces(
            force_b=force_b,
            moment_b=moment_b,
            airspeed_ms=va,
            alpha_rad=alpha,
            beta_rad=beta,
            cl=float(cl),
            cd=float(cd),
            cm=float(cm),
            lift_n=float(lift),
            drag_n=float(drag),
            q_bar_pa=float(q_bar),
        )
