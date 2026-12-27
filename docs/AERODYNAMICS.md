# Aerodynamics, Propulsion & Energy Modeling

## 1. Full Envelope Aerodynamics

The AV-400 uses a blended attached flow plus post stall flat plate aerodynamic model so forces and moments remain smooth and physically continuous across the entire angle of attack circle `α ∈ [-π, +π]` (from vertical takeoff and descent through forward cruise and reverse transition).

### Stall Blending Function (Beard & McLain)
$$\sigma(\alpha) = \frac{1 + e^{-(\alpha - \alpha_s)/w} + e^{(\alpha + \alpha_s)/w}}{\left(1 + e^{-(\alpha - \alpha_s)/w}\right)\left(1 + e^{(\alpha + \alpha_s)/w}\right)}$$

With sigmoid midpoint `α_s = 0.268 rad` (`15.4°`) and transition width `w = 0.018 rad` (`1.03°`, `M ≈ 55`), the blended wing achieves peak `C_L,max ≈ 1.31` at `12.0°` AoA, corresponding to a true 1 g stall speed of `15.7 m/s` at `1,300 m MSL` (cleanly below `min_fw_airspeed_ms = 16.5 m/s` and inside the `15.0 to 20.5 m/s` transition corridor).

- **Lift Coefficient**:
  $$C_L(\alpha) = (1 - \sigma)\,\mathrm{clip}(C_{L0} + C_{L\alpha}\alpha) + \sigma \cdot 2\,\mathrm{sgn}(\alpha)\sin^2(\alpha)\cos(\alpha)$$
- **Drag Coefficient** (includes dynamic induced drag penalty and control-surface parasitic drag):
  $$C_D(\alpha, q, \delta) = (1 - \sigma)\left(C_{D0} + \frac{C_L^2}{\pi \cdot AR \cdot e}\right) + \sigma\left(2\sin^2\alpha + C_{D0}\right) + \Delta C_{D,\text{dyn}} + 0.008\,(\delta_e^2 + \delta_a^2 + \delta_r^2)(1-\sigma)$$
- **Pitching Moment Coefficient**:
  $$C_m(\alpha) = (1 - \sigma)(C_{m0} + C_{m\alpha}\alpha) + \sigma\left(-0.22\sin 2\alpha\right)$$

Zero-lift drag `CD0 = 0.036` and Oswald efficiency `e = 0.78` account for twin booms, lift-motor pods, stopped propellers, and the EO gimbal (`L/D_max = 13.7` trimmed at `18.5 m/s`). Fading the static stability derivatives (`C_mα`, `C_lβ`, `C_nβ`) during deep stall prevents spurious moment jumps when ambient wind passes from nose on to tail on during vertical hover and descent.

## 2. 4+1 Electric Propulsion

| Subsystem | Specs | Model |
| :--- | :--- | :--- |
| **Vertical Lift (×4)** | 18″ × 6.1″ CF props, 58 N max per motor (`T/W = 1.97:1`) | Exact axial momentum theory + Figure of Merit (`FM = 0.72`) + ESC lag (`τ = 55 ms`) |
| **Cruise Pusher (×1)** | 14″ × 8″ CF prop, 62 N static thrust | Quadratic pitch speed advance decay (`V_pitch = 39 m/s`) + ESC lag (`τ = 90 ms`) |

For vertical lift rotor axial climb rate `v_c`, induced velocity is:
$$v_i = -\frac{v_c}{2} + \sqrt{\left(\frac{v_c}{2}\right)^2 + v_h^2}, \qquad P_{\text{shaft}} = T(v_c + v_i) + \left(\frac{1}{FM} - 1\right) T v_h$$
At hover (`v_c = 0`), this reduces identically to `P_shaft = T v_h / FM` (total hover electrical power `1,712 W` at `1,300 m MSL`).

The Quad X lift mixer maps desired wrench `[T_total, L_roll, M_pitch, N_yaw]` to individual motor thrusts while shifting collective downward slightly during saturation to preserve attitude control authority.

## 3. 12S 10 Ah Hybrid Battery & Thermal Model

The energy subsystem uses a `12S 10 Ah` pack (`444 Wh` nominal, `44.4 V` nominal, `R_int = 0.085 Ω`) to halve peak currents relative to `6S` and keep terminal voltage cleanly above the `36.0 V` empty cutoff (`42.0 V` minimum during takeoff/transition bursts):
- Nonlinear Li Ion open circuit voltage curve `V_OCV(SoC)` across `36.0 V to 50.4 V`.
- Instantaneous quadratic current draw solving `I (V_OCV - I R_int) = P_prop + P_avionics + P_payload`.
- Voltage sag coupling back into maximum available motor thrust (`v_scale = V_term / V_nom`).
- Lumped thermal balance with Joule heating (`I² R_int`) and convective air cooling.

## 4. Atmospheric Turbulence

Wind modeling combines a steady NED wind vector with MIL-F-8785C low-altitude linear Dryden shaping filters: 1st-order Gauss-Markov for longitudinal gusts `u_g` and sub-stepped 2nd-order state-space filters for lateral/vertical gusts `v_g, w_g` (rotational gust rates `p_g, q_g, r_g` are not currently modeled).
