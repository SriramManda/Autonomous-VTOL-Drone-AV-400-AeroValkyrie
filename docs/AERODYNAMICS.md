# Aerodynamics, Propulsion & Energy Modeling

## 1. Full Envelope Aerodynamics

The AV-400 uses a blended attached flow plus post stall flat plate aerodynamic model so forces and moments remain smooth and physically continuous across the entire angle of attack circle `α ∈ [-π, +π]` (from vertical takeoff and descent through forward cruise and reverse transition).

### Stall Blending Function
$$\sigma(\alpha) = \frac{1 + e^{-(\alpha - \alpha_s)/w} + e^{(\alpha + \alpha_s)/w}}{\left(1 + e^{-(\alpha - \alpha_s)/w}\right)\left(1 + e^{(\alpha + \alpha_s)/w}\right)}$$

- **Lift Coefficient**:
  $$C_L(\alpha) = (1 - \sigma)\,\mathrm{clip}(C_{L0} + C_{L\alpha}\alpha) + \sigma \cdot 2\,\mathrm{sgn}(\alpha)\sin^2(\alpha)\cos(\alpha)$$
- **Drag Coefficient**:
  $$C_D(\alpha) = (1 - \sigma)\left(C_{D0} + \frac{C_L^2}{\pi \cdot AR \cdot e}\right) + \sigma\left(2\sin^2\alpha + C_{D0}\right)$$
- **Pitching Moment Coefficient**:
  $$C_m(\alpha) = (1 - \sigma)(C_{m0} + C_{m\alpha}\alpha) + \sigma\left(-0.22\sin 2\alpha\right)$$

Fading the static stability derivatives (`C_mα`, `C_lβ`, `C_nβ`) during deep stall prevents spurious moment jumps when ambient wind passes from nose on to tail on during vertical hover and descent.

## 2. 4+1 Electric Propulsion

| Subsystem | Specs | Model |
| :--- | :--- | :--- |
| **Vertical Lift (×4)** | 18″ × 6.1″ CF props, 58 N max per motor (`T/W = 1.97:1`) | Momentum theory + Figure of Merit (`FM = 0.72`) + ESC lag (`τ = 55 ms`) |
| **Cruise Pusher (×1)** | 14″ × 8″ CF prop, 62 N static thrust | Quadratic pitch speed advance decay (`V_pitch = 39 m/s`) + ESC lag (`τ = 90 ms`) |

The Quad X lift mixer maps desired wrench `[T_total, L_roll, M_pitch, N_yaw]` to individual motor thrusts while shifting collective downward slightly during saturation to preserve attitude control authority.

## 3. 6S 20 Ah Hybrid Battery & Thermal Model

The energy subsystem models:
- Nonlinear Li Ion open circuit voltage curve `V_OCV(SoC)` across `18.0 V to 25.2 V`.
- Instantaneous quadratic current draw solving `I (V_OCV - I R_int) = P_prop + P_avionics + P_payload`.
- Voltage sag coupling back into maximum available motor thrust (`v_scale = V_term / V_nom`).
- Lumped thermal balance with Joule heating (`I² R_int`) and convective air cooling.
