# System Architecture & GNC Design

The **AV-400 AeroValkyrie** autonomy stack mirrors production PX4/ArduPilot QuadPlane architectures with a clean separation between physical modeling, state estimation, guidance, control allocation, and mission supervision.

## 1. Coordinate Frame & Sign Conventions

| Frame | Axes | Purpose |
| :--- | :--- | :--- |
| **Inertial (NED)** | `+X` North, `+Y` East, `+Z` Down (`h_AGL = -z`) | Trajectory, GPS, wind field, gravity `[0, 0, +9.80665]` m/s² |
| **Body (FRD)** | `+X` Forward, `+Y` Right, `+Z` Down | Aerodynamics, propulsion, IMU specific force & gyro rates |
| **Attitude** | Unit quaternion `q = [w, x, y, z]` (`R_nb: FRD → NED`) | Singularity free ZYX (`ψ, θ, φ`) aerospace kinematics |

Key sign guarantees verified by automated tests (`tests/test_math_utils.py`, `tests/test_aerodynamics.py`):
- Positive pitch (`θ > 0`) lifts the nose up (`z_NED < 0`).
- Positive roll (`φ > 0`) lowers the right wing.
- Positive yaw (`ψ > 0`) turns the nose clockwise (right) viewed from above.
- Positive elevator (`δ_e > 0`, trailing edge down) generates nose-down pitch moment (`C_mδe < 0`).
- Positive rudder (`δ_r > 0`, trailing edge left) generates nose-left yaw moment (`C_nδr < 0`).
- Hemisphere continuity is preserved inside `quat_normalize()` so RK4 integration never exhibits an antipodal sign flip when crossing heading `ψ = ±180°`.

## 2. Closed Loop Autonomy Architecture

```mermaid
flowchart LR
    subgraph Plant["6 DOF Rigid Body Plant"]
        ATM["ISA Atmosphere & 2nd-Order Dryden Wind"] --> AERO["Full Envelope Aerodynamics"]
        PROP["4+1 Electric Propulsion"] --> EOM["RK4 Newton Euler 6 DOF"]
        AERO --> EOM
        BAT["12S 10Ah Li Ion Thevenin + Thermal"] --> PROP
    end

    subgraph Est["Navigation & Estimation"]
        SENS["Multi Rate Sensors (IMU/GPS/Baro/Mag/Pitot)"]
        ESKF["16 State Error State EKF (Solà 2017 + b_baro)"]
        SENS --> ESKF
    end

    subgraph GNC["Guidance, Navigation & Control"]
        FSM["Mission State Machine"]
        L1["L1 Path & Loiter Guidance"]
        MC["Cascaded Multicopter PID + Quad X Mixer"]
        FW["Lambregts TECS Energy + Attitude Control"]
        TR["Hermite Transition Blender + Rev Latch"]
        FSM --> L1
        FSM --> MC
        L1 --> FW
        MC --> TR
        FW --> TR
    end

    EOM --> SENS
    ESKF --> FSM
    ESKF --> L1
    ESKF --> MC
    ESKF --> FW
    TR --> PROP
    TR --> AERO
```

## 3. 16 State Error State Extended Kalman Filter (ESKF)

Extending Solà (2017), the filter propagates a nominal state (`p`, `v`, `q`, `b_a`, `b_g`, `b_baro`) at 50 Hz using IMU specific force and gyroscope rates while maintaining a 16 element Gaussian error state covariance:

$$\delta \mathbf{x} = \begin{bmatrix} \delta \mathbf{p} & \delta \mathbf{v} & \delta \boldsymbol{\theta} & \delta \mathbf{b}_a & \delta \mathbf{b}_g & \delta b_{\text{baro}} \end{bmatrix}^T \in \mathbb{R}^{16}$$

Measurement updates run asynchronously at realistic avionics rates:
- **GPS Position & Velocity**: 10 Hz
- **Barometer Altitude (bias-compensated) & 3 Axis Magnetometer**: 25 Hz
- **Pitot Airspeed**: 50 Hz (passed to TECS and transition scheduler)

Every update uses `np.linalg.solve` (no explicit matrix inversion), χ² Mahalanobis innovation gating, the **Joseph form covariance update** `(I - KH) P (I - KH)^T + K R K^T`, and the ESKF reset Jacobian `G P G^T` to preserve symmetry and positive semi-definiteness.

## 4. Autonomous Mission Finite State Machine

1. `PREFLIGHT`: Armed ground check and estimator initialization.
2. `TAKEOFF_HOVER`: Vertical climb to clearance altitude (`32 m AGL`) under multicopter position hold.
3. `TRANSITION_FWD`: Altitude and heading stabilized acceleration using rear pusher while cubic Hermite blender transfers lift load from the 4 boom rotors to the main wing across `15.0 to 20.5 m/s` (full handover at ~1.3× true stall speed).
4. `CRUISE`: Pure fixed wing flight tracking waypoints with nonlinear `L1` lateral guidance and Lambregts `TECS` specific-energy-rate altitude and airspeed control.
5. `LOITER`: Orbit holding pattern near the terminal approach sector.
6. `TRANSITION_REV`: Pusher cutoff, pitch up deceleration, and immediate lift rotor engagement with a **monotonically latched downward FW blend** so gusts never re-engage wing authority mid-deceleration.
7. `APPROACH_HOVER`: Precision horizontal alignment directly over `(0, 0)` launch and landing pad.
8. `LAND`: Controlled vertical descent with ground effect flare (`1.85 m/s` down to `0.55 m/s` below `6 m AGL`).
9. `COMPLETED` / `OFF_PAD_LAND`: Mission counts as `COMPLETED` only if touchdown occurs within `3.0 m` of pad center; otherwise flagged honestly as `OFF_PAD_LAND`.
