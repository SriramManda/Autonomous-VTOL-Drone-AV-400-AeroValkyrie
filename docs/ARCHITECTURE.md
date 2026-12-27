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
- Hemisphere continuity is preserved inside `quat_normalize()` so RK4 integration never exhibits an antipodal sign flip when crossing heading `ψ = ±180°`.

## 2. Closed Loop Autonomy Architecture

```mermaid
flowchart LR
    subgraph Plant["6 DOF Rigid Body Plant"]
        ATM["ISA Atmosphere & Dryden Wind"] --> AERO["Full Envelope Aerodynamics"]
        PROP["4+1 Electric Propulsion"] --> EOM["RK4 Newton Euler 6 DOF"]
        AERO --> EOM
        BAT["6S Li Ion Thevenin + Thermal"] --> PROP
    end

    subgraph Est["Navigation & Estimation"]
        SENS["Multi Rate Sensors (IMU/GPS/Baro/Mag/Pitot)"]
        ESKF["15 State Error State EKF (Solà 2017)"]
        SENS --> ESKF
    end

    subgraph GNC["Guidance, Navigation & Control"]
        FSM["Mission State Machine"]
        L1["L1 Path & Loiter Guidance"]
        MC["Cascaded Multicopter PID + Quad X Mixer"]
        FW["TECS Energy + Attitude Control"]
        TR["Hermite Transition Authority Blender"]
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

## 3. 15 State Error State Extended Kalman Filter (ESKF)

Following Solà (2017), the filter propagates a nominal state (`p`, `v`, `q`, `b_a`, `b_g`) at 50 Hz using IMU specific force and gyroscope rates while maintaining a 15 element Gaussian error state covariance:

$$\delta \mathbf{x} = \begin{bmatrix} \delta \mathbf{p} & \delta \mathbf{v} & \delta \boldsymbol{\theta} & \delta \mathbf{b}_a & \delta \mathbf{b}_g \end{bmatrix}^T \in \mathbb{R}^{15}$$

Measurement updates run asynchronously at realistic avionics rates:
- **GPS Position & Velocity**: 10 Hz
- **Barometer Altitude & 3 Axis Magnetometer**: 25 Hz
- **Pitot Airspeed**: 50 Hz (passed to TECS and transition scheduler)

Every update uses the **Joseph form covariance update** `(I - KH) P (I - KH)^T + K R K^T` followed by the ESKF reset Jacobian `G P G^T` to preserve symmetry and positive semi definiteness.

## 4. Autonomous Mission Finite State Machine

1. `PREFLIGHT`: Armed ground check and estimator initialization.
2. `TAKEOFF_HOVER`: Vertical climb to clearance altitude (`32 m AGL`) under multicopter position hold.
3. `TRANSITION_FWD`: Altitude and heading stabilized acceleration using rear pusher while cubic Hermite blender transfers lift load from the 4 boom rotors to the main wing across `13.5 to 19.5 m/s`.
4. `CRUISE`: Pure fixed wing flight tracking waypoints with nonlinear `L1` lateral guidance and `TECS` total energy altitude and airspeed control.
5. `LOITER`: Orbit holding pattern near the terminal approach sector.
6. `TRANSITION_REV`: Pusher cutoff, pitch up deceleration, and immediate lift rotor engagement toward home coordinates.
7. `APPROACH_HOVER`: Precision horizontal alignment directly over `(0, 0)` launch and landing pad.
8. `LAND`: Controlled vertical descent with ground effect flare (`1.85 m/s` down to `0.55 m/s` below `6 m AGL`).
9. `COMPLETED`: Touchdown detection and rotor disarm.
