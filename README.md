<div align="center">

# Autonomous VTOL Drone (AV-400 AeroValkyrie)

**Aviation & Aerospace Engineering: 6 DOF QuadPlane eVTOL Flight Dynamics, 16 State ESKF Navigation, Lambregts TECS/L1 GNC, and Transition Control**

[![CI](https://github.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie/actions/workflows/ci.yml/badge.svg)](https://github.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22D3EE.svg)](LICENSE)
[![Domain: Aviation](https://img.shields.io/badge/Domain-Aviation%20%26%20Aerospace-F97316.svg)](#vehicle-specifications)
[![GitIngest](https://img.shields.io/badge/Explore-GitIngest-10B981.svg)](https://gitingest.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie)
[![GitDiagram](https://img.shields.io/badge/Visualize-GitDiagram-6366F1.svg)](https://gitdiagram.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie)

<br/>

<img src="docs/assets/hero_render.jpg" alt="AV-400 AeroValkyrie Autonomous QuadPlane eVTOL UAV in alpine cruise flight" width="100%" />

<br/>

[Architecture](docs/ARCHITECTURE.md) · [Aerodynamics](docs/AERODYNAMICS.md) · [GitIngest Digest](https://gitingest.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie) · [GitDiagram Map](https://gitdiagram.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie)

</div>

## Overview

**AV-400 AeroValkyrie** is a full stack aerospace engineering simulation and autonomy suite for a **4+1 twin boom H tail QuadPlane eVTOL UAV** designed for long endurance corridor survey and precision autonomous vertical takeoff and landing (VTOL) in alpine wind conditions.

Unlike simplified point mass drone scripts, AeroValkyrie models the coupled nonlinear physics and avionics stack from first principles:

- **6 DOF Quaternion Rigid Body Dynamics**: RK4 integration, NED inertial and FRD body conventions, with hemisphere continuous quaternion normalization across ±180° heading.
- **Full Envelope Aerodynamics**: Attached flow stability derivatives smoothly blended with post stall flat plate physics across `α ∈ [-π, +π]` (`CL_max ≈ 1.31` at `12.0°`, true 1 g stall `15.7 m/s` at `1,300 m MSL`), including dynamic induced drag and control-surface parasitic drag penalties.
- **4+1 Electric Propulsion & Battery Coupling**: Quad X exact axial momentum theory lift rotors with ESC lag, rear pusher propeller, and a `12S 10 Ah` (`444 Wh`) Thevenin Li Ion pack with voltage sag and lumped thermal dynamics (no transition brownout).
- **ISA Standard Atmosphere & Dryden Wind Turbulence**: Tropospheric density lapse at `1,200 m MSL` plus MIL F 8785C 1st-order longitudinal and sub-stepped 2nd-order lateral/vertical Dryden gust shaping filters.
- **16 State Error State Extended Kalman Filter (ESKF)**: Solà (2017) quaternion formulation extended with barometer altitude bias estimation, `np.linalg.solve` + χ² Mahalanobis gating, and Joseph form covariance updates fusing 50 Hz IMU, 10 Hz GPS, 25 Hz barometer, and 25 Hz magnetometer.
- **Production Style QuadPlane GNC Stack**: Autonomous mission state machine with strict on-pad pass/fail gating (`<= 3.0 m`), cascaded multicopter PID with Quad X mixer, cubic Hermite transition blender with monotonic reverse-transition latching, nonlinear Park Deyst How `L1` guidance, and dimensionless Lambregts `TECS` specific-energy-rate fixed wing control.
- **Analysis & Verification Tooling**: Steady level trim solver (filtering non-converged sub-stall points), power, range, and endurance envelope sweep, `N = 64` Monte Carlo dispersion campaign, and 18 automated unit and closed loop flight tests.

## Technical Cutaway & Mission Concept

<p align="center">
  <img src="docs/assets/technical_blueprint.jpg" alt="AV-400 AeroValkyrie Isometric Technical Cutaway Blueprint" width="49%" />
  <img src="docs/assets/mission_profile.jpg" alt="AV-400 AeroValkyrie Autonomous VTOL Mission Profile" width="49%" />
</p>

*Left: Isometric structural and avionics concept cutaway highlighting the twin carbon fiber booms, H tail, main wing spar, 4 vertical lift rotors, rear pusher propeller, center of gravity battery bay, autopilot PCB stack, and EO gimbal. Right: Autonomous mission sequence from vertical pad launch through forward transition, fixed wing cruise, reverse transition, and vertical touchdown.*

## Vehicle Specifications

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Airframe Configuration** | 4+1 Twin Boom H Tail QuadPlane | Carbon fiber monocoque fuselage, composite wings with winglets |
| **MTOW** | `12.0 kg` (`117.7 N`) | 5.2 kg airframe + 4.3 kg battery + 2.5 kg payload |
| **Wingspan / MAC / Area** | `2.80 m` / `0.24 m` / `0.672 m²` | Aspect Ratio `AR = 11.67` |
| **Aerodynamic Polar** | `CL0 = 0.28`, `CL_max = 1.36` (blended peak `1.31`), `CD0 = 0.036` | Oswald efficiency `e = 0.78` (booms, pods, stopped props, gimbal) |
| **Vertical Lift Propulsion** | `4 × 18" × 6.1"` CF rotors | `58 N` max per motor (`232 N` total, `T/W = 1.97:1`) |
| **Forward Cruise Propulsion** | `1 × 14" × 8"` aft pusher prop | `62 N` static thrust, `39 m/s` pitch speed |
| **Energy Storage** | `12S 10 Ah` Li Ion / LiPo hybrid | `444 Wh` nominal (`44.4 V`, `355 Wh` usable at 80% DoD, `R_int = 0.085 Ω`) |
| **Transition Corridor** | `15.0 to 20.5 m/s` | Cubic Hermite blend; full FW handover at `~1.3×` stall speed |
| **Cruise / Envelope Speed** | `22.0 m/s` nominal (`16.5 to 30.0 m/s`) | True 1 g stall `15.7 m/s` @ `1,300 m MSL`; bank `±35°`, pitch `-14° / +20°` |

## Verified Simulation Results

All telemetry numbers and charts below come directly from the closed loop Python 6 DOF simulator (`configs/av400_nominal.toml` and `configs/mission_alpine_survey.toml`).

### 1. Nominal Alpine Ridge Autonomous Survey

| Metric | Verified Result |
| :--- | :--- |
| Mission Completion | **`COMPLETED` (on-pad `<= 3.0 m`)** |
| Flight Time / Distance Flown | **`209.6 s`** / **`3.46 km`** |
| Max Altitude (WP3 target `115 m`) | **`116.05 m AGL`** |
| Mean / Max Cruise Airspeed (target `22.0 m/s`) | **`21.91 m/s`** / **`24.27 m/s`** |
| Forward Transition Duration | **`4.26 s`** |
| Peak Dynamic / Trimmed `L/D` | **`14.08`** / **`13.68`** |
| Vertical Touchdown Error | **`0.43 m` (43 cm)** |
| Total Energy Consumed / Final SoC | **`50.19 Wh`** / **`89.1%`** |
| Min Terminal Battery Voltage (`36.0 V` cutoff) | **`41.97 V`** |
| Peak Battery Temperature | **`18.7 °C`** (15.0 °C ambient) |
| 16 State ESKF 3D Position RMSE | **`0.46 m`** |
| ESKF Consistency (`Mean NEES` / `±3σ` Coverage) | **`3.18`** *(ideal `3.0`)* / **`99.6%`** *(0 rejected updates)* |

<p align="center">
  <img src="docs/assets/sim_trajectory_3d.png" alt="3D Autonomous VTOL Trajectory and Ground Track" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/sim_control_telemetry.png" alt="6 DOF Closed Loop Flight Telemetry" width="100%" />
</p>

### 2. Power, Battery Discharge, Drag Polar & ESKF Consistency

<p align="center">
  <img src="docs/assets/sim_energy_aerodynamics.png" alt="Power Breakdown, 12S Battery Discharge, and Cruise Drag Polar" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/sim_eskf_estimation.png" alt="16 State Error State EKF Consistency and Barometer Bias Plots" width="100%" />
</p>

### 3. Steady Level Flight Envelope & Range/Endurance

Computed via nonlinear `scipy.optimize.least_squares` 1 g trim sweep at `1,200 m MSL + 100 m AGL` (`80% DoD`). Unconverged sub-stall points (`residual_norm >= 1e-3`) are excluded so only valid trimmed flight states are plotted:

| Envelope Metric | Value | Airspeed |
| :--- | :--- | :--- |
| Best Aerodynamic Efficiency (`L/D_max`) | **`13.68`** | `18.5 m/s` |
| Minimum Total Electrical Power | **`288.3 W`** | `16.5 m/s` |
| Maximum Endurance | **`73.9 min`** | `16.5 m/s` |
| Maximum Cruise Range | **`79.0 km`** | `19.5 m/s` |

<p align="center">
  <img src="docs/assets/sim_flight_envelope.png" alt="AV-400 Steady Level Flight Envelope" width="100%" />
</p>

### 4. Monte Carlo Dispersion Robustness (`N = 64` Trials)

Randomized across vehicle mass and inertia (`0.95× to 1.07×`), steady wind vector (`±1.8 m/s` per axis 1σ), Dryden turbulence seeds, and sensor noise scale (`0.8× to 1.35×`). Mission success requires touchdown within **`3.0 m`** of pad center; timeout landings farther out are honestly flagged as `OFF_PAD_LAND`:

| Metric | Verified Result |
| :--- | :--- |
| Strict On-Pad Success Rate (`<= 3.0 m`) | **`92.2%` (`59 / 64`)** |
| Touchdown Error **`CEP50`** (Median) | **`0.22 m`** |
| Touchdown Error **`CEP95`** | **`10.77 m`** |
| Mean Mission Energy | **`54.20 Wh`** |
| Mean Flight Time | **`210.7 s`** |
| Mean 3D ESKF Position RMSE | **`0.64 m`** |

<p align="center">
  <img src="docs/assets/sim_monte_carlo.png" alt="Monte Carlo Landing Dispersion and Energy Summary" width="100%" />
</p>

## System Architecture

```mermaid
flowchart LR
    subgraph Plant["6 DOF Rigid Body Plant"]
        ATM["ISA Atmosphere & 2nd-Order Dryden Wind"] --> AERO["Full Envelope Aerodynamics"]
        PROP["4+1 Electric Propulsion"] --> EOM["RK4 Newton Euler 6 DOF"]
        AERO --> EOM
        BAT["12S 10Ah Li Ion Thevenin + Thermal"] --> PROP
    end

    subgraph Est["State Estimation"]
        SENS["IMU / GPS / Baro / Mag / Pitot"] --> ESKF["16 State Error State EKF"]
    end

    subgraph GNC["Guidance, Navigation & Control"]
        FSM["Mission State Machine"]
        L1["L1 Path & Loiter Guidance"]
        MC["Multicopter PID + Quad X Mixer"]
        FW["Lambregts TECS + Attitude Loops"]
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

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/AERODYNAMICS.md](docs/AERODYNAMICS.md) for full coordinate conventions, Jacobians, and aerodynamic equations.

## Repository Layout

```text
Autonomous-VTOL-Drone-AV-400-AeroValkyrie/
├── configs/
│   ├── av400_nominal.toml           # Airframe, aero derivatives, propulsion & 12S battery specs
│   └── mission_alpine_survey.toml   # Waypoints, altitudes, steady wind & turbulence config
├── docs/
│   ├── ARCHITECTURE.md              # GNC architecture, frames & 16-state ESKF formulation
│   ├── AERODYNAMICS.md              # Stall blended polars, momentum theory & thermal equations
│   └── assets/                      # Concept artwork & real 6 DOF simulation figures
├── src/aerovalkyrie/
│   ├── config.py                    # Typed dataclasses & TOML configuration loader
│   ├── math_utils.py                # Quaternions, DCMs, Euler conversions & wrapping
│   ├── dynamics/                    # Atmosphere (2nd-order Dryden), aero, propulsion, battery, 6 DOF RK4
│   ├── estimation/                  # Multi rate sensor suite & 16 state ESKF w/ baro bias
│   ├── gnc/                         # FSM, L1 guidance, MC PID, Lambregts TECS, transition latch
│   ├── simulation/                  # Closed loop runner, trim solver & Monte Carlo engine
│   └── viz/                         # Publication grade dark aerospace Matplotlib plots
├── scripts/
│   ├── run_mission.py               # Execute nominal mission & export telemetry figures
│   ├── run_envelope.py              # Sweep steady trim for L/D, power, endurance & range
│   └── run_monte_carlo.py           # Run wind, mass, and sensor dispersion campaign
└── tests/                           # 18 unit & end to end closed loop flight tests
```

## Quickstart

```bash
git clone https://github.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie.git
cd Autonomous-VTOL-Drone-AV-400-AeroValkyrie

python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .

# 1. Run all 18 unit & end to end 6 DOF flight tests
python -m unittest discover -s tests -v

# 2. Run the autonomous Alpine Ridge mission and export plots + JSON summary
python scripts/run_mission.py

# 3. Compute steady level trim flight envelope (L/D, power, endurance, range)
python scripts/run_envelope.py

# 4. Run 64 trial Monte Carlo dispersion campaign
python scripts/run_monte_carlo.py --trials 64
```

## Known Simplifications & Roadmap

Current modeling limitations (disclosed transparently):
- Stability derivatives are lumped handbook estimates (not yet exported from AVL / XFLR5 / OpenVSP).
- Stopped-rotor drag in cruise is lumped into `CD0 = 0.036` without prop-folding angles or boom/wing interference tables.
- Rotor edgewise H-force, gyroscopic precession (`I_p Ω × ω_b`), and rotational Dryden gusts (`p_g, q_g, r_g`) are not modeled.

Planned next steps:
- [ ] Export stability derivatives from AVL / OpenVSP geometry script under `aero/`
- [ ] Integrate MAVLink / PX4 SITL bridge for Hardware in the Loop (HIL) replay
- [ ] Add wind-vector estimation and heading-into-wind back-transition planning to close the remaining off-pad tail cases
- [ ] Add terrain aware Dubins path planning with obstacle geofencing

## License

Released under the [MIT License](LICENSE).
