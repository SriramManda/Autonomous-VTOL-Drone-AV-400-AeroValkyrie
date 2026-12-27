<div align="center">

# Autonomous VTOL Drone (AV-400 AeroValkyrie)

**Aviation & Aerospace Engineering: 6 DOF QuadPlane eVTOL Flight Dynamics, 15 State ESKF Navigation, TECS/L1 GNC, and Transition Control**

[![CI](https://github.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie/actions/workflows/ci.yml/badge.svg)](https://github.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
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
- **Full Envelope Aerodynamics**: Attached flow stability derivatives smoothly blended with post stall flat plate physics across `α ∈ [-π, +π]` for hover, transition, cruise, and vertical descent.
- **4+1 Electric Propulsion & Battery Coupling**: Quad X momentum theory lift rotors with ESC lag, rear pusher propeller, and a 6S 20 Ah Thevenin Li Ion pack with voltage sag and lumped thermal dynamics.
- **ISA Standard Atmosphere & Dryden Wind Turbulence**: Tropospheric density lapse at 1,200 m MSL plus continuous MIL F 8785C inspired gust shaping filters.
- **15 State Error State Extended Kalman Filter (ESKF)**: Solà (2017) quaternion formulation with Joseph form covariance updates fusing 50 Hz IMU, 10 Hz GPS, 25 Hz barometer, and 25 Hz magnetometer.
- **Production Style QuadPlane GNC Stack**: Autonomous mission state machine, cascaded multicopter PID with Quad X mixer, cubic Hermite transition blender, nonlinear Park Deyst How `L1` guidance, and `TECS` total energy fixed wing control.
- **Analysis & Verification Tooling**: Steady level trim solver, power, range, and endurance envelope sweep, Monte Carlo dispersion campaign, and 15 automated unit and closed loop flight tests.

## Technical Cutaway & Mission Concept

<p align="center">
  <img src="docs/assets/technical_blueprint.jpg" alt="AV-400 AeroValkyrie Isometric Technical Cutaway Blueprint" width="49%" />
  <img src="docs/assets/mission_profile.jpg" alt="AV-400 AeroValkyrie Autonomous VTOL Mission Profile" width="49%" />
</p>

*Left: Isometric structural and avionics cutaway highlighting the twin carbon fiber booms, H tail, main wing spar, 4 vertical lift rotors, rear pusher propeller, center of gravity 6S battery bay, autopilot PCB stack, and EO gimbal. Right: Autonomous mission sequence from vertical pad launch through forward transition, fixed wing cruise, reverse transition, and vertical touchdown.*

## Vehicle Specifications

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Airframe Configuration** | 4+1 Twin Boom H Tail QuadPlane | Carbon fiber monocoque fuselage, composite wings with winglets |
| **MTOW** | `12.0 kg` (`117.7 N`) | 5.2 kg airframe + 4.3 kg battery + 2.5 kg payload |
| **Wingspan / MAC / Area** | `2.80 m` / `0.24 m` / `0.672 m²` | Aspect Ratio `AR = 11.67` |
| **Aerodynamic Polar** | `CL0 = 0.28`, `CL_max = 1.42`, `CD0 = 0.026` | Oswald efficiency `e = 0.84` |
| **Vertical Lift Propulsion** | `4 × 18" × 6.1"` CF rotors | `58 N` max per motor (`232 N` total, `T/W = 1.97:1`) |
| **Forward Cruise Propulsion** | `1 × 14" × 8"` aft pusher prop | `62 N` static thrust, `39 m/s` pitch speed |
| **Energy Storage** | `6S 20 Ah` Li Ion / LiPo hybrid | `444 Wh` nominal (`355 Wh` usable at 80% DoD) |
| **Transition Corridor** | `13.5 to 19.5 m/s` | Cubic Hermite lift to wing authority blend |
| **Cruise / Envelope Speed** | `22.0 m/s` nominal (`14.8 to 30.0 m/s`) | Bank limit `±35°`, pitch limit `-14° / +20°` |

## Verified Simulation Results

All telemetry numbers and charts below come directly from the closed loop Python 6 DOF simulator (`configs/av400_nominal.toml` and `configs/mission_alpine_survey.toml`).

### 1. Nominal Alpine Ridge Autonomous Survey

| Metric | Verified Result |
| :--- | :--- |
| Mission Completion | **`COMPLETED` (all 9 FSM phases)** |
| Flight Time / Distance Flown | **`198.8 s`** / **`3.57 km`** |
| Max Altitude / Max Airspeed | **`118.5 m AGL`** / **`26.9 m/s`** |
| Forward Transition Duration | **`4.90 s`** |
| Peak Cruise Lift to Drag (`L/D`) | **`16.71`** |
| Vertical Touchdown Error | **`0.13 m` (13 cm)** |
| Total Energy Consumed / Final SoC | **`42.60 Wh`** / **`90.1%`** |
| Peak Battery Temperature | **`22.0 °C`** (15.0 °C ambient) |
| 15 State ESKF 3D Position RMSE | **`0.52 m`** |

<p align="center">
  <img src="docs/assets/sim_trajectory_3d.png" alt="3D Autonomous VTOL Trajectory and Ground Track" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/sim_control_telemetry.png" alt="6 DOF Closed Loop Flight Telemetry" width="100%" />
</p>

### 2. Power, Battery Discharge, Drag Polar & ESKF Consistency

<p align="center">
  <img src="docs/assets/sim_energy_aerodynamics.png" alt="Power Breakdown, Battery Discharge, and Cruise Drag Polar" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/sim_eskf_estimation.png" alt="15 State Error State EKF Consistency Plots" width="100%" />
</p>

### 3. Steady Level Flight Envelope & Range/Endurance

Computed via nonlinear `scipy.optimize.least_squares` 1 g trim sweep at `1,200 m MSL + 100 m AGL` (`80% DoD`):

| Envelope Metric | Value | Airspeed |
| :--- | :--- | :--- |
| Best Aerodynamic Efficiency (`L/D_max`) | **`15.63`** | `21.5 m/s` |
| Minimum Total Electrical Power | **`292.6 W`** | `20.5 m/s` |
| Maximum Endurance | **`72.8 min`** | `20.5 m/s` |
| Maximum Cruise Range | **`92.9 km`** | `22.5 m/s` |

<p align="center">
  <img src="docs/assets/sim_flight_envelope.png" alt="AV-400 Steady Level Flight Envelope" width="100%" />
</p>

### 4. Monte Carlo Dispersion Robustness (`N = 16` Trials)

Randomized across vehicle mass and inertia (`0.95× to 1.07×`), steady wind vector (`±1.8 m/s` per axis 1σ), Dryden turbulence seeds, and sensor noise scale (`0.8× to 1.35×`):

| Metric | Verified Result |
| :--- | :--- |
| Mission Completion Rate | **`100.0%` (`16 / 16`)** |
| Touchdown Error **`CEP50`** (Median) | **`0.22 m`** |
| Touchdown Error **`CEP95`** | **`40.66 m`** *(headwind back transition tail trial)* |
| Mean Mission Energy | **`49.93 Wh`** |
| Mean Flight Time | **`210.7 s`** |
| Mean 3D ESKF Position RMSE | **`0.55 m`** |

<p align="center">
  <img src="docs/assets/sim_monte_carlo.png" alt="Monte Carlo Landing Dispersion and Energy Summary" width="100%" />
</p>

## System Architecture

```mermaid
flowchart LR
    subgraph Plant["6 DOF Rigid Body Plant"]
        ATM["ISA Atmosphere & Dryden Wind"] --> AERO["Full Envelope Aerodynamics"]
        PROP["4+1 Electric Propulsion"] --> EOM["RK4 Newton Euler 6 DOF"]
        AERO --> EOM
        BAT["6S Li Ion Thevenin + Thermal"] --> PROP
    end

    subgraph Est["State Estimation"]
        SENS["IMU / GPS / Baro / Mag / Pitot"] --> ESKF["15 State Error State EKF"]
    end

    subgraph GNC["Guidance, Navigation & Control"]
        FSM["Mission State Machine"]
        L1["L1 Path & Loiter Guidance"]
        MC["Multicopter PID + Quad X Mixer"]
        FW["TECS Energy + Attitude Loops"]
        TR["Hermite Transition Blender"]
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
│   ├── av400_nominal.toml           # Airframe, aero derivatives, propulsion & battery specs
│   └── mission_alpine_survey.toml   # Waypoints, altitudes, steady wind & turbulence config
├── docs/
│   ├── ARCHITECTURE.md              # GNC architecture, frames & ESKF formulation
│   ├── AERODYNAMICS.md              # Stall blended polars, propulsion & thermal equations
│   └── assets/                      # Concept artwork & real 6 DOF simulation figures
├── src/aerovalkyrie/
│   ├── config.py                    # Typed dataclasses & TOML configuration loader
│   ├── math_utils.py                # Quaternions, DCMs, Euler conversions & wrapping
│   ├── dynamics/                    # Atmosphere, aerodynamics, propulsion, battery, 6 DOF RK4
│   ├── estimation/                  # Multi rate sensor suite & 15 state ESKF
│   ├── gnc/                         # FSM, L1 guidance, MC PID, FW TECS, transition blender
│   ├── simulation/                  # Closed loop runner, trim solver & Monte Carlo engine
│   └── viz/                         # Publication grade dark aerospace Matplotlib plots
├── scripts/
│   ├── run_mission.py               # Execute nominal mission & export telemetry figures
│   ├── run_envelope.py              # Sweep steady trim for L/D, power, endurance & range
│   └── run_monte_carlo.py           # Run wind, mass, and sensor dispersion campaign
└── tests/                           # 15 unit & end to end closed loop flight tests
```

## Quickstart

```bash
git clone https://github.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie.git
cd Autonomous-VTOL-Drone-AV-400-AeroValkyrie

python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 1. Run all 15 unit & end to end 6 DOF flight tests
python -m unittest discover -s tests -v

# 2. Run the autonomous Alpine Ridge mission and export plots + JSON summary
python scripts/run_mission.py

# 3. Compute steady level trim flight envelope (L/D, power, endurance, range)
python scripts/run_envelope.py

# 4. Run 16 trial Monte Carlo dispersion campaign
python scripts/run_monte_carlo.py --trials 16
```

## Interactive Repository Exploration

- **GitIngest** (LLM ready single file codebase digest):  
  https://gitingest.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie
- **GitDiagram** (Interactive architecture dependency diagram):  
  https://gitdiagram.com/SriramManda/Autonomous-VTOL-Drone-AV-400-AeroValkyrie

## Roadmap

- [ ] Integrate MAVLink / PX4 SITL bridge for Hardware in the Loop (HIL) replay
- [ ] Add nonlinear Model Predictive Control (NMPC) for wind optimal transition corridors
- [ ] Add terrain aware Dubins path planning with obstacle geofencing
- [ ] Add blade element momentum theory (BEMT) propeller lookup tables

## License

Released under the [MIT License](LICENSE).
