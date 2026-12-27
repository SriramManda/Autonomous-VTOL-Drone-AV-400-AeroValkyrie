"""Dark-aerospace engineering telemetry plots generated from real 6-DOF simulations."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aerovalkyrie.config import MissionConfig
from aerovalkyrie.simulation.monte_carlo import MonteCarloResult
from aerovalkyrie.simulation.runner import MissionResult
from aerovalkyrie.simulation.trim import EnvelopePoint


# Palette aligned with deep aerospace navy blueprint artwork (#0B132B)
BG_DARK = "#0B132B"
PANEL_DARK = "#111C3A"
GRID_COLOR = "#23355C"
TEXT_COLOR = "#E6EEF8"
MUTED_TEXT = "#91A3C7"
CYAN = "#22D3EE"
ORANGE = "#F97316"
GREEN = "#34D399"
BLUE = "#60A5FA"
YELLOW = "#FBBF24"
MAGENTA = "#E879F9"

MODE_COLORS = {
    "PREFLIGHT": "#64748B",
    "TAKEOFF_HOVER": CYAN,
    "TRANSITION_FWD": ORANGE,
    "CRUISE": BLUE,
    "LOITER": MAGENTA,
    "TRANSITION_REV": YELLOW,
    "APPROACH_HOVER": "#38BDF8",
    "LAND": GREEN,
    "COMPLETED": GREEN,
}


def _apply_theme(fig: plt.Figure, axes: np.ndarray | list[plt.Axes]) -> None:
    fig.patch.set_facecolor(BG_DARK)
    for ax in axes:
        ax.set_facecolor(PANEL_DARK)
        ax.grid(True, color=GRID_COLOR, linewidth=0.7, alpha=0.8)
        ax.tick_params(colors=MUTED_TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)


def plot_trajectory_3d(result: MissionResult, mission: MissionConfig, out_path: Path) -> None:
    tel = result.telemetry
    fig = plt.figure(figsize=(13.5, 6.4), dpi=160)
    fig.patch.set_facecolor(BG_DARK)

    # 3D trajectory view
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor(PANEL_DARK)
    north = tel.pos_ned[:, 0]
    east = tel.pos_ned[:, 1]
    alt = -tel.pos_ned[:, 2]

    # Segment by flight mode color
    start = 0
    for i in range(1, len(tel.modes) + 1):
        if i == len(tel.modes) or tel.modes[i] != tel.modes[start]:
            mode_name = tel.modes[start]
            col = MODE_COLORS.get(mode_name, CYAN)
            ax3d.plot(
                east[start : i + 1],
                north[start : i + 1],
                alt[start : i + 1],
                color=col,
                linewidth=2.1,
                label=mode_name if start == tel.modes.index(mode_name) else None,
            )
            start = i

    if mission.waypoints:
        wps = np.array([[w.east_m, w.north_m, w.alt_m] for w in mission.waypoints])
        ax3d.scatter(wps[:, 0], wps[:, 1], wps[:, 2], color=ORANGE, s=48, zorder=5, label="Waypoints")
    ax3d.scatter([0], [0], [0], color=GREEN, s=80, marker="^", label="Launch/Land Pad")

    ax3d.set_title("3D Autonomous VTOL Trajectory (ENU Display)", color=TEXT_COLOR, pad=12, fontweight="bold")
    ax3d.set_xlabel("East (m)", color=TEXT_COLOR, labelpad=8)
    ax3d.set_ylabel("North (m)", color=TEXT_COLOR, labelpad=8)
    ax3d.set_zlabel("Altitude AGL (m)", color=TEXT_COLOR, labelpad=8)
    ax3d.tick_params(colors=MUTED_TEXT, labelsize=8)
    ax3d.xaxis.pane.set_facecolor((0.07, 0.11, 0.23, 0.9))
    ax3d.yaxis.pane.set_facecolor((0.07, 0.11, 0.23, 0.9))
    ax3d.zaxis.pane.set_facecolor((0.05, 0.08, 0.17, 0.9))
    ax3d.grid(True, color=GRID_COLOR, linewidth=0.5)
    leg = ax3d.legend(loc="upper left", fontsize=7.5, facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    leg.set_title("Flight Phase", prop={"size": 8, "weight": "bold"})
    leg.get_title().set_color(TEXT_COLOR)

    # Top-down ground track
    ax2d = fig.add_subplot(1, 2, 2)
    _apply_theme(fig, [ax2d])
    ax2d.plot(east, north, color=CYAN, linewidth=2.0, label="True Ground Track")
    ax2d.plot(tel.est_pos_ned[:, 1], tel.est_pos_ned[:, 0], color=ORANGE, linestyle="--", linewidth=1.2, alpha=0.85, label="ESKF Estimate")
    if mission.waypoints:
        wps = np.array([[w.east_m, w.north_m, w.alt_m] for w in mission.waypoints])
        ax2d.scatter(wps[:, 0], wps[:, 1], color=ORANGE, s=62, zorder=6)
        for idx, (ew, nw, _) in enumerate(wps, start=1):
            ax2d.text(ew + 18, nw + 15, f"WP{idx}", color=TEXT_COLOR, fontsize=8.5, fontweight="bold")
    ax2d.scatter([0], [0], color=GREEN, s=110, marker="^", zorder=7, label="Pad (0, 0)")
    ax2d.set_aspect("equal", adjustable="datalim")
    ax2d.set_title(
        f"Ground Track | Distance: {result.summary['distance_flown_km']:.2f} km | Landing Err: {result.summary['landing_error_m']:.2f} m",
        fontweight="bold",
        fontsize=10.5,
    )
    ax2d.set_xlabel("East (m)")
    ax2d.set_ylabel("North (m)")
    ax2d.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def plot_control_telemetry(result: MissionResult, out_path: Path) -> None:
    tel = result.telemetry
    t = tel.time_s
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0), dpi=160, sharex=True)
    _apply_theme(fig, list(axes.flat))

    ax = axes[0, 0]
    ax.plot(t, -tel.pos_ned[:, 2], color=CYAN, linewidth=2.0, label="Altitude AGL (m)")
    ax.plot(t, -tel.est_pos_ned[:, 2], color=ORANGE, linestyle="--", linewidth=1.2, alpha=0.8, label="ESKF Alt (m)")
    ax.set_ylabel("Altitude (m)")
    ax.set_title("Altitude Profile", fontweight="bold")
    ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(t, tel.airspeed_ms, color=BLUE, linewidth=2.0, label="True Airspeed (m/s)")
    ax.axhline(16.5, color=YELLOW, linestyle=":", linewidth=1.1, label="Min FW Airspeed (16.5)")
    ax.axhline(22.0, color=GREEN, linestyle="--", linewidth=1.1, label="Nominal Cruise (22.0)")
    ax2 = ax.twinx()
    ax2.plot(t, tel.fw_blend * 100.0, color=ORANGE, alpha=0.85, linewidth=1.4, label="FW Blend (%)")
    ax2.set_ylabel("FW Authority (%)", color=ORANGE)
    ax2.tick_params(colors=ORANGE, labelsize=8.5)
    ax2.set_ylim(-5, 110)
    ax.set_ylabel("Airspeed (m/s)")
    ax.set_title("Airspeed & Transition Authority Blend", fontweight="bold")
    ax.legend(loc="upper left", facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(t, np.rad2deg(tel.euler_rad[:, 0]), color=CYAN, linewidth=1.5, label="Roll φ (deg)")
    ax.plot(t, np.rad2deg(tel.euler_rad[:, 1]), color=ORANGE, linewidth=1.5, label="Pitch θ (deg)")
    ax.plot(t, tel.alpha_deg, color=GREEN, linewidth=1.3, linestyle="--", label="AoA α (deg)")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title("Attitude Angles & Angle of Attack", fontweight="bold")
    ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    ax = axes[1, 1]
    ax.plot(t, tel.lift_thrust_total_n, color=CYAN, linewidth=1.8, label="4× Lift Rotors Thrust (N)")
    ax.plot(t, tel.pusher_thrust_n, color=ORANGE, linewidth=1.8, label="Pusher Thrust (N)")
    ax.axhline(12.0 * 9.80665, color=MUTED_TEXT, linestyle=":", linewidth=1.1, label="Vehicle Weight (N)")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel("Thrust (N)")
    ax.set_title("Propulsion Handover (Quad → Pusher → Quad)", fontweight="bold")
    ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    fig.suptitle("AV-400 AeroValkyrie — 6-DOF Closed-Loop Flight Telemetry", color=TEXT_COLOR, fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def plot_energy_aerodynamics(result: MissionResult, out_path: Path) -> None:
    tel = result.telemetry
    t = tel.time_s
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=160)
    _apply_theme(fig, list(axes))

    ax = axes[0]
    ax.plot(t, tel.total_power_w, color=YELLOW, linewidth=1.8, label="Total Electrical (W)")
    ax.plot(t, tel.lift_power_w, color=CYAN, linewidth=1.3, alpha=0.85, label="Lift Rotors (W)")
    ax.plot(t, tel.pusher_power_w, color=ORANGE, linewidth=1.3, alpha=0.85, label="Pusher Prop (W)")
    ax.set_title("Power Breakdown", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Electrical Power (W)")
    ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.0)

    ax = axes[1]
    ax.plot(t, tel.battery_soc * 100.0, color=GREEN, linewidth=2.0, label="SoC (%)")
    ax.set_ylabel("State of Charge (%)", color=GREEN)
    ax.set_xlabel("Time (s)")
    ax.set_title("12S 10Ah Battery Discharge & Voltage", fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(t, tel.battery_voltage_v, color=CYAN, linewidth=1.5, linestyle="--", label="Pack Voltage (V)")
    ax2.set_ylabel("Terminal Voltage (V)", color=CYAN)
    ax2.tick_params(colors=CYAN, labelsize=8.5)

    ax = axes[2]
    mask = tel.fw_blend > 0.85
    if np.any(mask):
        ax.scatter(tel.cd[mask], tel.cl[mask], c=tel.airspeed_ms[mask], cmap="plasma", s=10, alpha=0.8)
    ax.set_title("In-Flight Cruise Drag Polar (CL vs CD)", fontweight="bold")
    ax.set_xlabel("Drag Coefficient CD")
    ax.set_ylabel("Lift Coefficient CL")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def plot_eskf_estimation(result: MissionResult, out_path: Path) -> None:
    tel = result.telemetry
    t = tel.time_s
    err = tel.est_pos_ned - tel.pos_ned
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6), dpi=160, sharex=True)
    _apply_theme(fig, list(axes.flat))

    labels = ["North Position Error", "East Position Error", "Down Position Error"]
    colors = [CYAN, ORANGE, GREEN]
    for idx in range(3):
        ax = axes.flat[idx]
        sigma = tel.eskf_pos_std_m[:, idx]
        ax.plot(t, err[:, idx], color=colors[idx], linewidth=1.15, label="ESKF Error")
        ax.fill_between(t, -3.0 * sigma, 3.0 * sigma, color=colors[idx], alpha=0.16, label="±3σ Bound")
        ax.set_title(labels[idx], fontweight="bold")
        ax.set_ylabel("Error (m)")
        if idx >= 2:
            ax.set_xlabel("Time (s)")
        ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.0)

    # 4th panel: Barometer bias estimation convergence (16th ESKF state)
    ax_b = axes.flat[3]
    b_sig = tel.eskf_baro_bias_std_m
    ax_b.plot(t, tel.eskf_baro_bias_m, color=MAGENTA, linewidth=1.5, label="Estimated Baro Bias")
    ax_b.axhline(tel.true_baro_bias_m, color=GREEN, linestyle="--", linewidth=1.3, label=f"True Bias ({tel.true_baro_bias_m:.2f} m)")
    ax_b.fill_between(
        t,
        tel.eskf_baro_bias_m - 3.0 * b_sig,
        tel.eskf_baro_bias_m + 3.0 * b_sig,
        color=MAGENTA,
        alpha=0.15,
        label="±3σ Bound",
    )
    ax_b.set_title("Barometer Bias Estimation (16th State)", fontweight="bold")
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Bias (m)")
    ax_b.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.0)

    rmse = float(result.summary["eskf_pos_rmse_m"])
    nees = float(result.summary.get("eskf_mean_nees", 0.0))
    cov3 = float(result.summary.get("eskf_within_3sigma_pct", 0.0))
    fig.suptitle(
        f"16-State ESKF Consistency | 3D RMSE: {rmse:.2f} m | Mean NEES: {nees:.2f} (ideal 3.0) | Within ±3σ: {cov3:.1f}%",
        color=TEXT_COLOR,
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def plot_flight_envelope(points: list[EnvelopePoint], out_path: Path) -> None:
    va = np.array([p.airspeed_ms for p in points])
    ld = np.array([p.lift_to_drag for p in points])
    pwr = np.array([p.total_power_w for p in points])
    rng_km = np.array([p.range_km for p in points])
    end_min = np.array([p.endurance_min for p in points])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=160)
    _apply_theme(fig, list(axes))

    axes[0].plot(va, ld, color=CYAN, linewidth=2.2)
    idx_ld = int(np.argmax(ld))
    axes[0].scatter([va[idx_ld]], [ld[idx_ld]], color=ORANGE, s=60, zorder=5)
    axes[0].annotate(
        f"Best L/D: {ld[idx_ld]:.1f} @ {va[idx_ld]:.1f} m/s",
        (va[idx_ld], ld[idx_ld]),
        xytext=(10, -18),
        textcoords="offset points",
        color=TEXT_COLOR,
        fontsize=8.5,
    )
    axes[0].set_title("Aerodynamic Efficiency (L/D vs Airspeed)", fontweight="bold")
    axes[0].set_xlabel("True Airspeed (m/s)")
    axes[0].set_ylabel("Lift-to-Drag Ratio (L/D)")

    axes[1].plot(va, pwr, color=ORANGE, linewidth=2.2)
    idx_p = int(np.argmin(pwr))
    axes[1].scatter([va[idx_p]], [pwr[idx_p]], color=GREEN, s=60, zorder=5)
    axes[1].annotate(
        f"Min Power: {pwr[idx_p]:.0f} W @ {va[idx_p]:.1f} m/s",
        (va[idx_p], pwr[idx_p]),
        xytext=(8, 12),
        textcoords="offset points",
        color=TEXT_COLOR,
        fontsize=8.5,
    )
    axes[1].set_title("Level Trim Power Required", fontweight="bold")
    axes[1].set_xlabel("True Airspeed (m/s)")
    axes[1].set_ylabel("Total Electrical Power (W)")

    axes[2].plot(va, rng_km, color=BLUE, linewidth=2.2, label="Range (km)")
    axes[2].set_ylabel("Cruise Range (km)", color=BLUE)
    axes[2].set_xlabel("True Airspeed (m/s)")
    axes[2].set_title("Estimated Range & Endurance (80% DoD)", fontweight="bold")
    ax2 = axes[2].twinx()
    ax2.plot(va, end_min, color=GREEN, linewidth=1.8, linestyle="--", label="Endurance (min)")
    ax2.set_ylabel("Endurance (min)", color=GREEN)
    ax2.tick_params(colors=GREEN, labelsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def plot_monte_carlo_summary(mc: MonteCarloResult, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    _apply_theme(fig, list(axes))

    axes[0].hist(mc.landing_errors_m, bins=max(6, mc.n_trials // 2), color=CYAN, edgecolor=BG_DARK, alpha=0.85)
    axes[0].axvline(mc.cep50_m, color=GREEN, linestyle="--", linewidth=1.8, label=f"CEP50: {mc.cep50_m:.2f} m")
    axes[0].axvline(mc.cep95_m, color=ORANGE, linestyle="--", linewidth=1.8, label=f"CEP95: {mc.cep95_m:.2f} m")
    axes[0].set_title(f"Touchdown Dispersion (N={mc.n_trials}, On-Pad={mc.completion_rate*100:.1f}%)", fontweight="bold")
    axes[0].set_xlabel("Horizontal Landing Error (m)")
    axes[0].set_ylabel("Trials")
    axes[0].legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    axes[1].scatter(mc.energy_used_wh, mc.eskf_rmse_m, color=ORANGE, s=65, edgecolor=TEXT_COLOR, linewidth=0.5)
    axes[1].set_title("Mission Energy vs ESKF Navigation RMSE", fontweight="bold")
    axes[1].set_xlabel("Total Energy Consumed (Wh)")
    axes[1].set_ylabel("3D Position RMSE (m)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)
