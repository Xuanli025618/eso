"""Phase 2 High-Fidelity MuJoCo 3D Physics Closed-Loop Validation.

Evaluates sim-to-sim robustness on MuJoCoDiffDriveEnv under real 3D rigid-body contact
dynamics, wet-floor slip (floor_friction=0.18), 8 N external lateral push, +1.5 kg added
payload mass, and moving virtual obstacles across Circle and Figure-8 trajectories.

Controllers compared:
  1. LTV-LQR
  2. Pure-NMPC (CasADi)
  3. ESO-CBF-LTV-MPC (OSQP)

Exports (under outputs/<exp_name>/, default phase2_frozen):
  - tables/phase2_mujoco_results.json
  - data/phase2_mujoco_traces.npz
  - figures/fig09_mujoco_physics_validation.png (300 DPI; add --export-pdf for vector PDF)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as MplCircle

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.output_layout import resolve_experiment_dirs
from sim_core.robot_model import RobotParams, wrap_angle
from sim_core.trajectories import CircleTrajectory, FigureEightTrajectory
from sim_core.scenarios import DynamicObstacle, ObstacleSnapshot
from sim_core.mujoco_env import MuJoCoDiffDriveEnv
from controllers.baselines import LTVLQRController, PureNMPCController
from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController


MUJOCO_CONTROLLERS = [
    ("ltv_lqr", "LTV-LQR"),
    ("pure_nmpc", "Pure-NMPC (CasADi)"),
    ("eso_cbf_osqp", "ESO-CBF-LTV-MPC (OSQP)"),
]

CTRL_COLORS = {
    "ltv_lqr": "#56B4E9",
    "pure_nmpc": "#D55E00",
    "eso_cbf_osqp": "#0072B2",
}

CTRL_STYLES = {
    "ltv_lqr": ":",
    "pure_nmpc": "-.",
    "eso_cbf_osqp": "-",
}


@dataclass
class MuJoCoDisturbanceWindow:
    """Physical runtime disturbance injected directly into MuJoCo physics."""

    t_start: float
    t_end: float
    ext_force_world: np.ndarray
    ext_torque_z: float = 0.0
    floor_friction: float | None = None
    added_payload_kg: float = 0.0
    label: str = ""


@dataclass
class MuJoCoTaskSpec:
    """Complete MuJoCo validation benchmark task."""

    task_id: str
    title: str
    trajectory: CircleTrajectory | FigureEightTrajectory
    duration: float
    init_offset: tuple[float, float, float]
    obstacles: list[DynamicObstacle]
    windows: list[MuJoCoDisturbanceWindow]
    slip_eval_window: tuple[float, float]


def _make_crossing_obstacle(
    traj: CircleTrajectory | FigureEightTrajectory,
    t_hit: float,
    cross_speed: float,
    radius: float = 0.18,
    side_sign: float = 1.0,
    lateral_shift: float = 0.0,
) -> DynamicObstacle:
    """Create a moving virtual obstacle crossing transversely across the reference path."""
    pt = traj.sample(t_hit)
    tx, ty = float(np.cos(pt.theta)), float(np.sin(pt.theta))
    nx, ny = -ty, tx
    p_start = traj.sample(0.0).pose[:2]

    best_obs = None
    best_min_d = -1.0
    for sgn in (side_sign, -side_sign):
        vx = sgn * cross_speed * nx
        vy = sgn * cross_speed * ny
        x_hit = pt.x + lateral_shift * nx
        y_hit = pt.y + lateral_shift * ny
        cand = DynamicObstacle(
            x0=float(x_hit - vx * t_hit),
            y0=float(y_hit - vy * t_hit),
            vx=float(vx),
            vy=float(vy),
            radius=float(radius),
        )
        min_d = min(
            float(np.linalg.norm(cand.state_at(t)[0] - p_start))
            for t in np.linspace(0.0, min(2.5, t_hit - 1.2), 12)
        )
        if min_d > 1.0:
            return cand
        if min_d > best_min_d:
            best_min_d = min_d
            best_obs = cand
    assert best_obs is not None
    return best_obs


def build_mujoco_tasks() -> list[MuJoCoTaskSpec]:
    """Construct Circle and Figure-8 MuJoCo physics validation tasks."""
    # Task 1: Circle with wet-floor slip (mu=0.24), controllable 4.5 N lateral push (< mu*m*g), +1.5 kg payload, & 2 crossing obstacles
    traj_circ = CircleTrajectory(radius=1.45, speed=0.55)
    obs_circ = [
        _make_crossing_obstacle(traj_circ, t_hit=10.0, cross_speed=0.26, radius=0.18, side_sign=1.0, lateral_shift=0.02),
        _make_crossing_obstacle(traj_circ, t_hit=15.0, cross_speed=0.28, radius=0.18, side_sign=-1.0, lateral_shift=-0.02),
    ]
    win_circ = [
        MuJoCoDisturbanceWindow(
            t_start=4.5,
            t_end=7.5,
            ext_force_world=np.array([0.0, 4.5], dtype=float),
            ext_torque_z=0.0,
            floor_friction=0.24,
            added_payload_kg=1.5,
            label="Wet Floor (mu=0.24) + 4.5N Push + 1.5kg",
        ),
        MuJoCoDisturbanceWindow(
            t_start=7.5,
            t_end=16.5,
            ext_force_world=np.array([0.0, 0.0], dtype=float),
            ext_torque_z=0.0,
            floor_friction=None,
            added_payload_kg=1.5,
            label="Sustained +1.5kg Payload",
        ),
        MuJoCoDisturbanceWindow(
            t_start=11.5,
            t_end=14.0,
            ext_force_world=np.array([3.5, -2.0], dtype=float),
            ext_torque_z=0.12,
            floor_friction=0.25,
            added_payload_kg=1.5,
            label="Wet Floor + Yaw Torque",
        ),
    ]
    task_circ = MuJoCoTaskSpec(
        task_id="circle_slip_obs",
        title="MuJoCo Circle: Wet-Floor Slip + 4.5 N Push + 1.5 kg Payload + Moving Obstacles",
        trajectory=traj_circ,
        duration=18.0,
        init_offset=(-0.15, 0.0, 0.0),
        obstacles=obs_circ,
        windows=win_circ,
        slip_eval_window=(4.5, 7.5),
    )

    # Task 2: Figure-8 with wet-floor slip (mu=0.24), controllable 4.5 N push, +1.5 kg payload, & 2 crossing obstacles
    traj_fig8 = FigureEightTrajectory(amp_x=2.0, amp_y=1.2, period=24.0)
    obs_fig8 = [
        _make_crossing_obstacle(traj_fig8, t_hit=11.5, cross_speed=0.28, radius=0.18, side_sign=-1.0, lateral_shift=-0.02),
        _make_crossing_obstacle(traj_fig8, t_hit=19.2, cross_speed=0.28, radius=0.18, side_sign=1.0, lateral_shift=0.02),
    ]
    win_fig8 = [
        MuJoCoDisturbanceWindow(
            t_start=5.5,
            t_end=8.5,
            ext_force_world=np.array([0.0, 4.5], dtype=float),
            ext_torque_z=0.0,
            floor_friction=0.24,
            added_payload_kg=1.5,
            label="Wet Floor (mu=0.24) + 4.5N Push + 1.5kg",
        ),
        MuJoCoDisturbanceWindow(
            t_start=8.5,
            t_end=21.0,
            ext_force_world=np.array([0.0, 0.0], dtype=float),
            ext_torque_z=0.0,
            floor_friction=None,
            added_payload_kg=1.5,
            label="Sustained +1.5kg Payload",
        ),
        MuJoCoDisturbanceWindow(
            t_start=14.5,
            t_end=17.0,
            ext_force_world=np.array([-3.8, -3.0], dtype=float),
            ext_torque_z=0.14,
            floor_friction=0.24,
            added_payload_kg=1.5,
            label="Wet Floor + Lateral/Yaw Push",
        ),
    ]
    task_fig8 = MuJoCoTaskSpec(
        task_id="fig8_slip_obs",
        title="MuJoCo Figure-8: Wet-Floor Slip + 4.5 N Push + 1.5 kg Payload + Moving Obstacles",
        trajectory=traj_fig8,
        duration=24.0,
        init_offset=(0.0, -0.18, 0.12),
        obstacles=obs_fig8,
        windows=win_fig8,
        slip_eval_window=(5.5, 8.5),
    )
    return [task_circ, task_fig8]


def _evaluate_physics_disturbance(
    t: float,
    windows: list[MuJoCoDisturbanceWindow],
) -> tuple[np.ndarray, float, float | None, float]:
    """Combine overlapping MuJoCo runtime wrench, friction, and payload specifications."""
    ext_force = np.zeros(2, dtype=float)
    ext_torque = 0.0
    friction: float | None = None
    payload = 0.0
    for w in windows:
        if w.t_start <= t <= w.t_end:
            ext_force += w.ext_force_world
            ext_torque += w.ext_torque_z
            if w.floor_friction is not None:
                friction = w.floor_friction if friction is None else min(friction, w.floor_friction)
            payload = max(payload, w.added_payload_kg)
    return ext_force, ext_torque, friction, payload


def _extract_eso_margin(controller) -> float:
    """Read exact adaptive Robust D-CBF margin delta_margin(t) from DiscreteLESO if present."""
    eso = getattr(controller, "eso", None)
    if eso is None:
        return float(getattr(controller, "safety_margin", 0.0))
    return float(
        np.clip(
            eso.margin_min + eso.margin_gain * max(eso._innov_ema - 0.40, 0.0),
            eso.margin_min,
            eso.margin_max,
        )
    )


def _make_controller(ctrl_key: str, dt: float, params: RobotParams):
    if ctrl_key == "ltv_lqr":
        return LTVLQRController(dt=dt, params=params)
    if ctrl_key == "pure_nmpc":
        return PureNMPCController(dt=dt, horizon=16, params=params, max_obstacles=6)
    if ctrl_key == "eso_cbf_osqp":
        return ESOCBFLTVMPCController(dt=dt, horizon=16, params=params, max_obstacles=6)
    raise ValueError(f"Unknown MuJoCo controller key: {ctrl_key}")


def run_mujoco_rollout(
    ctrl_key: str,
    task: MuJoCoTaskSpec,
    dt: float,
    params: RobotParams,
) -> dict:
    """Execute one closed-loop rollout in MuJoCoDiffDriveEnv."""
    env = MuJoCoDiffDriveEnv(dt=dt, params=params)
    ctrl = _make_controller(ctrl_key, dt=dt, params=params)
    ctrl.reset()

    n_h = int(getattr(ctrl, "N", 20))
    n_steps = int(round(task.duration / dt))
    n_obs = len(task.obstacles)

    p0 = task.trajectory.sample(0.0)
    st = env.reset(
        p0.x + task.init_offset[0],
        p0.y + task.init_offset[1],
        wrap_angle(p0.theta + task.init_offset[2]),
    )

    ts = np.zeros(n_steps, dtype=float)
    states = np.zeros((n_steps, 5), dtype=float)
    refs = np.zeros((n_steps, 3), dtype=float)
    ctrls = np.zeros((n_steps, 2), dtype=float)
    pos_err = np.zeros(n_steps, dtype=float)
    min_clear = np.full(n_steps, np.inf, dtype=float)
    lat_slip_true = np.zeros(n_steps, dtype=float)
    d_hat = np.zeros((n_steps, 3), dtype=float)
    safety_margin = np.zeros(n_steps, dtype=float)
    solve_ms = np.zeros(n_steps, dtype=float)
    feasible = np.ones(n_steps, dtype=bool)
    max_slack = np.zeros(n_steps, dtype=float)
    obs_traj = np.zeros((n_steps, n_obs, 3), dtype=float)
    obs_vel = np.zeros((n_steps, n_obs, 2), dtype=float)

    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = task.trajectory.horizon(t, dt, n_h)

        snaps: list[ObstacleSnapshot] = []
        c_min = float("inf")
        for j, obs in enumerate(task.obstacles):
            op, ov = obs.state_at(t)
            snaps.append(ObstacleSnapshot(pos=op, vel=ov, radius=obs.radius))
            obs_traj[k, j, 0] = op[0]
            obs_traj[k, j, 1] = op[1]
            obs_traj[k, j, 2] = obs.radius
            obs_vel[k, j] = ov
            clear_j = float(np.linalg.norm(st[:2] - op)) - (params.body_radius + obs.radius)
            c_min = min(c_min, clear_j)

        ts[k] = t
        states[k] = st
        refs[k] = ref_poses[0]
        pos_err[k] = float(np.linalg.norm(st[:2] - ref_poses[0, :2]))
        min_clear[k] = c_min if n_obs > 0 else np.nan
        lat_slip_true[k] = env.get_lateral_slip_velocity()

        out = ctrl.compute(st, ref_poses, ref_ctrls, obstacles=snaps)
        ctrls[k] = out.u
        solve_ms[k] = float(out.solve_time_ms)
        feasible[k] = bool(out.feasible)
        max_slack[k] = float(out.max_slack)
        if out.d_hat is not None:
            d_hat[k] = out.d_hat
        safety_margin[k] = _extract_eso_margin(ctrl)

        ext_f, ext_tz, fric, payload = _evaluate_physics_disturbance(t, task.windows)
        st = env.step(
            out.u,
            ext_force_world=ext_f,
            ext_torque_z=ext_tz,
            floor_friction=fric,
            added_payload_kg=payload,
        )

    # Check final post-step clearance too
    final_c_min = float(np.nanmin(min_clear)) if n_obs > 0 else float("nan")
    if n_obs > 0:
        t_end = n_steps * dt
        for obs in task.obstacles:
            op, _ = obs.state_at(t_end)
            final_c_min = min(final_c_min, float(np.linalg.norm(st[:2] - op)) - (params.body_radius + obs.radius))

    ss_idx = int(round(2.5 / dt))
    slip_mask = (ts >= task.slip_eval_window[0]) & (ts <= task.slip_eval_window[1])
    rmse_ss_cm = float(np.sqrt(np.mean(pos_err[ss_idx:] ** 2)) * 100.0)
    max_err_ss_cm = float(np.max(pos_err[ss_idx:]) * 100.0)
    slip_rmse_cm = float(np.sqrt(np.mean(pos_err[slip_mask] ** 2)) * 100.0)
    tv_u = float(np.mean(np.abs(np.diff(ctrls, axis=0))))

    eso_corr = None
    eso_lat_rmse = None
    if ctrl_key == "eso_cbf_osqp":
        if np.std(lat_slip_true) > 1e-5 and np.std(d_hat[:, 2]) > 1e-5:
            eso_corr = float(np.corrcoef(lat_slip_true, d_hat[:, 2])[0, 1])
        eso_lat_rmse = float(np.sqrt(np.mean((lat_slip_true - d_hat[:, 2]) ** 2)))

    metrics = {
        "rmse_ss_cm": round(rmse_ss_cm, 3),
        "max_err_ss_cm": round(max_err_ss_cm, 3),
        "slip_window_rmse_cm": round(slip_rmse_cm, 3),
        "min_clearance_m": None if np.isnan(final_c_min) else round(float(final_c_min), 4),
        "collision": bool(n_obs > 0 and final_c_min <= 0.0),
        "feasible_rate_pct": round(float(100.0 * np.mean(feasible)), 2),
        "mean_ms": round(float(np.mean(solve_ms)), 3),
        "p99_ms": round(float(np.percentile(solve_ms, 99)), 3),
        "tv_u": round(tv_u, 4),
        "max_slack_m": round(float(np.max(max_slack)), 5),
        "peak_true_lat_slip_mps": round(float(np.max(np.abs(lat_slip_true))), 4),
        "eso_lat_slip_rmse_mps": None if eso_lat_rmse is None else round(eso_lat_rmse, 4),
        "eso_lat_slip_corr": None if eso_corr is None else round(eso_corr, 4),
    }

    return {
        "t": ts,
        "states": states,
        "refs": refs,
        "ctrls": ctrls,
        "pos_err": pos_err,
        "min_clear": min_clear,
        "lat_slip_true": lat_slip_true,
        "d_hat": d_hat,
        "safety_margin": safety_margin,
        "solve_ms": solve_ms,
        "feasible": feasible,
        "max_slack": max_slack,
        "obs_traj": obs_traj,
        "obs_vel": obs_vel,
        "metrics": metrics,
    }


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
        }
    )


def plot_mujoco_validation(
    traces_npz_path: Path,
    fig_dir: Path,
    params: RobotParams | None = None,
    export_pdf: bool = False,
) -> None:
    """Render crisp 2x2 IEEE diagnostic figure fig09_mujoco_physics_validation (.png, optional .pdf)."""
    params = params or RobotParams()
    data = np.load(traces_npz_path, allow_pickle=False)
    _configure_ieee_style()

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=300)
    fig.suptitle(
        "High-Fidelity MuJoCo 3D Physics Validation (Wet-Floor Slip $\\mu=0.24$, 4.5 N Push, +1.5 kg Payload & Moving Obstacles)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel (a): Circle 2D trajectory + moving obstacles ---
    ax = axes[0, 0]
    tid = "circle_slip_obs"
    refs = data[f"{tid}__refs"]
    obs_traj = data[f"{tid}__obs_traj"]
    t_c = data[f"{tid}__t"]
    ax.plot(refs[:, 0], refs[:, 1], "k:", lw=1.4, label="Reference", zorder=1)

    # Shade wet-floor + 8N push reference arc
    slip_mask = (t_c >= 4.5) & (t_c <= 7.5)
    ax.plot(
        refs[slip_mask, 0],
        refs[slip_mask, 1],
        color="#F4D03F",
        lw=7.5,
        alpha=0.45,
        solid_capstyle="round",
        label="4.5 N Push + $\\mu=0.24$",
        zorder=0,
    )

    # Plot moving obstacle trajectories and closest-approach disks for OSQP
    osqp_st = data[f"{tid}__eso_cbf_osqp__states"]
    for j in range(obs_traj.shape[1]):
        dists = np.linalg.norm(osqp_st[:, :2] - obs_traj[:, j, :2], axis=1)
        k_cpa = int(np.argmin(dists))
        k0 = max(0, k_cpa - 25)
        k1 = min(len(t_c) - 1, k_cpa + 25)
        ax.plot(obs_traj[k0:k1, j, 0], obs_traj[k0:k1, j, 1], color="#7F8C8D", ls="--", lw=1.1, alpha=0.75)
        ox, oy, r_obs = obs_traj[k_cpa, j]
        lbl_obs = "Moving Obstacles (CPA)" if j == 0 else None
        ax.add_patch(MplCircle((ox, oy), r_obs, facecolor="#95A5A6", edgecolor="#2C3E50", lw=1.2, alpha=0.80, zorder=4, label=lbl_obs))
        ax.add_patch(
            MplCircle((ox, oy), r_obs + params.body_radius, facecolor="none", edgecolor="#C0392B", ls=":", lw=1.0, alpha=0.7, zorder=4)
        )
        # Velocity arrow
        ov = data[f"{tid}__obs_vel"][k_cpa, j]
        ax.annotate(
            "",
            xy=(ox + 0.9 * ov[0], oy + 0.9 * ov[1]),
            xytext=(ox, oy),
            arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=1.3),
            zorder=5,
        )

    for key, label in MUJOCO_CONTROLLERS:
        st = data[f"{tid}__{key}__states"]
        lw = 2.2 if key == "eso_cbf_osqp" else 1.5
        zord = 6 if key == "eso_cbf_osqp" else 3
        ax.plot(st[:, 0], st[:, 1], CTRL_STYLES[key], color=CTRL_COLORS[key], lw=lw, label=label, zorder=zord)

    ax.set_title("(a) MuJoCo Circle Trajectory Under Slip, Push & Dynamic Obstacles")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.10, 2.25)
    ax.legend(loc="lower left", ncol=2, fontsize=7.5, framealpha=0.92)

    # --- Panel (b): Figure-8 2D trajectory + moving obstacles ---
    ax = axes[0, 1]
    tid8 = "fig8_slip_obs"
    refs8 = data[f"{tid8}__refs"]
    obs_traj8 = data[f"{tid8}__obs_traj"]
    t_8 = data[f"{tid8}__t"]
    ax.plot(refs8[:, 0], refs8[:, 1], "k:", lw=1.4, label="Reference", zorder=1)

    slip_mask8 = (t_8 >= 5.5) & (t_8 <= 8.5)
    ax.plot(
        refs8[slip_mask8, 0],
        refs8[slip_mask8, 1],
        color="#F4D03F",
        lw=7.5,
        alpha=0.45,
        solid_capstyle="round",
        label="4.5 N Push + $\\mu=0.24$",
        zorder=0,
    )

    osqp_st8 = data[f"{tid8}__eso_cbf_osqp__states"]
    for j in range(obs_traj8.shape[1]):
        dists = np.linalg.norm(osqp_st8[:, :2] - obs_traj8[:, j, :2], axis=1)
        k_cpa = int(np.argmin(dists))
        k0 = max(0, k_cpa - 25)
        k1 = min(len(t_8) - 1, k_cpa + 25)
        ax.plot(obs_traj8[k0:k1, j, 0], obs_traj8[k0:k1, j, 1], color="#7F8C8D", ls="--", lw=1.1, alpha=0.75)
        ox, oy, r_obs = obs_traj8[k_cpa, j]
        ax.add_patch(MplCircle((ox, oy), r_obs, facecolor="#95A5A6", edgecolor="#2C3E50", lw=1.2, alpha=0.80, zorder=4))
        ax.add_patch(
            MplCircle((ox, oy), r_obs + params.body_radius, facecolor="none", edgecolor="#C0392B", ls=":", lw=1.0, alpha=0.7, zorder=4)
        )
        ov = data[f"{tid8}__obs_vel"][k_cpa, j]
        ax.annotate(
            "",
            xy=(ox + 0.9 * ov[0], oy + 0.9 * ov[1]),
            xytext=(ox, oy),
            arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=1.3),
            zorder=5,
        )

    for key, label in MUJOCO_CONTROLLERS:
        st = data[f"{tid8}__{key}__states"]
        lw = 2.2 if key == "eso_cbf_osqp" else 1.5
        zord = 6 if key == "eso_cbf_osqp" else 3
        ax.plot(st[:, 0], st[:, 1], CTRL_STYLES[key], color=CTRL_COLORS[key], lw=lw, label=label, zorder=zord)

    ax.set_title("(b) MuJoCo Figure-8 Trajectory Under Slip, Push & Dynamic Obstacles")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.60, 2.60)
    ax.set_ylim(-1.75, 1.85)
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.92)

    # --- Panel (c): Position Error & Min Obstacle Clearance on Circle ---
    ax = axes[1, 0]
    ax.axvspan(4.5, 7.5, color="#F9E79F", alpha=0.50, label="4.5 N Push + $\\mu=0.24$ + 1.5 kg")
    ax.axvspan(11.5, 14.0, color="#FADBD8", alpha=0.40, label="Wet Floor + Yaw Torque")
    for key, label in MUJOCO_CONTROLLERS:
        err_cm = data[f"{tid}__{key}__pos_err"] * 100.0
        lw = 2.1 if key == "eso_cbf_osqp" else 1.45
        ax.plot(t_c, err_cm, CTRL_STYLES[key], color=CTRL_COLORS[key], lw=lw, label=label)
    ax.set_title("(c) MuJoCo Circle Position Tracking Error $\\|e_p(t)\\|$")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position Error [cm]")
    ax.set_xlim(0.0, float(t_c[-1]))
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # --- Panel (d): True MuJoCo 3D Contact Lateral Slip vs ESO Estimate + Clearance Inset ---
    ax = axes[1, 1]
    slip_true = data[f"{tid}__eso_cbf_osqp__lat_slip_true"]
    d_hat_osqp = data[f"{tid}__eso_cbf_osqp__d_hat"]
    min_cl_osqp = data[f"{tid}__eso_cbf_osqp__min_clear"]
    min_cl_pure = data[f"{tid}__pure_nmpc__min_clear"]
    min_cl_lqr = data[f"{tid}__ltv_lqr__min_clear"]

    ax.axvspan(4.5, 7.5, color="#F9E79F", alpha=0.45, label="4.5 N Push + $\\mu=0.24$")
    ax.plot(t_c, slip_true, color="#1C2833", lw=1.8, label="MuJoCo 3D Contact Slip $v_y^{\\mathrm{true}}$")
    ax.plot(t_c, d_hat_osqp[:, 2], color="#009E73", ls="--", lw=2.0, label="Discrete LESO Estimate $\\hat{d}_y$")
    ax.set_title("(d) Sim-to-Sim Contact Lateral Slip Estimation & Obstacle Clearance")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Body Lateral Slip Velocity [m/s]")
    ax.set_xlim(0.0, float(t_c[-1]))
    y_slip_max = max(0.30, float(np.max(np.abs(slip_true))) * 1.55)
    ax.set_ylim(-y_slip_max, y_slip_max * 1.35)

    # Secondary axis: obstacle surface clearance h(t) during obstacle encounter phase
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(t_c, np.clip(min_cl_osqp, -0.3, 1.0), color="#0072B2", lw=1.5, alpha=0.85, label="OSQP Min Clear $h(t)$")
    ax2.plot(t_c, np.clip(min_cl_pure, -0.3, 1.0), color="#D55E00", ls="-.", lw=1.2, alpha=0.75, label="Pure-NMPC $h(t)$")
    ax2.plot(t_c, np.clip(min_cl_lqr, -0.3, 1.0), color="#56B4E9", ls=":", lw=1.2, alpha=0.75, label="LTV-LQR $h(t)$")
    ax2.axhline(0.0, color="#C0392B", ls="--", lw=1.1, alpha=0.85)
    ax2.set_ylabel("Obstacle Surface Clearance $h(t)$ [m]", color="#0072B2")
    ax2.tick_params(axis="y", labelcolor="#0072B2")
    ax2.set_ylim(-0.25, 1.15)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=7.0, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / "fig09_mujoco_physics_validation.png"
    fig.savefig(png_path, dpi=300)
    if export_pdf:
        pdf_path = fig_dir / "fig09_mujoco_physics_validation.pdf"
        fig.savefig(pdf_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 MuJoCo 3D physics validation.")
    parser.add_argument("--dt", type=float, default=0.05, help="Control sample period [s].")
    parser.add_argument("--exp-name", type=str, default="phase2_frozen", help="Experiment subfolder under outputs/.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional explicit experiment directory override.")
    parser.add_argument("--export-pdf", action="store_true", help="Also export vector PDF alongside 300 DPI PNG.")
    args = parser.parse_args()

    dirs = resolve_experiment_dirs(args.exp_name, out_dir=args.out_dir)
    params = RobotParams()
    tasks = build_mujoco_tasks()

    all_metrics: dict[str, dict] = {}
    npz_payload: dict[str, np.ndarray] = {"dt": np.array(args.dt, dtype=float)}

    print("Running Phase 2 MuJoCo 3D Physics Closed-Loop Validation...")
    for task in tasks:
        all_metrics[task.task_id] = {"title": task.title, "controllers": {}}
        print(f"\n=== Task: {task.title} ===")
        header = (
            f"{'Controller':<24} | {'SS-RMSE':>9} | {'SlipRMSE':>9} | {'MinClear':>9} | "
            f"{'Coll':>5} | {'Feas%':>6} | {'P99 ms':>7}"
        )
        print(header)
        print("-" * len(header))

        shared_saved = False
        for key, label in MUJOCO_CONTROLLERS:
            res = run_mujoco_rollout(key, task, dt=args.dt, params=params)
            m = res["metrics"]
            all_metrics[task.task_id]["controllers"][label] = m

            if not shared_saved:
                npz_payload[f"{task.task_id}__t"] = res["t"]
                npz_payload[f"{task.task_id}__refs"] = res["refs"]
                npz_payload[f"{task.task_id}__obs_traj"] = res["obs_traj"]
                npz_payload[f"{task.task_id}__obs_vel"] = res["obs_vel"]
                shared_saved = True

            for field in (
                "states",
                "ctrls",
                "pos_err",
                "min_clear",
                "lat_slip_true",
                "d_hat",
                "safety_margin",
                "solve_ms",
                "feasible",
                "max_slack",
            ):
                npz_payload[f"{task.task_id}__{key}__{field}"] = res[field]

            mc_str = "N/A" if m["min_clearance_m"] is None else f"{m['min_clearance_m']:>7.3f} m"
            coll_str = "YES" if m["collision"] else "NO"
            print(
                f"{label:<24} | {m['rmse_ss_cm']:>6.2f} cm | {m['slip_window_rmse_cm']:>6.2f} cm | "
                f"{mc_str:>9} | {coll_str:>5} | {m['feasible_rate_pct']:>5.1f}% | {m['p99_ms']:>5.2f}ms"
            )

    json_path = dirs.ensure_tables() / "phase2_mujoco_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    npz_path = dirs.ensure_data() / "phase2_mujoco_traces.npz"
    np.savez_compressed(npz_path, **npz_payload)

    plot_mujoco_validation(npz_path, dirs.ensure_figures(), params=params, export_pdf=args.export_pdf)

    print(f"\nSaved MuJoCo metrics JSON : {json_path}")
    print(f"Saved MuJoCo traces NPZ   : {npz_path}")
    print(f"Saved MuJoCo figure       : {out_dir / 'fig09_mujoco_physics_validation.png'}")
    print(f"Saved MuJoCo vector PDF   : {out_dir / 'fig09_mujoco_physics_validation.pdf'}")


if __name__ == "__main__":
    main()
