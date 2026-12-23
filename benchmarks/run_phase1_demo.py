"""Phase 1 Baseline Benchmark: PID vs LTV-LQR vs Pure-NMPC (Nominal & Perturbed) + MuJoCo check.

Generates (under outputs/<exp_name>/):
1. figures/phase1_baseline_comparison.png  (publication-style 2x2 diagnostic figure)
2. animations/phase1_tracking.gif          (smooth 2D tracking animation with NMPC prediction ribbon)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.output_layout import resolve_experiment_dirs
from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.trajectories import CircleTrajectory, FigureEightTrajectory, disturbance_profile
from sim_core.mujoco_env import MuJoCoDiffDriveEnv
from controllers.baselines import KanayamaPIDController, LTVLQRController, PureNMPCController


def run_rollout(
    controller,
    traj: FigureEightTrajectory,
    mode: str,
    dt: float = 0.05,
    duration: float = 25.0,
    horizon: int = 20,
    params: RobotParams | None = None,
) -> dict:
    params = params or RobotParams()
    controller.reset()
    n_steps = int(round(duration / dt))

    p0 = traj.sample(0.0)
    # Deliberate initial lateral & heading offset to visualize transient convergence
    z = np.array([p0.x, p0.y - 0.35, wrap_angle(p0.theta + 0.30), 0.0, 0.0], dtype=float)

    ts = np.zeros(n_steps)
    states = np.zeros((n_steps, 5))
    refs = np.zeros((n_steps, 3))
    ctrls = np.zeros((n_steps, 2))
    pos_err = np.zeros(n_steps)
    solve_ms = np.zeros(n_steps)
    pred_trajs: list[np.ndarray | None] = []

    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = traj.horizon(t, dt, horizon)
        out = controller.compute(z, ref_poses, ref_ctrls)

        ts[k] = t
        states[k] = z
        refs[k] = ref_poses[0]
        ctrls[k] = out.u
        pos_err[k] = float(np.linalg.norm(z[:2] - ref_poses[0, :2]))
        solve_ms[k] = out.solve_time_ms
        pred_trajs.append(out.pred_traj)

        d = disturbance_profile(t, mode=mode)
        z = rk4_step_perturbed(z, out.u, dt, params, d=d)

    # Metrics (steady-state excludes initial 2.5s transient)
    ss_idx = int(round(2.5 / dt))
    rmse_all = float(np.sqrt(np.mean(pos_err ** 2)))
    rmse_ss = float(np.sqrt(np.mean(pos_err[ss_idx:] ** 2)))
    max_err = float(np.max(pos_err[ss_idx:]))
    tv_u = float(np.mean(np.abs(np.diff(ctrls, axis=0))))

    return {
        "t": ts,
        "states": states,
        "refs": refs,
        "ctrls": ctrls,
        "pos_err": pos_err,
        "solve_ms": solve_ms,
        "pred_trajs": pred_trajs,
        "metrics": {
            "rmse_all": rmse_all,
            "rmse_ss": rmse_ss,
            "max_err_ss": max_err,
            "mean_ms": float(np.mean(solve_ms)),
            "p99_ms": float(np.percentile(solve_ms, 99)),
            "tv_u": tv_u,
        },
    }


def run_mujoco_smoke_benchmark(dt: float = 0.05, duration: float = 12.0) -> dict:
    """Verify full closed-loop MuJoCo physics tracking with LTV-LQR under nominal & slip push."""
    traj = CircleTrajectory(radius=1.3, speed=0.55)
    ctrl = LTVLQRController(dt=dt)
    env = MuJoCoDiffDriveEnv(dt=dt)

    p0 = traj.sample(0.0)
    st = env.reset(p0.x - 0.18, p0.y, p0.theta)
    n_steps = int(round(duration / dt))
    errs_nom = []
    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = traj.horizon(t, dt, 1)
        out = ctrl.compute(st, ref_poses, ref_ctrls)
        st = env.step(out.u)
        errs_nom.append(float(np.linalg.norm(st[:2] - ref_poses[0, :2])))

    # Perturbed MuJoCo run: low-friction slip + 8N lateral push during t in [5, 7.5]s
    st = env.reset(p0.x - 0.18, p0.y, p0.theta)
    errs_pert = []
    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = traj.horizon(t, dt, 1)
        out = ctrl.compute(st, ref_poses, ref_ctrls)
        if 5.0 <= t <= 7.5:
            st = env.step(out.u, ext_force_world=np.array([0.0, 8.0]), floor_friction=0.18, added_payload_kg=1.5)
        else:
            st = env.step(out.u)
        errs_pert.append(float(np.linalg.norm(st[:2] - ref_poses[0, :2])))

    ss_idx = int(round(2.0 / dt))
    return {
        "mujoco_nominal_rmse_m": float(np.sqrt(np.mean(np.square(errs_nom[ss_idx:])))),
        "mujoco_perturbed_rmse_m": float(np.sqrt(np.mean(np.square(errs_pert[ss_idx:])))),
        "mujoco_perturbed_max_m": float(np.max(errs_pert[ss_idx:])),
    }


def plot_comparison(nom_results: dict, pert_results: dict, save_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    colors = {
        "Kanayama-PID": "#E67E22",
        "LTV-LQR": "#2E86C1",
        "Pure-NMPC (CasADi)": "#1E8449",
    }
    styles = {
        "Kanayama-PID": "--",
        "LTV-LQR": "-.",
        "Pure-NMPC (CasADi)": "-",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=220)
    fig.suptitle(
        "Phase 1 Baseline Benchmark: PID vs LTV-LQR vs Pure-NMPC (Nominal & Perturbed Figure-8)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Nominal Trajectory
    ax = axes[0, 0]
    ref_xy = nom_results["Pure-NMPC (CasADi)"]["refs"]
    ax.plot(ref_xy[:, 0], ref_xy[:, 1], "k:", lw=1.6, label="Reference (Figure-8)", zorder=2)
    for name, res in nom_results.items():
        st = res["states"]
        ax.plot(st[:, 0], st[:, 1], styles[name], color=colors[name], lw=1.8, label=name)
    ax.scatter([ref_xy[0, 0]], [ref_xy[0, 1] - 0.35], c="#C0392B", s=45, zorder=5, label="Initial Offset")
    ax.set_title("(a) Nominal Trajectory Tracking (No Disturbance)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-1.45, 1.80)
    ax.legend(loc="upper right", framealpha=0.95)

    # Panel B: Perturbed Trajectory (Drag + Lateral Slip + Yaw Kick)
    ax = axes[0, 1]
    ax.plot(ref_xy[:, 0], ref_xy[:, 1], "k:", lw=1.6, label="Reference (Figure-8)", zorder=2)
    for name, res in pert_results.items():
        st = res["states"]
        ax.plot(st[:, 0], st[:, 1], styles[name], color=colors[name], lw=1.8, label=name)
    ax.set_title("(b) Perturbed Tracking (Drag + Unmatched Lateral Slip + Yaw Kick)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-1.45, 1.80)
    ax.legend(loc="upper right", framealpha=0.95)

    # Panel C: Position Tracking Error Under Disturbance (Motivates Phase 2 ESO!)
    ax = axes[1, 0]
    ax.axvspan(6.0, 13.0, color="#F9E79F", alpha=0.45, label="Longitudinal Drag (d_v = -0.9)")
    ax.axvspan(10.0, 16.0, color="#F5B7B1", alpha=0.40, label="Lateral Slip (d_y = 0.22 m/s)")
    ax.axvspan(17.0, 21.0, color="#D2B4DE", alpha=0.40, label="Yaw Impact (d_w = 1.1)")
    for name, res in pert_results.items():
        ax.plot(res["t"], res["pos_err"], styles[name], color=colors[name], lw=1.8, label=name)
    ax.set_title("(c) Position Error ||e_p(t)|| Under Unknown Disturbances (Motivates Phase 2 ESO)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position Error [m]")
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 0.65)
    ax.legend(loc="upper right", ncol=2, fontsize=7.8, framealpha=0.95)

    # Panel D: Perturbed Steady-State RMSE & Solver Latency Summary Bar
    ax = axes[1, 1]
    names = list(pert_results.keys())
    x_idx = np.arange(len(names))
    nom_rmses = [nom_results[n]["metrics"]["rmse_ss"] * 100.0 for n in names]
    pert_rmses = [pert_results[n]["metrics"]["rmse_ss"] * 100.0 for n in names]
    p99_ms = [pert_results[n]["metrics"]["p99_ms"] for n in names]

    width = 0.32
    b1 = ax.bar(x_idx - width / 2, nom_rmses, width, label="Nominal SS-RMSE [cm]", color="#5DADE2")
    b2 = ax.bar(x_idx + width / 2, pert_rmses, width, label="Perturbed SS-RMSE [cm]", color="#E74C3C")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Steady-State Position RMSE [cm]")
    ax.set_ylim(0, 21.5)
    ax.set_title("(d) Accuracy Degradation & IPOPT Latency (Motivates OSQP)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 3), ha="center", va="bottom", fontsize=8.5)

    ax2 = ax.twinx()
    ax2.plot(x_idx, p99_ms, "ko-", lw=1.8, ms=6, label="P99 Solve Time [ms]")
    ax2.axhline(10.0, color="#8E44AD", ls="--", lw=1.3, label="50Hz Budget (10 ms)")
    ax2.set_ylabel("P99 Solve Time [ms]")
    ax2.set_ylim(0, 14.5)
    ax2.grid(False)
    for xi, ms_val in zip(x_idx, p99_ms):
        ax2.annotate(
            f"{ms_val:.2f} ms",
            (xi, ms_val),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82),
        )

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=7.8, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def save_tracking_gif(pert_results: dict, save_path: Path, stride: int = 4) -> None:
    """Create a crisp 2D animation comparing all three baselines + Pure-NMPC predicted horizon."""
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=120)
    ref_xy = pert_results["Pure-NMPC (CasADi)"]["refs"]
    ts = pert_results["Pure-NMPC (CasADi)"]["t"]

    ax.plot(ref_xy[:, 0], ref_xy[:, 1], "k:", lw=1.5, label="Reference")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.85, 1.85)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    colors = {
        "Kanayama-PID": "#E67E22",
        "LTV-LQR": "#2E86C1",
        "Pure-NMPC (CasADi)": "#1E8449",
    }
    trails = {}
    dots = {}
    for name, col in colors.items():
        (trails[name],) = ax.plot([], [], lw=1.8, color=col, alpha=0.85, label=name)
        (dots[name],) = ax.plot([], [], "o", color=col, ms=7)
    (nmpc_horizon_line,) = ax.plot([], [], "-", color="#2ECC71", lw=2.6, alpha=0.9, label="NMPC Pred Horizon")
    (ref_dot,) = ax.plot([], [], "kx", ms=8, mew=2.0, label="Ref Target")
    title_txt = ax.set_title("")
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    frame_indices = list(range(0, len(ts), stride))

    def update(frame_idx: int):
        t = ts[frame_idx]
        d = disturbance_profile(t, "perturbed")
        dist_str = "Nominal" if np.allclose(d, 0.0) else f"Disturbed d=[{d[0]:.1f}, {d[1]:.1f}, {d[2]:.2f}]"
        title_txt.set_text(f"Phase 1 Perturbed Tracking | t = {t:5.2f} s | {dist_str}")

        ref_dot.set_data([ref_xy[frame_idx, 0]], [ref_xy[frame_idx, 1]])
        for name, res in pert_results.items():
            st = res["states"]
            trails[name].set_data(st[: frame_idx + 1, 0], st[: frame_idx + 1, 1])
            dots[name].set_data([st[frame_idx, 0]], [st[frame_idx, 1]])

        pred = pert_results["Pure-NMPC (CasADi)"]["pred_trajs"][frame_idx]
        if pred is not None:
            nmpc_horizon_line.set_data(pred[:, 0], pred[:, 1])
        return list(trails.values()) + list(dots.values()) + [nmpc_horizon_line, ref_dot, title_txt]

    anim = FuncAnimation(fig, update, frames=frame_indices, interval=80, blit=False)
    anim.save(save_path, writer=PillowWriter(fps=12))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 baseline comparison benchmark.")
    parser.add_argument("--exp-name", type=str, default="phase1_baselines", help="Experiment subfolder under outputs/.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional explicit experiment directory override.")
    args = parser.parse_args()
    dirs = resolve_experiment_dirs(args.exp_name, out_dir=args.out_dir)

    dt = 0.05
    horizon = 20
    params = RobotParams()
    traj = FigureEightTrajectory(amp_x=2.0, amp_y=1.2, period=25.0)

    controllers = {
        "Kanayama-PID": KanayamaPIDController(dt=dt, params=params),
        "LTV-LQR": LTVLQRController(dt=dt, params=params),
        "Pure-NMPC (CasADi)": PureNMPCController(dt=dt, horizon=horizon, params=params),
    }

    nom_results = {}
    pert_results = {}
    for name, ctrl in controllers.items():
        nom_results[name] = run_rollout(ctrl, traj, mode="nominal", dt=dt, horizon=horizon, params=params)
        pert_results[name] = run_rollout(ctrl, traj, mode="perturbed", dt=dt, horizon=horizon, params=params)

    print("\n================ Phase 1 Baseline Summary (Figure-8, dt=0.05s) ================")
    header = f"{'Controller':<20} | {'Nom SS-RMSE':>11} | {'Pert SS-RMSE':>12} | {'Pert MaxErr':>11} | {'Mean ms':>8} | {'P99 ms':>8}"
    print(header)
    print("-" * len(header))
    for name in controllers:
        mn = nom_results[name]["metrics"]
        mp = pert_results[name]["metrics"]
        print(
            f"{name:<20} | {mn['rmse_ss']*100:>8.2f} cm | {mp['rmse_ss']*100:>9.2f} cm | "
            f"{mp['max_err_ss']*100:>8.2f} cm | {mp['mean_ms']:>6.2f}ms | {mp['p99_ms']:>6.2f}ms"
        )

    mj_stats = run_mujoco_smoke_benchmark(dt=dt)
    print("\n================ MuJoCo High-Fidelity Physics Verification ================")
    print(f"LTV-LQR Nominal Circle SS-RMSE   : {mj_stats['mujoco_nominal_rmse_m']*100:.2f} cm")
    print(f"LTV-LQR Slip+Push+Load SS-RMSE   : {mj_stats['mujoco_perturbed_rmse_m']*100:.2f} cm")
    print(f"LTV-LQR Slip+Push+Load Max Error : {mj_stats['mujoco_perturbed_max_m']*100:.2f} cm")

    fig_path = dirs.ensure_figures() / "phase1_baseline_comparison.png"
    gif_path = dirs.ensure_animations() / "phase1_tracking.gif"
    plot_comparison(nom_results, pert_results, fig_path)
    save_tracking_gif(pert_results, gif_path)
    print(f"\nSaved diagnostic figure : {fig_path}")
    print(f"Saved tracking animation: {gif_path}")


if __name__ == "__main__":
    main()
