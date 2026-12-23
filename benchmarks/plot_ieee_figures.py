"""Generate 10 Publication-Grade IEEE Style Figures + Dynamic Obstacle Avoidance Animation.

Reads generated Phase 2 benchmark artifacts from outputs/<exp_name>/ (default phase2_frozen):
  - tables/ablation_trials.csv
  - tables/ablation_summary.csv
  - tables/eso_bandwidth_pareto.csv
  - data/solver_profile.npz
  - data/canonical_traces.npz
  - data/phase2_mujoco_traces.npz

Produces 300 DPI .png figures (add --export-pdf later when vector PDFs are needed) in figures/:
  - fig01_s1_disturbed_tracking
  - fig02_eso_disturbance_estimation
  - fig03_s2_slip_corridor_feasibility
  - fig04_s3_dynamic_avoidance_snapshots
  - fig05_cbf_safety_evolution
  - fig06_monte_carlo_ablation_overview
  - fig07_eso_bandwidth_pareto
  - fig08_solver_latency_boxplot
  - fig09_mujoco_physics_validation (regenerated if phase2_mujoco_traces.npz exists)
  - fig10_casadi_vs_osqp_equivalence
And 2D animated showcase in animations/:
  - phase2_dynamic_avoidance.gif
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle as MplCircle

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.output_layout import find_artifact, resolve_experiment_dirs
from sim_core.robot_model import RobotParams


# Colorblind-friendly Okabe-Ito publication palette
ABLATION_ORDER = [
    ("PID+APF", "pid_apf"),
    ("LTV-LQR", "ltv_lqr"),
    ("Pure-NMPC", "pure_nmpc"),
    ("ESO-NMPC", "eso_nmpc"),
    ("ESO-CBF-MPC (No Filter)", "eso_cbf_mpc_nofilt"),
    ("ESO-CBF-MPC (OSQP)", "eso_cbf_mpc_osqp"),
]

PALETTE = {
    "PID+APF": "#E69F00",
    "LTV-LQR": "#56B4E9",
    "Pure-NMPC": "#D55E00",
    "ESO-NMPC": "#CC79A7",
    "ESO-CBF-MPC (No Filter)": "#7F8C8D",
    "ESO-CBF-NMPC (CasADi)": "#009E73",
    "ESO-CBF-MPC (OSQP)": "#0072B2",
}

LINESTYLES = {
    "PID+APF": "--",
    "LTV-LQR": ":",
    "Pure-NMPC": "-.",
    "ESO-NMPC": (0, (4, 2)),
    "ESO-CBF-MPC (No Filter)": (0, (3, 1, 1, 1)),
    "ESO-CBF-NMPC (CasADi)": "--",
    "ESO-CBF-MPC (OSQP)": "-",
}

SHORT_LABELS = {
    "PID+APF": "PID+APF",
    "LTV-LQR": "LTV-LQR",
    "Pure-NMPC": "Pure-\nNMPC",
    "ESO-NMPC": "ESO-\nNMPC",
    "ESO-CBF-MPC (No Filter)": "ESO-CBF\n(NoFilt)",
    "ESO-CBF-MPC (OSQP)": "ESO-CBF\n(OSQP)",
}

SCENARIO_SHORT = {
    "S1_disturbed_tracking": "S1: Disturbed\nTracking",
    "S2_slip_corridor": "S2: Slip\nCorridor",
    "S3_dynamic_crossing": "S3: Dynamic\nCrossing",
    "S4_extreme_stress": "S4: Extreme\nStress",
}


def configure_ieee_style() -> None:
    """Apply crisp IEEE publication aesthetics across all figures."""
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
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


_EXPORT_PDF = False


def save_dual(fig: plt.Figure, out_dir: Path, stem: str, export_pdf: bool | None = None) -> None:
    """Save figure as 300 DPI PNG (and optionally vector PDF when requested)."""
    do_pdf = _EXPORT_PDF if export_pdf is None else export_pdf
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300)
    if do_pdf:
        pdf_path = out_dir / f"{stem}.pdf"
        fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  [OK] {stem}.png" + (" + .pdf" if do_pdf else ""))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float_or_nan(val: str) -> float:
    return float("nan") if (val is None or val.strip() == "") else float(val)


def _active_spans(ts: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Find contiguous [t_start, t_end] intervals where boolean mask is True."""
    spans: list[tuple[float, float]] = []
    in_span = False
    start = 0.0
    for i, flag in enumerate(mask):
        if flag and not in_span:
            start = float(ts[i])
            in_span = True
        elif not flag and in_span:
            spans.append((start, float(ts[i - 1])))
            in_span = False
    if in_span:
        spans.append((start, float(ts[-1])))
    return spans


# =============================================================================
# Figure 01: S1 Disturbed Tracking (2x2)
# =============================================================================
def plot_fig01_s1_disturbed_tracking(
    traces: np.lib.npyio.NpzFile,
    summary_rows: list[dict[str, str]] | None,
    out_dir: Path,
) -> None:
    sid = "S1_disturbed_tracking"
    ts = traces[f"{sid}__t"]
    refs = traces[f"{sid}__refs"]
    d_true = traces[f"{sid}__d_true"]
    dt = float(traces["dt"])
    ss_idx = int(round(2.5 / dt))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=300)
    fig.suptitle(
        "Scenario S1: Disturbed Figure-8 Trajectory Tracking (Matched Drag/Yaw + Unmatched Lateral Slip)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # (a) 2D Trajectory Comparison
    ax = axes[0, 0]
    ax.plot(refs[:, 0], refs[:, 1], "k:", lw=1.4, label="Reference (Figure-8)", zorder=1)
    for name, slug in ABLATION_ORDER:
        st = traces[f"{sid}__{slug}__states"]
        lw = 2.2 if name == "ESO-CBF-MPC (OSQP)" else 1.45
        zord = 6 if name == "ESO-CBF-MPC (OSQP)" else 3
        ax.plot(st[:, 0], st[:, 1], linestyle=LINESTYLES[name], color=PALETTE[name], lw=lw, label=name, zorder=zord)
    st0 = traces[f"{sid}__eso_cbf_mpc_osqp__states"][0]
    ax.scatter([st0[0]], [st0[1]], c="#C0392B", s=45, zorder=7, label="Initial Offset")
    ax.set_title("(a) Closed-Loop 2D Trajectory Comparison")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-1.60, 1.85)
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.92)

    # (b) Position Error Time Series with Disturbance Shading
    ax = axes[0, 1]
    for idx_s, (a, b) in enumerate(_active_spans(ts, np.abs(d_true[:, 0]) > 1e-4)):
        ax.axvspan(a, b, color="#F9E79F", alpha=0.42, label="Longitudinal Drag $d_v$" if idx_s == 0 else None)
    for idx_s, (a, b) in enumerate(_active_spans(ts, np.abs(d_true[:, 2]) > 1e-4)):
        ax.axvspan(a, b, color="#F5B7B1", alpha=0.38, label="Lateral Slip $d_y$" if idx_s == 0 else None)
    for idx_s, (a, b) in enumerate(_active_spans(ts, np.abs(d_true[:, 1]) > 1e-4)):
        ax.axvspan(a, b, color="#D2B4DE", alpha=0.38, label="Yaw Kick $d_\\omega$" if idx_s == 0 else None)

    max_err_cm = 0.0
    for name, slug in ABLATION_ORDER:
        err_cm = traces[f"{sid}__{slug}__pos_err"] * 100.0
        max_err_cm = max(max_err_cm, float(np.max(err_cm)))
        lw = 2.2 if name == "ESO-CBF-MPC (OSQP)" else 1.45
        zord = 6 if name == "ESO-CBF-MPC (OSQP)" else 3
        ax.plot(ts, err_cm, linestyle=LINESTYLES[name], color=PALETTE[name], lw=lw, label=name, zorder=zord)
    ax.set_title("(b) Position Tracking Error $\\|e_p(t)\\|$ Under Unknown Disturbances")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position Error [cm]")
    ax.set_xlim(0.0, float(ts[-1]))
    ax.set_ylim(0.0, max(35.0, min(max_err_cm * 1.18, 85.0)))
    ax.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)

    # (c) Control Smoothness (Linear & Angular Velocity Commands)
    ax = axes[1, 0]
    params = RobotParams()
    selected = [("PID+APF", "pid_apf"), ("Pure-NMPC", "pure_nmpc"), ("ESO-CBF-MPC (OSQP)", "eso_cbf_mpc_osqp")]
    for name, slug in selected:
        u = traces[f"{sid}__{slug}__ctrls"]
        lw = 2.0 if name == "ESO-CBF-MPC (OSQP)" else 1.35
        ax.plot(ts, u[:, 0], linestyle=LINESTYLES[name], color=PALETTE[name], lw=lw, label=f"{name} ($v_{{cmd}}$)")
    ax.axhline(params.v_max, color="#7F8C8D", ls=":", lw=1.0, label="$v_{\\max}$ limit")
    ax.set_title("(c) Velocity Command Smoothness ($v_{\\mathrm{cmd}}$ & $\\omega_{\\mathrm{cmd}}$)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Linear Command $v_{\\mathrm{cmd}}$ [m/s]")
    ax.set_xlim(0.0, float(ts[-1]))
    ax.set_ylim(-0.25, 1.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    u_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__ctrls"]
    u_pure = traces[f"{sid}__pure_nmpc__ctrls"]
    ax2.plot(ts, u_osqp[:, 1], color="#009E73", lw=1.4, alpha=0.80, label="ESO-CBF ($\\omega_{cmd}$)")
    ax2.plot(ts, u_pure[:, 1], color="#D55E00", ls=":", lw=1.1, alpha=0.65, label="Pure-NMPC ($\\omega_{cmd}$)")
    ax2.set_ylabel("Yaw Command $\\omega_{\\mathrm{cmd}}$ [rad/s]", color="#009E73")
    ax2.tick_params(axis="y", labelcolor="#009E73")
    ax2.set_ylim(-2.4, 2.4)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", ncol=2, fontsize=7.0, framealpha=0.92)

    # (d) Steady-State RMSE Bar with % Reduction Callout
    ax = axes[1, 1]
    means = []
    stds = []
    source_tag = "Canonical"
    summary_map = {}
    if summary_rows:
        for r in summary_rows:
            if r["scenario"] == sid:
                summary_map[r["controller"]] = (
                    float(r["rmse_ss_cm_mean"]),
                    float(r["rmse_ss_cm_std"]),
                    int(r["n_trials"]),
                )
    for name, slug in ABLATION_ORDER:
        if name in summary_map:
            m_val, s_val, n_t = summary_map[name]
            means.append(m_val)
            stds.append(s_val)
            source_tag = f"{n_t}-Trial MC Mean ± Std"
        else:
            err_cm = traces[f"{sid}__{slug}__pos_err"] * 100.0
            means.append(float(np.sqrt(np.mean(err_cm[ss_idx:] ** 2))))
            stds.append(0.0)

    x_idx = np.arange(len(ABLATION_ORDER))
    bar_colors = [PALETTE[name] for name, _ in ABLATION_ORDER]
    bars = ax.bar(
        x_idx,
        means,
        yerr=stds if any(s > 0 for s in stds) else None,
        capsize=4,
        color=bar_colors,
        edgecolor="#2C3E50",
        linewidth=0.8,
        width=0.58,
        error_kw={"elinewidth": 1.2, "ecolor": "#2C3E50"},
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([SHORT_LABELS[name] for name, _ in ABLATION_ORDER])
    ax.set_ylabel("Steady-State Position RMSE [cm]")
    ymax = max(means) + (max(stds) if stds else 0.0)
    ax.set_ylim(0.0, ymax * 1.44)
    ax.set_title(f"(d) S1 Steady-State RMSE ({source_tag})")

    for bar, m_val, s_val in zip(bars, means, stds):
        y_top = m_val + s_val
        ax.annotate(
            f"{m_val:.1f}",
            (bar.get_x() + bar.get_width() / 2.0, y_top),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Callout arrow comparing Pure-NMPC (idx 2) vs ESO-CBF-MPC (last idx)
    idx_pure = 2
    idx_osqp = len(ABLATION_ORDER) - 1
    pure_rmse = means[idx_pure]
    osqp_rmse = means[idx_osqp]
    if pure_rmse > 1e-6:
        red_pct = (1.0 - osqp_rmse / pure_rmse) * 100.0
        y_arrow = max(pure_rmse + stds[idx_pure], osqp_rmse + stds[idx_osqp]) + ymax * 0.14
        ax.annotate(
            "",
            xy=(idx_osqp, osqp_rmse + stds[idx_osqp] + ymax * 0.04),
            xytext=(idx_pure, pure_rmse + stds[idx_pure] + ymax * 0.04),
            arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.8, connectionstyle="arc3,rad=-0.22"),
        )
        ax.text(
            0.5 * (idx_pure + idx_osqp),
            y_arrow,
            f"-{red_pct:.1f}% RMSE\nvs Pure-NMPC",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0072B2",
            bbox=dict(boxstyle="round,pad=0.28", fc="#EBF5FB", ec="#0072B2", lw=0.9),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_dual(fig, out_dir, "fig01_s1_disturbed_tracking")


# =============================================================================
# Figure 02: ESO Disturbance Estimation & Adaptive Margin
# =============================================================================
def plot_fig02_eso_disturbance_estimation(traces: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    sid = "S1_disturbed_tracking"
    slug = "eso_cbf_mpc_osqp"
    ts = traces[f"{sid}__t"]
    d_true = traces[f"{sid}__d_true"]
    d_hat = traces[f"{sid}__{slug}__d_hat"]
    margin_cm = traces[f"{sid}__{slug}__safety_margin"] * 100.0
    innov = traces[f"{sid}__{slug}__innov_norm"]
    dt = float(traces["dt"])
    w_idx = int(round(1.0 / dt))

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(10.5, 9.2),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.0, 0.85]},
    )
    fig.suptitle(
        "Discrete Model-Assisted LESO: Matched & Unmatched Disturbance Estimation + Adaptive Robust D-CBF Margin",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
    )

    channels = [
        (0, "(a) Matched Longitudinal Acceleration Disturbance $d_v(t)$", "$d_v$ [m/s$^2$]", "#0072B2"),
        (1, "(b) Matched Yaw Angular Acceleration Disturbance $d_\\omega(t)$", "$d_\\omega$ [rad/s$^2$]", "#CC79A7"),
        (2, "(c) Unmatched Body-Frame Lateral Slip Velocity $d_y(t)$", "$d_y$ [m/s]", "#009E73"),
    ]

    for row_i, (ch, title, ylabel, col) in enumerate(channels):
        ax = axes[row_i]
        err = d_true[:, ch] - d_hat[:, ch]
        rmse = float(np.sqrt(np.mean(err[w_idx:] ** 2)))
        ax.plot(ts, d_true[:, ch], color="#1C2833", ls="--", lw=1.7, label="True Disturbance")
        ax.plot(ts, d_hat[:, ch], color=col, lw=1.9, label="Discrete LESO Estimate")
        ax.fill_between(ts, d_true[:, ch], d_hat[:, ch], color=col, alpha=0.16, label=f"Estimation Error (RMSE={rmse:.3f})")
        ax.set_title(title, loc="left", fontsize=9.8)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", ncol=3, fontsize=7.8, framealpha=0.92)

    # Row 4: Innovation norm & Adaptive Robust D-CBF safety margin
    ax = axes[3]
    ax.plot(ts, innov, color="#E69F00", lw=1.5, alpha=0.85, label="ESO Innovation Envelope $\\|\\tilde{e}_d(t)\\|$")
    ax.set_title("(d) Fast-Attack / Slow-Decay Adaptive Robust D-CBF Safety Margin $\\delta_{\\mathrm{margin}}(t)$", loc="left", fontsize=9.8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Innovation Norm", color="#B77700")
    ax.tick_params(axis="y", labelcolor="#B77700")
    ax.set_xlim(0.0, float(ts[-1]))
    ax.set_ylim(bottom=0.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(ts, margin_cm, color="#C0392B", lw=2.0, label="Adaptive Margin $\\delta_{\\mathrm{margin}}(t)$ [cm]")
    ax2.fill_between(ts, float(np.min(margin_cm)), margin_cm, color="#C0392B", alpha=0.14)
    ax2.set_ylabel("$\\delta_{\\mathrm{margin}}$ [cm]", color="#C0392B")
    ax2.tick_params(axis="y", labelcolor="#C0392B")
    ax2.set_ylim(max(0.0, float(np.min(margin_cm)) - 1.5), float(np.max(margin_cm)) + 2.5)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=7.8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_dual(fig, out_dir, "fig02_eso_disturbance_estimation")


# =============================================================================
# Figure 03: S2 Slip Corridor Feasibility & Slack
# =============================================================================
def plot_fig03_s2_slip_corridor_feasibility(
    traces: np.lib.npyio.NpzFile,
    summary_rows: list[dict[str, str]] | None,
    out_dir: Path,
) -> None:
    sid = "S2_slip_corridor"
    ts = traces[f"{sid}__t"]
    refs = traces[f"{sid}__refs"]
    obs_traj = traces[f"{sid}__obs_traj"]
    r_rob = float(traces["body_radius"])

    fig = plt.figure(figsize=(13.2, 7.6), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.25, 1.0], hspace=0.34, wspace=0.25)
    fig.suptitle(
        "Scenario S2: Tight Slip Corridor — Hard-Constraint Infeasibility vs Soft Robust D-CBF",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # (a) Left: 2D Corridor Map
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.plot(refs[:, 0], refs[:, 1], "k:", lw=1.4, label="Reference", zorder=1)
    for j in range(obs_traj.shape[1]):
        ox, oy, ro = obs_traj[0, j]
        lbl_o = "Static Obstacle" if j == 0 else None
        lbl_r = "Collision Boundary ($r_{\\mathrm{obs}}+r_{\\mathrm{rob}}$)" if j == 0 else None
        ax_map.add_patch(MplCircle((ox, oy), ro, facecolor="#7F8C8D", edgecolor="#2C3E50", lw=1.2, alpha=0.85, zorder=3, label=lbl_o))
        ax_map.add_patch(MplCircle((ox, oy), ro + r_rob, facecolor="none", edgecolor="#C0392B", ls=":", lw=1.0, alpha=0.75, zorder=3, label=lbl_r))

    plot_ctrls = [
        ("PID+APF", "pid_apf"),
        ("Pure-NMPC", "pure_nmpc"),
        ("ESO-NMPC", "eso_nmpc"),
        ("ESO-CBF-MPC (OSQP)", "eso_cbf_mpc_osqp"),
    ]
    infeas_labeled = False
    for name, slug in plot_ctrls:
        st = traces[f"{sid}__{slug}__states"]
        feas = traces[f"{sid}__{slug}__feasible"]
        lw = 2.3 if name == "ESO-CBF-MPC (OSQP)" else 1.45
        zord = 6 if name == "ESO-CBF-MPC (OSQP)" else 4
        ax_map.plot(st[:, 0], st[:, 1], linestyle=LINESTYLES[name], color=PALETTE[name], lw=lw, label=name, zorder=zord)
        bad_idx = np.where(~feas)[0]
        if len(bad_idx) > 0:
            step_sub = bad_idx[:: max(1, len(bad_idx) // 15)]
            ax_map.scatter(
                st[step_sub, 0],
                st[step_sub, 1],
                marker="x",
                s=36,
                c="#C0392B",
                linewidths=1.5,
                zorder=8,
                label="Hard-NMPC Infeasible Event" if not infeas_labeled else None,
            )
            infeas_labeled = True

    ax_map.set_title("(a) Tight Gate Corridor Trajectories Under Lateral Slip")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlim(-2.60, 2.60)
    ax_map.set_ylim(-1.85, 1.95)
    ax_map.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # (b) Top-Right: Feasibility Rate Comparison
    ax_feas = fig.add_subplot(gs[0, 1])
    feas_vals = []
    source_tag = "Canonical"
    smap = {}
    if summary_rows:
        for r in summary_rows:
            if r["scenario"] == sid:
                smap[r["controller"]] = (float(r["feasible_rate_pct_mean"]), int(r["n_trials"]))
    for name, slug in ABLATION_ORDER:
        if name in smap:
            feas_vals.append(smap[name][0])
            source_tag = f"{smap[name][1]}-Trial MC"
        else:
            feas_vals.append(float(100.0 * np.mean(traces[f"{sid}__{slug}__feasible"])))

    x_idx = np.arange(len(ABLATION_ORDER))
    bars = ax_feas.bar(
        x_idx,
        feas_vals,
        color=[PALETTE[n] for n, _ in ABLATION_ORDER],
        edgecolor="#2C3E50",
        lw=0.8,
        width=0.56,
    )
    min_f = min(feas_vals)
    ax_feas.set_ylim(max(0.0, min(85.0, min_f - 8.0)), 105.5)
    ax_feas.axhline(100.0, color="#27AE60", ls="--", lw=1.0, alpha=0.8)
    ax_feas.set_xticks(x_idx)
    ax_feas.set_xticklabels([SHORT_LABELS[n] for n, _ in ABLATION_ORDER])
    ax_feas.set_ylabel("Solver Feasibility [%]")
    ax_feas.set_title(f"(b) Online Solver Feasibility Rate ({source_tag})")
    for bar, fv in zip(bars, feas_vals):
        ax_feas.annotate(
            f"{fv:.1f}%",
            (bar.get_x() + bar.get_width() / 2.0, fv),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    # (c) Bottom-Right: Clearance h(t) vs Soft D-CBF Slack s(t)
    ax_sl = fig.add_subplot(gs[1, 1])
    h_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__min_clear"]
    h_eso = traces[f"{sid}__eso_nmpc__min_clear"]
    h_pure = traces[f"{sid}__pure_nmpc__min_clear"]
    slack_cm = traces[f"{sid}__eso_cbf_mpc_osqp__max_slack"] * 100.0

    ax_sl.axhline(0.0, color="#C0392B", ls="--", lw=1.3, label="Collision Boundary ($h=0$)")
    ax_sl.axhspan(-0.35, 0.0, color="#E74C3C", alpha=0.10)
    ax_sl.plot(ts, np.clip(h_pure, -0.30, 1.2), linestyle=LINESTYLES["Pure-NMPC"], color=PALETTE["Pure-NMPC"], lw=1.3, label="Pure-NMPC $h(t)$")
    ax_sl.plot(ts, np.clip(h_eso, -0.30, 1.2), linestyle=LINESTYLES["ESO-NMPC"], color=PALETTE["ESO-NMPC"], lw=1.4, label="ESO-NMPC $h(t)$")
    ax_sl.plot(ts, np.clip(h_osqp, -0.30, 1.2), color=PALETTE["ESO-CBF-MPC (OSQP)"], lw=2.0, label="ESO-CBF (OSQP) $h(t)$")
    ax_sl.set_title("(c) Surface Clearance $h(t)$ & Soft D-CBF Slack $s_{\\max}(t)$")
    ax_sl.set_xlabel("Time [s]")
    ax_sl.set_ylabel("Min Clearance $h(t)$ [m]")
    ax_sl.set_xlim(0.0, float(ts[-1]))
    ax_sl.set_ylim(-0.22, 1.15)

    ax_r = ax_sl.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ax_r.fill_between(ts, 0.0, slack_cm, color="#009E73", alpha=0.35, label="Soft Slack $s_{\\max}(t)$ [cm]")
    ax_r.plot(ts, slack_cm, color="#009E73", lw=1.2)
    ax_r.set_ylabel("Slack $s_{\\max}(t)$ [cm]", color="#009E73")
    ax_r.tick_params(axis="y", labelcolor="#009E73")
    ax_r.set_ylim(0.0, max(5.0, float(np.max(slack_cm)) * 1.45))

    l1, lb1 = ax_sl.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax_sl.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=7.0, framealpha=0.92)

    fig.subplots_adjust(top=0.91, bottom=0.08, left=0.06, right=0.94)
    save_dual(fig, out_dir, "fig03_s2_slip_corridor_feasibility")


# =============================================================================
# Figure 04: S3 Dynamic Avoidance Snapshots (2x2 Zoomed Encounters)
# =============================================================================
def plot_fig04_s3_dynamic_avoidance_snapshots(traces: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    sid = "S3_dynamic_crossing"
    ts = traces[f"{sid}__t"]
    refs = traces[f"{sid}__refs"]
    obs_traj = traces[f"{sid}__obs_traj"]
    obs_vel = traces[f"{sid}__obs_vel"]
    r_rob = float(traces["body_radius"])

    st_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__states"]
    st_pure = traces[f"{sid}__pure_nmpc__states"]
    pred_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__pred_xy"]
    margin_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__safety_margin"]
    d_hat_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__d_hat"]
    h_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__min_clear"]
    h_pure = traces[f"{sid}__pure_nmpc__min_clear"]

    n_obs = obs_traj.shape[1]
    # Pick 4 key encounter frames (just prior to closest approach of each moving obstacle)
    snap_indices: list[tuple[int, int]] = []
    for j in range(min(4, n_obs)):
        dists = np.linalg.norm(st_osqp[:, :2] - obs_traj[:, j, :2], axis=1)
        k_cpa = int(np.argmin(dists))
        k_show = max(8, k_cpa - 4)
        snap_indices.append((j, k_show))

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.4), dpi=300)
    fig.suptitle(
        "Scenario S3: Multi-Dynamic Obstacle Crossing Snapshots (Predicted Horizon Ribbon + Robust D-CBF Ring)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    for idx_p, (j_focus, k) in enumerate(snap_indices):
        ax = axes[idx_p // 2, idx_p % 2]
        t_cur = float(ts[k])
        p_osqp = st_osqp[k, :2]
        th_osqp = float(st_osqp[k, 2])
        p_pure = st_pure[k, :2]
        th_pure = float(st_pure[k, 2])

        # Center zoom window between robot and focus obstacle
        o_focus = obs_traj[k, j_focus, :2]
        cx = 0.55 * p_osqp[0] + 0.45 * o_focus[0]
        cy = 0.55 * p_osqp[1] + 0.45 * o_focus[1]
        half_w = 1.25

        ax.plot(refs[:, 0], refs[:, 1], "k:", lw=1.3, label="Reference" if idx_p == 0 else None, zorder=1)

        # Past trails (last 2.5 s)
        k_trail = max(0, k - 50)
        ax.plot(
            st_pure[k_trail : k + 1, 0],
            st_pure[k_trail : k + 1, 1],
            linestyle=LINESTYLES["Pure-NMPC"],
            color=PALETTE["Pure-NMPC"],
            lw=1.6,
            alpha=0.85,
            label="Pure-NMPC" if idx_p == 0 else None,
            zorder=3,
        )
        ax.plot(
            st_osqp[k_trail : k + 1, 0],
            st_osqp[k_trail : k + 1, 1],
            color=PALETTE["ESO-CBF-MPC (OSQP)"],
            lw=2.2,
            label="ESO-CBF-MPC (OSQP)" if idx_p == 0 else None,
            zorder=5,
        )

        # OSQP predicted horizon ribbon
        ribbon = pred_osqp[k]
        ax.plot(
            ribbon[:, 0],
            ribbon[:, 1],
            "-o",
            color="#009E73",
            lw=2.3,
            ms=2.8,
            alpha=0.92,
            label="OSQP Pred Horizon" if idx_p == 0 else None,
            zorder=6,
        )

        # Draw dynamic obstacles + safety rings + velocity arrows
        for j in range(n_obs):
            ox, oy, ro = obs_traj[k, j]
            vx, vy = obs_vel[k, j]
            k_o0 = max(0, k - 35)
            ax.plot(obs_traj[k_o0 : k + 1, j, 0], obs_traj[k_o0 : k + 1, j, 1], color="#7F8C8D", ls="--", lw=1.0, alpha=0.65, zorder=2)
            ax.add_patch(
                MplCircle(
                    (ox, oy),
                    ro,
                    facecolor="#95A5A6",
                    edgecolor="#2C3E50",
                    lw=1.3,
                    alpha=0.85,
                    zorder=4,
                    label="Dynamic Obstacle" if (idx_p == 0 and j == j_focus) else None,
                )
            )
            ax.add_patch(
                MplCircle(
                    (ox, oy),
                    ro + r_rob + float(margin_osqp[k]),
                    facecolor="none",
                    edgecolor="#C0392B",
                    ls="--",
                    lw=1.1,
                    alpha=0.75,
                    zorder=4,
                    label="Robust D-CBF Ring" if (idx_p == 0 and j == j_focus) else None,
                )
            )
            ax.annotate(
                "",
                xy=(ox + 1.1 * vx, oy + 1.1 * vy),
                xytext=(ox, oy),
                arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=1.5),
                zorder=7,
            )

        # Robot physical disks & heading arrows
        ax.add_patch(MplCircle(p_pure, r_rob, facecolor=PALETTE["Pure-NMPC"], edgecolor="#7B241C", lw=1.1, alpha=0.50, zorder=5))
        ax.annotate(
            "",
            xy=(p_pure[0] + 0.24 * np.cos(th_pure), p_pure[1] + 0.24 * np.sin(th_pure)),
            xytext=tuple(p_pure),
            arrowprops=dict(arrowstyle="->", color="#7B241C", lw=1.2),
            zorder=6,
        )
        ax.add_patch(MplCircle(p_osqp, r_rob, facecolor=PALETTE["ESO-CBF-MPC (OSQP)"], edgecolor="#154360", lw=1.3, alpha=0.88, zorder=7))
        ax.annotate(
            "",
            xy=(p_osqp[0] + 0.26 * np.cos(th_osqp), p_osqp[1] + 0.26 * np.sin(th_osqp)),
            xytext=tuple(p_osqp),
            arrowprops=dict(arrowstyle="->", color="white", lw=1.4),
            zorder=8,
        )

        info = (
            f"$t = {t_cur:.2f}$ s\n"
            f"$h_{{\\mathrm{{OSQP}}}} = {h_osqp[k]*100:.1f}$ cm\n"
            f"$h_{{\\mathrm{{Pure}}}} = {h_pure[k]*100:.1f}$ cm\n"
            f"$\\hat{{d}}_y = {d_hat_osqp[k, 2]:+.2f}$ m/s"
        )
        ax.text(
            0.03,
            0.97,
            info,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#BDC3C7", alpha=0.92),
            zorder=9,
        )

        ax.set_title(f"{panel_tags[idx_p]} Encounter {j_focus + 1} ($t = {t_cur:.2f}$ s)")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(cy - half_w * 0.85, cy + half_w * 0.85)
        if idx_p == 0:
            ax.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_dual(fig, out_dir, "fig04_s3_dynamic_avoidance_snapshots")


# =============================================================================
# Figure 05: CBF Safety Clearance Evolution & Slack Activation (S3 & S4)
# =============================================================================
def plot_fig05_cbf_safety_evolution(traces: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.0, 8.0),
        dpi=300,
        sharex="col",
        gridspec_kw={"height_ratios": [1.35, 0.85]},
    )
    fig.suptitle(
        "Discrete-Time CBF Safety Evolution: Minimum Obstacle Surface Clearance $h(t)$ & Adaptive Margin / Slack",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    scens = [
        ("S3_dynamic_crossing", "(a) S3 Dynamic Crossing: Clearance $h(t)$", "(c) S3 Adaptive Margin & Soft Slack"),
        ("S4_extreme_stress", "(b) S4 Extreme Stress: Clearance $h(t)$", "(d) S4 Adaptive Margin & Soft Slack"),
    ]

    for col_i, (sid, top_title, bot_title) in enumerate(scens):
        ts = traces[f"{sid}__t"]

        # Top row: h(t) across all 5 ablation controllers
        ax = axes[0, col_i]
        ax.axhline(0.0, color="#C0392B", ls="--", lw=1.4, label="Collision Boundary ($h=0$)", zorder=2)
        ax.axhspan(-0.35, 0.0, color="#E74C3C", alpha=0.11, zorder=1)
        for name, slug in ABLATION_ORDER:
            h_ts = traces[f"{sid}__{slug}__min_clear"]
            h_min = float(np.nanmin(h_ts))
            lw = 2.2 if name == "ESO-CBF-MPC (OSQP)" else 1.4
            zord = 6 if name == "ESO-CBF-MPC (OSQP)" else 3
            ax.plot(
                ts,
                np.clip(h_ts, -0.32, 1.35),
                linestyle=LINESTYLES[name],
                color=PALETTE[name],
                lw=lw,
                label=f"{name} (min={h_min*100:.1f} cm)",
                zorder=zord,
            )
        ax.set_title(top_title)
        ax.set_ylabel("Min Surface Clearance $h(t)$ [m]")
        ax.set_xlim(0.0, float(ts[-1]))
        ax.set_ylim(-0.26, 1.25)
        ax.legend(loc="upper right", fontsize=7.3, framealpha=0.93)

        # Bottom row: adaptive margin delta(t) & slack s_max(t)
        ax_b = axes[1, col_i]
        margin_cm = traces[f"{sid}__eso_cbf_mpc_osqp__safety_margin"] * 100.0
        slack_cm = traces[f"{sid}__eso_cbf_mpc_osqp__max_slack"] * 100.0
        ax_b.plot(ts, margin_cm, color="#0072B2", lw=1.9, label="Adaptive Margin $\\delta_{\\mathrm{margin}}(t)$ [cm]")
        ax_b.fill_between(ts, float(np.min(margin_cm)), margin_cm, color="#0072B2", alpha=0.14)
        ax_b.set_title(bot_title)
        ax_b.set_xlabel("Time [s]")
        ax_b.set_ylabel("$\\delta_{\\mathrm{margin}}(t)$ [cm]", color="#0072B2")
        ax_b.tick_params(axis="y", labelcolor="#0072B2")
        ax_b.set_ylim(max(0.0, float(np.min(margin_cm)) - 1.5), float(np.max(margin_cm)) + 2.5)

        ax_r = ax_b.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        ax_r.fill_between(ts, 0.0, slack_cm, color="#D55E00", alpha=0.35, label="Soft Slack $s_{\\max}(t)$ [cm]")
        ax_r.plot(ts, slack_cm, color="#D55E00", lw=1.3)
        ax_r.set_ylabel("Slack $s_{\\max}(t)$ [cm]", color="#D55E00")
        ax_r.tick_params(axis="y", labelcolor="#D55E00")
        ax_r.set_ylim(0.0, max(3.5, float(np.max(slack_cm)) * 1.45))

        l1, lb1 = ax_b.get_legend_handles_labels()
        l2, lb2 = ax_r.get_legend_handles_labels()
        ax_b.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.5, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_dual(fig, out_dir, "fig05_cbf_safety_evolution")


# =============================================================================
# Figure 06: 50-Trial Monte Carlo Ablation Overview (2x2)
# =============================================================================
def plot_fig06_monte_carlo_ablation_overview(
    summary_rows: list[dict[str, str]],
    trial_rows: list[dict[str, str]],
    out_dir: Path,
) -> None:
    scenarios = ["S1_disturbed_tracking", "S2_slip_corridor", "S3_dynamic_crossing", "S4_extreme_stress"]
    obs_scenarios = ["S2_slip_corridor", "S3_dynamic_crossing", "S4_extreme_stress"]
    ctrls = [name for name, _ in ABLATION_ORDER]
    n_c = len(ctrls)

    smap = {(r["scenario"], r["controller"]): r for r in summary_rows}
    n_trials_label = max((int(r["n_trials"]) for r in summary_rows), default=50)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=300)
    fig.suptitle(
        f"Phase 2 Ablation Study Overview Across All 4 Standardized Scenarios ({n_trials_label} Monte Carlo Trials)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    width = 0.132
    offsets = (np.arange(n_c) - 0.5 * (n_c - 1)) * width

    # (a) Steady-State Tracking RMSE [cm]
    ax = axes[0, 0]
    xs = np.arange(len(scenarios))
    for i, c in enumerate(ctrls):
        means = [float(smap[(s, c)]["rmse_ss_cm_mean"]) if (s, c) in smap else 0.0 for s in scenarios]
        stds = [float(smap[(s, c)]["rmse_ss_cm_std"]) if (s, c) in smap else 0.0 for s in scenarios]
        ax.bar(
            xs + offsets[i],
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=2.2,
            color=PALETTE[c],
            edgecolor="#2C3E50",
            lw=0.6,
            label=c,
            error_kw={"elinewidth": 0.9, "ecolor": "#2C3E50"},
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([SCENARIO_SHORT[s] for s in scenarios])
    ax.set_ylabel("Steady-State RMSE [cm]")
    ax.set_title("(a) Tracking Accuracy Across Scenarios (Mean ± Std)")
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper left", ncol=2, fontsize=7.4, framealpha=0.92)

    # (b) Collision Rate [%]
    ax = axes[0, 1]
    xs_o = np.arange(len(obs_scenarios))
    for i, c in enumerate(ctrls):
        rates = [float(smap[(s, c)]["collision_rate_pct"]) if (s, c) in smap else 0.0 for s in obs_scenarios]
        bars = ax.bar(
            xs_o + offsets[i],
            rates,
            width=width * 0.92,
            color=PALETTE[c],
            edgecolor="#2C3E50",
            lw=0.6,
            label=c,
        )
        for b, rv in zip(bars, rates):
            if rv > 0.0 or c == "ESO-CBF-MPC (OSQP)":
                ax.annotate(
                    f"{rv:.0f}%",
                    (b.get_x() + b.get_width() / 2.0, rv),
                    textcoords="offset points",
                    xytext=(0, 2.5),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold" if c == "ESO-CBF-MPC (OSQP)" else "normal",
                    color="#0072B2" if (c == "ESO-CBF-MPC (OSQP)" and rv == 0.0) else "#1C2833",
                )
    ax.set_xticks(xs_o)
    ax.set_xticklabels([SCENARIO_SHORT[s] for s in obs_scenarios])
    ax.set_ylabel("Collision Rate [%]")
    ax.set_title("(b) Safety: Collision Rate Across Obstacle Scenarios")
    ax.set_ylim(0.0, 114.0)

    # (c) Solver Feasibility Rate [%]
    ax = axes[1, 0]
    min_feas = 100.0
    for i, c in enumerate(ctrls):
        frates = [float(smap[(s, c)]["feasible_rate_pct_mean"]) if (s, c) in smap else 100.0 for s in scenarios]
        min_feas = min(min_feas, min(frates))
        ax.bar(
            xs + offsets[i],
            frates,
            width=width * 0.92,
            color=PALETTE[c],
            edgecolor="#2C3E50",
            lw=0.6,
            label=c,
        )
    ax.axhline(100.0, color="#27AE60", ls="--", lw=1.0, alpha=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([SCENARIO_SHORT[s] for s in scenarios])
    ax.set_ylabel("Online Feasibility Rate [%]")
    ax.set_title("(c) Solver Feasibility Rate (Hard NMPC vs Soft D-CBF)")
    ax.set_ylim(max(0.0, min(85.0, min_feas - 6.0)), 103.5)

    # (d) Min Clearance Distribution Boxplot (S2, S3, S4)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#C0392B", ls="--", lw=1.4, label="Collision Threshold ($h_{\\min}=0$)", zorder=2)
    ax.axhspan(-0.55, 0.0, color="#E74C3C", alpha=0.10, zorder=1)

    box_positions = []
    box_data = []
    box_colors = []
    for s_i, s in enumerate(obs_scenarios):
        for c_i, c in enumerate(ctrls):
            vals = [
                _float_or_nan(r["min_clearance_m"])
                for r in trial_rows
                if r["scenario"] == s and r["controller"] == c
            ]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                box_positions.append(s_i + offsets[c_i])
                box_data.append(vals)
                box_colors.append(PALETTE[c])

    if box_data:
        bp = ax.boxplot(
            box_data,
            positions=box_positions,
            widths=width * 0.78,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker="o", markersize=2.5, alpha=0.45),
            medianprops=dict(color="#1C2833", linewidth=1.3),
            whiskerprops=dict(linewidth=0.9),
            capprops=dict(linewidth=0.9),
        )
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.82)
            patch.set_edgecolor("#2C3E50")
            patch.set_linewidth(0.7)

        all_v = np.concatenate([np.asarray(v) for v in box_data])
        ymin = min(-0.18, float(np.percentile(all_v, 1)) - 0.04)
        ymax = max(0.22, float(np.percentile(all_v, 99)) + 0.05)
        ax.set_ylim(ymin, ymax)

    ax.set_xticks(xs_o)
    ax.set_xticklabels([SCENARIO_SHORT[s] for s in obs_scenarios])
    ax.set_ylabel("Trial Min Surface Clearance $h_{\\min}$ [m]")
    ax.set_title("(d) Minimum Obstacle Clearance Distribution Across MC Trials")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_dual(fig, out_dir, "fig06_monte_carlo_ablation_overview")


# =============================================================================
# Figure 07: ESO Bandwidth Pareto Trade-Off Curve
# =============================================================================
def plot_fig07_eso_bandwidth_pareto(pareto_rows: list[dict[str, str]], out_dir: Path) -> None:
    omegas = np.array([float(r["omega_o"]) for r in pareto_rows], dtype=float)
    rmses = np.array([float(r["rmse_ss_cm_mean"]) for r in pareto_rows], dtype=float)
    rmse_stds = np.array([float(r["rmse_ss_cm_std"]) for r in pareto_rows], dtype=float)
    tvs = np.array([float(r["tv_u_mean"]) for r in pareto_rows], dtype=float)
    tv_stds = np.array([float(r["tv_u_std"]) for r in pareto_rows], dtype=float)

    opt_idx = int(np.argmin(np.abs(omegas - 16.0)))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)
    fig.suptitle(
        "Discrete LESO Bandwidth $\\omega_o$ Tuning: Disturbance Rejection vs Measurement Noise Amplification",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )

    # (a) Pareto Front: TV(u) vs SS-RMSE
    ax = axes[0]
    ax.plot(tvs, rmses, "-", color="#2C3E50", lw=1.6, alpha=0.80, zorder=2)
    ax.errorbar(
        tvs,
        rmses,
        xerr=tv_stds,
        yerr=rmse_stds,
        fmt="o",
        color="#0072B2",
        ecolor="#7F8C8D",
        elinewidth=1.0,
        capsize=3,
        ms=6.5,
        zorder=4,
        label="ESO Bandwidth Sweep ($\\omega_o$)",
    )
    ax.scatter(
        [tvs[opt_idx]],
        [rmses[opt_idx]],
        marker="*",
        s=260,
        color="#F1C40F",
        edgecolor="#B77700",
        linewidth=1.2,
        zorder=6,
        label=f"Selected Optimal Knee ($\\omega_o = {omegas[opt_idx]:.0f}$ rad/s)",
    )

    # Offset labels cleanly so zero overlap occurs
    for i, (tv, rm, w) in enumerate(zip(tvs, rmses, omegas)):
        dx, dy = (6, 6) if i < opt_idx else (6, -12)
        if i == opt_idx:
            dx, dy = (10, 8)
        ax.annotate(
            f"$\\omega_o={w:.0f}$",
            (tv, rm),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.0,
            fontweight="bold" if i == opt_idx else "normal",
            color="#B77700" if i == opt_idx else "#2C3E50",
        )

    ax.set_title("(a) Accuracy vs Smoothness Pareto Trade-Off")
    ax.set_xlabel("Control Total Variation $\\mathrm{TV}(u)$ [per step]")
    ax.set_ylabel("Steady-State Position RMSE [cm]")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (b) Dual-axis Sweep vs omega_o
    ax = axes[1]
    l1 = ax.plot(omegas, rmses, "o-", color="#0072B2", lw=2.0, ms=6, label="Tracking SS-RMSE [cm]")
    ax.fill_between(omegas, rmses - rmse_stds, rmses + rmse_stds, color="#0072B2", alpha=0.14)
    l_opt = ax.axvline(omegas[opt_idx], color="#B77700", ls="--", lw=1.4, label=f"Optimal $\\omega_o={omegas[opt_idx]:.0f}$ rad/s")
    ax.set_title("(b) Sensitivity Across $\\omega_o \\in [4, 32]$ rad/s")
    ax.set_xlabel("Observer Bandwidth $\\omega_o$ [rad/s]")
    ax.set_ylabel("Steady-State Position RMSE [cm]", color="#0072B2")
    ax.tick_params(axis="y", labelcolor="#0072B2")
    ax.set_xticks(omegas)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(omegas, tvs, "s--", color="#D55E00", lw=1.9, ms=5.5, label="Control Jitter $\\mathrm{TV}(u)$")
    ax2.fill_between(omegas, tvs - tv_stds, tvs + tv_stds, color="#D55E00", alpha=0.14)
    ax2.set_ylabel("Control Total Variation $\\mathrm{TV}(u)$", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")

    lines = l1 + [l_opt] + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper center", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_dual(fig, out_dir, "fig07_eso_bandwidth_pareto")


# =============================================================================
# Figure 08: Solver Latency Boxplot + ECDF (2000 Continuous Steps)
# =============================================================================
def plot_fig08_solver_latency_boxplot(prof: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    pure_ms = prof["pure_nmpc_ms"]
    esocbf_ms = prof["eso_cbf_nmpc_ms"]
    osqp_ms = prof["eso_cbf_osqp_ms"]
    n_steps = int(prof["n_steps"]) if "n_steps" in prof else len(osqp_ms)

    series = [pure_ms, esocbf_ms, osqp_ms]
    labels = [
        "Pure-NMPC\n(CasADi/IPOPT)",
        "ESO-CBF-NMPC\n(CasADi/IPOPT)",
        "ESO-CBF-LTV-MPC\n(Sparse OSQP)",
    ]
    colors = [PALETTE["Pure-NMPC"], PALETTE["ESO-CBF-NMPC (CasADi)"], PALETTE["ESO-CBF-MPC (OSQP)"]]

    speedup_mean = float(np.mean(esocbf_ms) / max(np.mean(osqp_ms), 1e-9))
    speedup_p99 = float(np.percentile(esocbf_ms, 99) / max(np.percentile(osqp_ms, 99), 1e-9))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=300)
    fig.suptitle(
        f"Real-Time Solver Profiling Over {n_steps} Continuous Closed-Loop Steps (CasADi/IPOPT vs Sparse OSQP)",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )

    # (a) Log-Scale Boxplot + Budget Lines
    ax = axes[0]
    bp = ax.boxplot(
        series,
        positions=[1, 2, 3],
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        whis=(5, 99),
        medianprops=dict(color="#1C2833", linewidth=1.8),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
        patch.set_edgecolor("#2C3E50")

    # Subtle subsampled scatter behind boxes
    rng = np.random.default_rng(42)
    for pos, arr, col in zip([1, 2, 3], series, colors):
        idx = rng.choice(len(arr), size=min(220, len(arr)), replace=False)
        jitter = rng.uniform(-0.14, 0.14, size=len(idx))
        ax.scatter(pos + jitter, arr[idx], s=6, color=col, alpha=0.22, edgecolors="none", zorder=1)

    ax.axhline(5.0, color="#27AE60", ls="--", lw=1.3, label="5 ms Budget (200 Hz)")
    ax.axhline(10.0, color="#8E44AD", ls="-.", lw=1.3, label="10 ms Budget (100 Hz)")
    ax.axhline(20.0, color="#C0392B", ls=":", lw=1.3, label="20 ms Step (50 Hz)")

    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Per-Step Solve Time [ms] (Log Scale)")
    ax.set_title("(a) Latency Distribution (Whiskers: P5–P99)")
    ymax = max(float(np.percentile(arr, 99.5)) for arr in series) * 2.2
    ymin = max(0.08, float(np.min(osqp_ms)) * 0.65)
    ax.set_ylim(ymin, max(60.0, ymax))

    for pos, arr in zip([1, 2, 3], series):
        med = float(np.median(arr))
        p99 = float(np.percentile(arr, 99))
        ax.annotate(
            f"Med: {med:.2f} ms\nP99: {p99:.2f} ms",
            (pos, p99),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BDC3C7", alpha=0.90),
        )

    ax.text(
        0.97,
        0.05,
        f"OSQP Speedup vs IPOPT:\n{speedup_mean:.1f}x Mean | {speedup_p99:.1f}x P99",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color="#0072B2",
        bbox=dict(boxstyle="round,pad=0.32", fc="#EBF5FB", ec="#0072B2", lw=1.0),
    )
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    # (b) Empirical CDF (ECDF)
    ax = axes[1]
    short_lbl = ["Pure-NMPC (IPOPT)", "ESO-CBF-NMPC (IPOPT)", "ESO-CBF-LTV-MPC (OSQP)"]
    for arr, col, lbl in zip(series, colors, short_lbl):
        s_arr = np.sort(arr)
        y_cdf = np.linspace(0.0, 100.0, len(s_arr))
        lw = 2.4 if "OSQP" in lbl else 1.7
        ax.plot(s_arr, y_cdf, color=col, lw=lw, label=lbl)
        p99 = float(np.percentile(arr, 99))
        ax.scatter([p99], [99.0], color=col, edgecolor="#1C2833", s=40, zorder=6)

    ax.axvline(5.0, color="#27AE60", ls="--", lw=1.3, label="5 ms (200 Hz)")
    ax.axvline(10.0, color="#8E44AD", ls="-.", lw=1.3, label="10 ms (100 Hz)")
    ax.axhline(99.0, color="#7F8C8D", ls=":", lw=1.0, label="P99 Threshold")
    ax.set_xscale("log")
    ax.set_xlabel("Per-Step Solve Time [ms] (Log Scale)")
    ax.set_ylabel("Empirical CDF [%]")
    ax.set_title("(b) Cumulative Latency Distribution (2000 Steps)")
    ax.set_ylim(0.0, 103.0)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    save_dual(fig, out_dir, "fig08_solver_latency_boxplot")


# =============================================================================
# Figure 10: CasADi IPOPT vs OSQP LTV-MPC Equivalence Proof
# =============================================================================
def plot_fig10_casadi_vs_osqp_equivalence(traces: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    sid = "S3_dynamic_crossing"
    sid1 = "S1_disturbed_tracking"
    dt = float(traces["dt"])
    ss_idx = int(round(2.5 / dt))
    r_rob = float(traces["body_radius"])

    ts = traces[f"{sid}__t"]
    refs = traces[f"{sid}__refs"]
    obs_traj = traces[f"{sid}__obs_traj"]

    ca_st = traces[f"{sid}__eso_cbf_nmpc_casadi__states"]
    os_st = traces[f"{sid}__eso_cbf_mpc_osqp__states"]
    ca_u = traces[f"{sid}__eso_cbf_nmpc_casadi__ctrls"]
    os_u = traces[f"{sid}__eso_cbf_mpc_osqp__ctrls"]
    ca_h = traces[f"{sid}__eso_cbf_nmpc_casadi__min_clear"]
    os_h = traces[f"{sid}__eso_cbf_mpc_osqp__min_clear"]
    ca_ms = traces[f"{sid}__eso_cbf_nmpc_casadi__solve_ms"]
    os_ms = traces[f"{sid}__eso_cbf_mpc_osqp__solve_ms"]

    diff_xy_cm = np.linalg.norm(ca_st[:, :2] - os_st[:, :2], axis=1) * 100.0
    rms_diff_cm = float(np.sqrt(np.mean(diff_xy_cm ** 2)))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=300)
    fig.suptitle(
        "Solver Equivalence Proof: Nonlinear CasADi/IPOPT vs Real-Time Convex OSQP LTV-MPC",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # (a) 2D Trajectory Overlay on S3
    ax = axes[0, 0]
    ax.plot(refs[:, 0], refs[:, 1], "k:", lw=1.4, label="Reference")
    for j in range(obs_traj.shape[1]):
        dists = np.linalg.norm(os_st[:, :2] - obs_traj[:, j, :2], axis=1)
        k_cpa = int(np.argmin(dists))
        ox, oy, ro = obs_traj[k_cpa, j]
        ax.add_patch(
            MplCircle((ox, oy), ro, facecolor="#95A5A6", edgecolor="#2C3E50", lw=1.1, alpha=0.75, label="Obstacle (CPA)" if j == 0 else None)
        )
        ax.add_patch(MplCircle((ox, oy), ro + r_rob, facecolor="none", edgecolor="#C0392B", ls=":", lw=0.9, alpha=0.65))

    ax.plot(ca_st[:, 0], ca_st[:, 1], "--", color=PALETTE["ESO-CBF-NMPC (CasADi)"], lw=2.3, label="ESO-CBF-NMPC (CasADi/IPOPT)", zorder=5)
    ax.plot(os_st[:, 0], os_st[:, 1], "-", color=PALETTE["ESO-CBF-MPC (OSQP)"], lw=1.8, alpha=0.92, label="ESO-CBF-MPC (OSQP)", zorder=6)
    ax.set_title(f"(a) S3 Trajectory Overlay (RMS Path Diff = {rms_diff_cm:.1f} cm)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.60, 2.60)
    ax.set_ylim(-1.80, 1.90)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # (b) Actuation Overlay
    ax = axes[0, 1]
    ax.plot(ts, ca_u[:, 0], "--", color=PALETTE["ESO-CBF-NMPC (CasADi)"], lw=2.0, label="CasADi $v_{\\mathrm{cmd}}$")
    ax.plot(ts, os_u[:, 0], "-", color=PALETTE["ESO-CBF-MPC (OSQP)"], lw=1.6, label="OSQP $v_{\\mathrm{cmd}}$")
    ax.set_title("(b) Closed-Loop Actuation Overlay on S3")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Linear Command $v_{\\mathrm{cmd}}$ [m/s]")
    ax.set_xlim(0.0, float(ts[-1]))
    ax.set_ylim(-0.2, 1.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(ts, ca_u[:, 1], ":", color="#CC79A7", lw=1.8, label="CasADi $\\omega_{\\mathrm{cmd}}$")
    ax2.plot(ts, os_u[:, 1], "-", color="#E69F00", lw=1.3, alpha=0.85, label="OSQP $\\omega_{\\mathrm{cmd}}$")
    ax2.set_ylabel("Yaw Command $\\omega_{\\mathrm{cmd}}$ [rad/s]", color="#B77700")
    ax2.tick_params(axis="y", labelcolor="#B77700")
    ax2.set_ylim(-2.4, 2.4)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", ncol=2, fontsize=7.5, framealpha=0.92)

    # (c) Clearance Overlay
    ax = axes[1, 0]
    ax.axhline(0.0, color="#C0392B", ls="--", lw=1.3, label="Collision Boundary ($h=0$)")
    ax.axhspan(-0.12, 0.0, color="#E74C3C", alpha=0.10)
    ax.plot(ts, np.clip(ca_h, -0.1, 1.25), "--", color=PALETTE["ESO-CBF-NMPC (CasADi)"], lw=2.2, label=f"CasADi IPOPT (min={np.nanmin(ca_h)*100:.1f} cm)")
    ax.plot(ts, np.clip(os_h, -0.1, 1.25), "-", color=PALETTE["ESO-CBF-MPC (OSQP)"], lw=1.8, label=f"OSQP LTV-MPC (min={np.nanmin(os_h)*100:.1f} cm)")
    ax.set_title("(c) Dynamic Obstacle Surface Clearance $h(t)$ Overlay")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Min Surface Clearance $h(t)$ [m]")
    ax.set_xlim(0.0, float(ts[-1]))
    ax.set_ylim(-0.08, 1.20)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (d) Head-to-Head Summary Bars (Accuracy, Safety, Speed)
    ax = axes[1, 1]
    ca_s1_rmse = float(np.sqrt(np.mean((traces[f"{sid1}__eso_cbf_nmpc_casadi__pos_err"][ss_idx:] * 100.0) ** 2)))
    os_s1_rmse = float(np.sqrt(np.mean((traces[f"{sid1}__eso_cbf_mpc_osqp__pos_err"][ss_idx:] * 100.0) ** 2)))
    ca_s3_rmse = float(np.sqrt(np.mean((traces[f"{sid}__eso_cbf_nmpc_casadi__pos_err"][ss_idx:] * 100.0) ** 2)))
    os_s3_rmse = float(np.sqrt(np.mean((traces[f"{sid}__eso_cbf_mpc_osqp__pos_err"][ss_idx:] * 100.0) ** 2)))
    ca_min_clr = float(np.nanmin(ca_h) * 100.0)
    os_min_clr = float(np.nanmin(os_h) * 100.0)
    ca_p99 = float(np.percentile(ca_ms, 99))
    os_p99 = float(np.percentile(os_ms, 99))
    speedup = ca_p99 / max(os_p99, 1e-9)

    cats = ["S1 SS-RMSE\n[cm]", "S3 SS-RMSE\n[cm]", "S3 Min Clear\n[cm]", "S3 P99 Time\n[ms]"]
    ca_vals = [ca_s1_rmse, ca_s3_rmse, ca_min_clr, ca_p99]
    os_vals = [os_s1_rmse, os_s3_rmse, os_min_clr, os_p99]

    x_idx = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x_idx - w / 2, ca_vals, width=w, color=PALETTE["ESO-CBF-NMPC (CasADi)"], edgecolor="#2C3E50", lw=0.7, label="CasADi / IPOPT (Nonlinear)")
    b2 = ax.bar(x_idx + w / 2, os_vals, width=w, color=PALETTE["ESO-CBF-MPC (OSQP)"], edgecolor="#2C3E50", lw=0.7, label="OSQP LTV-MPC (Convex QP)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Metric Value (units on x-axis)")
    ax.set_title(f"(d) Tracking/Safety Parity at {speedup:.1f}x Faster P99 Solve Time")
    ax.set_ylim(0.0, max(ca_vals + os_vals) * 1.28)

    for b in list(b1) + list(b2):
        hv = b.get_height()
        ax.annotate(
            f"{hv:.1f}",
            (b.get_x() + b.get_width() / 2.0, hv),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_dual(fig, out_dir, "fig10_casadi_vs_osqp_equivalence")


# =============================================================================
# 2D Dynamic Obstacle Avoidance Animation (GIF)
# =============================================================================
def save_dynamic_avoidance_gif(
    traces: np.lib.npyio.NpzFile,
    out_dir: Path,
    stride: int = 3,
    fps: int = 15,
) -> None:
    """Create crisp 2D dynamic avoidance GIF comparing Pure-NMPC vs ESO-CBF-MPC (OSQP) on S3."""
    sid = "S3_dynamic_crossing"
    ts = traces[f"{sid}__t"]
    refs = traces[f"{sid}__refs"]
    d_true = traces[f"{sid}__d_true"]
    obs_traj = traces[f"{sid}__obs_traj"]
    obs_vel = traces[f"{sid}__obs_vel"]
    r_rob = float(traces["body_radius"])

    st_pure = traces[f"{sid}__pure_nmpc__states"]
    h_pure = traces[f"{sid}__pure_nmpc__min_clear"]
    st_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__states"]
    h_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__min_clear"]
    pred_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__pred_xy"]
    d_hat_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__d_hat"]
    margin_osqp = traces[f"{sid}__eso_cbf_mpc_osqp__safety_margin"]

    n_obs = obs_traj.shape[1]
    fig = plt.figure(figsize=(11.6, 6.2), dpi=125)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.60, 1.0], hspace=0.35, wspace=0.24)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_slip = fig.add_subplot(gs[0, 1])
    ax_clr = fig.add_subplot(gs[1, 1])

    # Static map setup
    ax_map.plot(refs[:, 0], refs[:, 1], "k:", lw=1.3, label="Reference (Figure-8)", zorder=1)
    ax_map.set_xlim(-2.65, 2.65)
    ax_map.set_ylim(-1.85, 1.95)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    title_txt = ax_map.set_title("", fontsize=10.5, fontweight="bold")

    (trail_pure,) = ax_map.plot([], [], linestyle="-.", color=PALETTE["Pure-NMPC"], lw=1.6, alpha=0.82, label="Pure-NMPC (Hard)", zorder=3)
    (trail_osqp,) = ax_map.plot([], [], "-", color=PALETTE["ESO-CBF-MPC (OSQP)"], lw=2.1, label="ESO-CBF-MPC (OSQP)", zorder=5)
    (horizon_line,) = ax_map.plot([], [], "-o", color="#009E73", lw=2.2, ms=2.5, alpha=0.92, label="OSQP Pred Horizon", zorder=6)
    (ref_dot,) = ax_map.plot([], [], "kx", ms=7, mew=1.8, label="Ref Target", zorder=7)

    rob_pure_patch = MplCircle((0.0, 0.0), r_rob, facecolor=PALETTE["Pure-NMPC"], edgecolor="#7B241C", lw=1.1, alpha=0.65, zorder=6)
    rob_osqp_patch = MplCircle((0.0, 0.0), r_rob, facecolor=PALETTE["ESO-CBF-MPC (OSQP)"], edgecolor="#154360", lw=1.3, alpha=0.92, zorder=8)
    ax_map.add_patch(rob_pure_patch)
    ax_map.add_patch(rob_osqp_patch)

    (head_osqp,) = ax_map.plot([], [], color="white", lw=1.8, zorder=9)

    obs_patches = []
    ring_patches = []
    obs_trails = []
    obs_vel_lines = []
    for j in range(n_obs):
        op = MplCircle((10.0, 10.0), float(obs_traj[0, j, 2]), facecolor="#95A5A6", edgecolor="#2C3E50", lw=1.2, alpha=0.85, zorder=4)
        rp = MplCircle((10.0, 10.0), float(obs_traj[0, j, 2]) + r_rob + 0.08, facecolor="none", edgecolor="#C0392B", ls="--", lw=1.0, alpha=0.72, zorder=4)
        ax_map.add_patch(op)
        ax_map.add_patch(rp)
        obs_patches.append(op)
        ring_patches.append(rp)
        (ot,) = ax_map.plot([], [], color="#7F8C8D", ls="--", lw=0.9, alpha=0.55, zorder=2)
        obs_trails.append(ot)
        (ovl,) = ax_map.plot([], [], color="#2C3E50", lw=1.6, zorder=5)
        obs_vel_lines.append(ovl)

    hud_txt = ax_map.text(
        0.02,
        0.03,
        "",
        transform=ax_map.transAxes,
        va="bottom",
        ha="left",
        fontsize=8.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#BDC3C7", alpha=0.92),
        zorder=10,
    )
    ax_map.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.92)

    # Top-right: Live ESO Lateral Slip Readout
    ax_slip.plot(ts, d_true[:, 2], "k--", lw=1.4, alpha=0.75, label="True Slip $d_y$")
    (slip_est_line,) = ax_slip.plot([], [], color="#009E73", lw=1.9, label="ESO $\\hat{d}_y$")
    slip_cursor = ax_slip.axvline(0.0, color="#2C3E50", ls=":", lw=1.0)
    ax_slip.set_xlim(0.0, float(ts[-1]))
    y_slip_lim = max(0.32, float(np.max(np.abs(d_true[:, 2]))) * 1.45)
    ax_slip.set_ylim(-y_slip_lim, y_slip_lim)
    ax_slip.set_title("Live ESO Lateral Slip Estimate $\\hat{d}_y(t)$", fontsize=9.5, fontweight="bold")
    ax_slip.set_ylabel("$d_y$ [m/s]")
    ax_slip.legend(loc="upper right", fontsize=7.5, framealpha=0.90)

    # Bottom-right: Live Min Clearance h(t)
    ax_clr.axhline(0.0, color="#C0392B", ls="--", lw=1.2)
    ax_clr.axhspan(-0.25, 0.0, color="#E74C3C", alpha=0.12)
    (clr_pure_line,) = ax_clr.plot([], [], "-.", color=PALETTE["Pure-NMPC"], lw=1.5, label="Pure-NMPC $h(t)$")
    (clr_osqp_line,) = ax_clr.plot([], [], "-", color=PALETTE["ESO-CBF-MPC (OSQP)"], lw=2.0, label="OSQP $h(t)$")
    clr_cursor = ax_clr.axvline(0.0, color="#2C3E50", ls=":", lw=1.0)
    ax_clr.set_xlim(0.0, float(ts[-1]))
    ax_clr.set_ylim(-0.20, 1.15)
    ax_clr.set_title("Min Obstacle Surface Clearance $h(t)$", fontsize=9.5, fontweight="bold")
    ax_clr.set_xlabel("Time [s]")
    ax_clr.set_ylabel("$h(t)$ [m]")
    ax_clr.legend(loc="upper right", fontsize=7.5, framealpha=0.90)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.09)
    frame_indices = list(range(0, len(ts), stride))

    def update(k: int):
        t_cur = float(ts[k])
        title_txt.set_text(f"S3 Dynamic Crossing | t = {t_cur:5.2f} s | Pure-NMPC vs ESO-CBF-MPC (OSQP)")

        ref_dot.set_data([refs[k, 0]], [refs[k, 1]])
        trail_pure.set_data(st_pure[: k + 1, 0], st_pure[: k + 1, 1])
        trail_osqp.set_data(st_osqp[: k + 1, 0], st_osqp[: k + 1, 1])
        horizon_line.set_data(pred_osqp[k, :, 0], pred_osqp[k, :, 1])

        px_p, py_p = float(st_pure[k, 0]), float(st_pure[k, 1])
        px_o, py_o, th_o = float(st_osqp[k, 0]), float(st_osqp[k, 1]), float(st_osqp[k, 2])
        rob_pure_patch.set_center((px_p, py_p))
        rob_pure_patch.set_facecolor("#FF0000" if h_pure[k] <= 0.0 else PALETTE["Pure-NMPC"])
        rob_osqp_patch.set_center((px_o, py_o))
        head_osqp.set_data([px_o, px_o + r_rob * np.cos(th_o)], [py_o, py_o + r_rob * np.sin(th_o)])

        k0 = max(0, k - 25)
        for j in range(n_obs):
            ox, oy, ro = float(obs_traj[k, j, 0]), float(obs_traj[k, j, 1]), float(obs_traj[k, j, 2])
            vx, vy = float(obs_vel[k, j, 0]), float(obs_vel[k, j, 1])
            obs_patches[j].set_center((ox, oy))
            ring_patches[j].set_center((ox, oy))
            ring_patches[j].set_radius(ro + r_rob + float(margin_osqp[k]))
            obs_trails[j].set_data(obs_traj[k0 : k + 1, j, 0], obs_traj[k0 : k + 1, j, 1])
            obs_vel_lines[j].set_data([ox, ox + 0.9 * vx], [oy, oy + 0.9 * vy])

        slip_est_line.set_data(ts[: k + 1], d_hat_osqp[: k + 1, 2])
        slip_cursor.set_xdata([t_cur, t_cur])

        clr_pure_line.set_data(ts[: k + 1], np.clip(h_pure[: k + 1], -0.19, 1.12))
        clr_osqp_line.set_data(ts[: k + 1], np.clip(h_osqp[: k + 1], -0.19, 1.12))
        clr_cursor.set_xdata([t_cur, t_cur])

        pure_status = "COLLISION!" if h_pure[k] <= 0.0 else f"{h_pure[k]*100:5.1f} cm"
        hud_txt.set_text(
            f"ESO d_y_hat : {d_hat_osqp[k, 2]:+.2f} m/s (true {d_true[k, 2]:+.2f})\n"
            f"OSQP Clear  : {h_osqp[k]*100:5.1f} cm | margin {margin_osqp[k]*100:.1f} cm\n"
            f"Pure Clear  : {pure_status}"
        )
        return [
            trail_pure,
            trail_osqp,
            horizon_line,
            ref_dot,
            rob_pure_patch,
            rob_osqp_patch,
            head_osqp,
            slip_est_line,
            clr_pure_line,
            hud_txt,
            title_txt,
        ] + obs_patches + ring_patches + obs_trails + obs_vel_lines

    anim = FuncAnimation(fig, update, frames=frame_indices, interval=int(1000 / fps), blit=False)
    gif_path = out_dir / "phase2_dynamic_avoidance.gif"
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  [OK] {gif_path.name} ({len(frame_indices)} frames @ {fps} fps)")


def main() -> None:
    global _EXPORT_PDF
    parser = argparse.ArgumentParser(description="Generate IEEE publication figures (fig01..fig10) and dynamic GIF.")
    parser.add_argument("--exp-name", type=str, default="phase2_frozen", help="Experiment subfolder under outputs/.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional explicit experiment directory override.")
    parser.add_argument("--export-pdf", action="store_true", help="Also export vector PDFs alongside 300 DPI PNGs.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip generating phase2_dynamic_avoidance.gif.")
    args = parser.parse_args()

    _EXPORT_PDF = bool(args.export_pdf)
    dirs = resolve_experiment_dirs(args.exp_name, out_dir=args.out_dir)
    fig_dir = dirs.ensure_figures()
    anim_dir = dirs.ensure_animations()
    configure_ieee_style()

    canonical_path = find_artifact(dirs.data / "canonical_traces.npz", dirs.root)
    trials_path = find_artifact(dirs.tables / "ablation_trials.csv", dirs.root)
    summary_path = find_artifact(dirs.tables / "ablation_summary.csv", dirs.root)
    pareto_path = find_artifact(dirs.tables / "eso_bandwidth_pareto.csv", dirs.root)
    solver_path = find_artifact(dirs.data / "solver_profile.npz", dirs.root)
    mujoco_path = find_artifact(dirs.data / "phase2_mujoco_traces.npz", dirs.root)

    traces = np.load(canonical_path, allow_pickle=False) if canonical_path.exists() else None
    summary_rows = _load_csv_rows(summary_path) if summary_path.exists() else None
    trial_rows = _load_csv_rows(trials_path) if trials_path.exists() else None

    print(f"Generating IEEE publication figures in: {fig_dir} (pdf={'ON' if _EXPORT_PDF else 'OFF'})")

    # fig01..fig05 + fig10 depend on canonical_traces.npz
    if traces is not None:
        plot_fig01_s1_disturbed_tracking(traces, summary_rows, fig_dir)
        plot_fig02_eso_disturbance_estimation(traces, fig_dir)
        plot_fig03_s2_slip_corridor_feasibility(traces, summary_rows, fig_dir)
        plot_fig04_s3_dynamic_avoidance_snapshots(traces, fig_dir)
        plot_fig05_cbf_safety_evolution(traces, fig_dir)
    else:
        print(f"  [SKIP] fig01..fig05: missing {canonical_path}")

    # fig06 depends on ablation CSVs
    if summary_rows is not None and trial_rows is not None:
        plot_fig06_monte_carlo_ablation_overview(summary_rows, trial_rows, fig_dir)
    else:
        print("  [SKIP] fig06_monte_carlo_ablation_overview: missing ablation_summary.csv or ablation_trials.csv")

    # fig07 depends on eso_bandwidth_pareto.csv
    if pareto_path.exists():
        plot_fig07_eso_bandwidth_pareto(_load_csv_rows(pareto_path), fig_dir)
    else:
        print(f"  [SKIP] fig07_eso_bandwidth_pareto: missing {pareto_path}")

    # fig08 depends on solver_profile.npz
    if solver_path.exists():
        prof = np.load(solver_path, allow_pickle=False)
        plot_fig08_solver_latency_boxplot(prof, fig_dir)
    else:
        print(f"  [SKIP] fig08_solver_latency_boxplot: missing {solver_path}")

    # fig09 depends on phase2_mujoco_traces.npz
    if mujoco_path.exists():
        from benchmarks.run_phase2_mujoco import plot_mujoco_validation

        plot_mujoco_validation(mujoco_path, fig_dir, export_pdf=_EXPORT_PDF)
        print("  [OK] fig09_mujoco_physics_validation.png" + (" + .pdf" if _EXPORT_PDF else ""))
    else:
        print(f"  [SKIP] fig09_mujoco_physics_validation: missing {mujoco_path}")

    # fig10 + GIF depend on canonical_traces.npz
    if traces is not None:
        plot_fig10_casadi_vs_osqp_equivalence(traces, fig_dir)
        if not args.skip_gif:
            save_dynamic_avoidance_gif(traces, anim_dir)
    else:
        print(f"  [SKIP] fig10 & phase2_dynamic_avoidance.gif: missing {canonical_path}")

    print("Done generating IEEE visualization suite.")


if __name__ == "__main__":
    main()
