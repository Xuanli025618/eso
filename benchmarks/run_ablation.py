"""Phase 2 Comprehensive Monte Carlo Ablation Study, ESO Bandwidth Pareto Sweep, and Canonical Traces.

Evaluates 6 ablated control architectures across all 4 standardized scenarios
(S1_disturbed_tracking, S2_slip_corridor, S3_dynamic_crossing, S4_extreme_stress)
with parallel multi-core execution and identical frozen seeds (0..trials-1, 0 seeds dropped):

  1. PID+APF                  (KanayamaPIDAPFController)
  2. LTV-LQR                  (LTVLQRController)
  3. Pure-NMPC                (PureNMPCController, N=16, M=6, hard Euclidean constraints)
  4. ESO-NMPC                 (ESONMPCController, N=16, M=6, hard Euclidean constraints)
  5. ESO-CBF-MPC (No Filter)  (ESOCBFLTVMPCController, N=16, M=6, use_safety_filter=False)
  6. ESO-CBF-MPC (OSQP)       (ESOCBFLTVMPCController, N=16, M=6, full 2-tier Robust D-CBF)

Fairness Guarantee:
  Every controller (including CasADi nonlinear baselines) is evaluated on the exact same
  deterministic build_scenario(scen_id, seed, randomize=True) instances for seeds 0..trials-1.
  No trial seeds are post-hoc excluded; physical non-overlap at startup (>1.0 m in [0, 2.5] s)
  and pairwise obstacle separation (>0.55 m) are enforced identically during scenario generation.

Exports (under outputs/<exp_name>/, default phase2_frozen):
  - tables/ablation_trials.csv
  - tables/ablation_summary.csv
  - tables/eso_bandwidth_pareto.csv
  - data/canonical_traces.npz
"""

from __future__ import annotations

import os

# Pin BLAS/OpenMP threads BEFORE importing numpy to prevent Windows multi-worker OpenBLAS OOM
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.output_layout import ExperimentDirs, resolve_experiment_dirs
from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.scenarios import ALL_SCENARIO_IDS, build_scenario
from controllers.baselines import (
    KanayamaPIDAPFController,
    LTVLQRController,
    PureNMPCController,
)
from controllers.eso_cbf_nmpc_casadi import ESOCBFNMPCController, ESONMPCController
from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController


ABLATION_CONTROLLERS = [
    ("PID+APF", "pid_apf"),
    ("LTV-LQR", "ltv_lqr"),
    ("Pure-NMPC", "pure_nmpc"),
    ("ESO-NMPC", "eso_nmpc"),
    ("ESO-CBF-MPC (No Filter)", "eso_cbf_mpc_nofilt"),
    ("ESO-CBF-MPC (OSQP)", "eso_cbf_mpc_osqp"),
]

CANONICAL_CONTROLLERS = [
    ("PID+APF", "pid_apf"),
    ("LTV-LQR", "ltv_lqr"),
    ("Pure-NMPC", "pure_nmpc"),
    ("ESO-NMPC", "eso_nmpc"),
    ("ESO-CBF-MPC (No Filter)", "eso_cbf_mpc_nofilt"),
    ("ESO-CBF-NMPC (CasADi)", "eso_cbf_nmpc_casadi"),
    ("ESO-CBF-MPC (OSQP)", "eso_cbf_mpc_osqp"),
]

CASADI_CTRL_NAMES = {"Pure-NMPC", "ESO-NMPC", "ESO-CBF-NMPC (CasADi)"}
PARETO_OMEGA_VALUES = [4.0, 7.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0]

# Per-process controller cache (avoids rebuilding CasADi IPOPT / OSQP solvers across seeds)
_WORKER_CONTROLLERS: dict[tuple[str, float], object] = {}


def _init_worker() -> None:
    """Pin BLAS/OpenMP threads to 1 inside worker processes to prevent CPU oversubscription."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _build_controller(ctrl_name: str, dt: float, params: RobotParams, omega_o: float = 16.0):
    """Instantiate controller matching frozen Phase 2 ablation specifications (N=16, M=6)."""
    if ctrl_name == "PID+APF":
        return KanayamaPIDAPFController(dt=dt, params=params)
    if ctrl_name == "LTV-LQR":
        return LTVLQRController(dt=dt, params=params)
    if ctrl_name == "Pure-NMPC":
        return PureNMPCController(dt=dt, horizon=16, params=params, max_obstacles=6)
    if ctrl_name == "ESO-NMPC":
        return ESONMPCController(dt=dt, horizon=16, params=params, omega_o=omega_o, max_obstacles=6)
    if ctrl_name == "ESO-CBF-NMPC (CasADi)":
        return ESOCBFNMPCController(dt=dt, horizon=16, params=params, omega_o=omega_o, max_obstacles=6)
    if ctrl_name == "ESO-CBF-MPC (No Filter)":
        return ESOCBFLTVMPCController(
            dt=dt, horizon=16, params=params, omega_o=omega_o, max_obstacles=6, use_safety_filter=False
        )
    if ctrl_name == "ESO-CBF-MPC (OSQP)":
        return ESOCBFLTVMPCController(
            dt=dt, horizon=16, params=params, omega_o=omega_o, max_obstacles=6, use_safety_filter=True
        )
    raise ValueError(f"Unknown controller: {ctrl_name}")


def _get_cached_controller(ctrl_name: str, dt: float):
    key = (ctrl_name, float(dt))
    ctrl = _WORKER_CONTROLLERS.get(key)
    if ctrl is None:
        ctrl = _build_controller(ctrl_name, dt=dt, params=RobotParams())
        _WORKER_CONTROLLERS[key] = ctrl
    return ctrl


def _read_eso_diagnostics(controller) -> tuple[float, float]:
    """Read exact adaptive Robust D-CBF safety margin delta_margin(t) and innovation norm from ESO."""
    eso = getattr(controller, "eso", None)
    if eso is None:
        return float(getattr(controller, "safety_margin", 0.0)), 0.0
    innov = float(eso._innov_ema)
    margin = float(
        np.clip(
            eso.margin_min + eso.margin_gain * max(innov - 0.40, 0.0),
            eso.margin_min,
            eso.margin_max,
        )
    )
    return margin, innov


def simulate_rollout(
    controller,
    scenario_id: str,
    seed: int,
    dt: float = 0.05,
    randomize: bool = True,
    record_traces: bool = False,
    params: RobotParams | None = None,
) -> dict:
    """Run one deterministic closed-loop simulation rollout on a standardized scenario."""
    params = params or RobotParams()
    scen = build_scenario(scenario_id, seed=seed, randomize=randomize)
    controller.reset()
    rng = np.random.default_rng(seed + 999)

    n_horizon = int(getattr(controller, "N", 20))
    n_steps = int(round(scen.duration / dt))
    n_obs = len(scen.obstacles)

    p0 = scen.trajectory.sample(0.0)
    z = np.array(
        [
            p0.x + scen.init_offset[0],
            p0.y + scen.init_offset[1],
            wrap_angle(p0.theta + scen.init_offset[2]),
            0.0,
            0.0,
        ],
        dtype=float,
    )

    pos_err = np.zeros(n_steps, dtype=float)
    ctrls = np.zeros((n_steps, 2), dtype=float)
    solve_ms = np.zeros(n_steps, dtype=float)
    feasible = np.ones(n_steps, dtype=bool)
    max_slacks = np.zeros(n_steps, dtype=float)
    min_clear_ts = np.full(n_steps, np.nan, dtype=float)

    if record_traces:
        ts = np.zeros(n_steps, dtype=float)
        states = np.zeros((n_steps, 5), dtype=float)
        refs = np.zeros((n_steps, 3), dtype=float)
        ref_ctrls_log = np.zeros((n_steps, 2), dtype=float)
        d_true_log = np.zeros((n_steps, 3), dtype=float)
        d_hat_log = np.zeros((n_steps, 3), dtype=float)
        margin_log = np.zeros(n_steps, dtype=float)
        innov_log = np.zeros(n_steps, dtype=float)
        obs_traj = np.zeros((n_steps, n_obs, 3), dtype=float)
        obs_vel = np.zeros((n_steps, n_obs, 2), dtype=float)
        pred_xy_log: np.ndarray | None = None
    else:
        d_true_log = np.zeros((n_steps, 3), dtype=float)
        d_hat_log = np.zeros((n_steps, 3), dtype=float)

    global_min_clear = float("inf")

    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = scen.trajectory.horizon(t, dt, n_horizon)
        snaps = scen.obstacle_snapshots(t)

        if n_obs > 0:
            c_step = float("inf")
            for j, obs in enumerate(snaps):
                clear_j = float(np.linalg.norm(z[:2] - obs.pos)) - (params.body_radius + obs.radius)
                c_step = min(c_step, clear_j)
                if record_traces:
                    obs_traj[k, j, 0] = obs.pos[0]
                    obs_traj[k, j, 1] = obs.pos[1]
                    obs_traj[k, j, 2] = obs.radius
                    obs_vel[k, j] = obs.vel
            min_clear_ts[k] = c_step
            global_min_clear = min(global_min_clear, c_step)

        z_meas = z.copy()
        if np.any(scen.noise_std > 0.0):
            z_meas += rng.normal(0.0, scen.noise_std)
            z_meas[2] = float(wrap_angle(z_meas[2]))

        out = controller.compute(z_meas, ref_poses, ref_ctrls, obstacles=snaps)
        d_true = scen.disturbance_at(t)

        pos_err[k] = float(np.linalg.norm(z[:2] - ref_poses[0, :2]))
        ctrls[k] = out.u
        solve_ms[k] = float(out.solve_time_ms)
        feasible[k] = bool(out.feasible)
        max_slacks[k] = float(out.max_slack)
        d_true_log[k] = d_true
        if out.d_hat is not None:
            d_hat_log[k] = out.d_hat

        if record_traces:
            ts[k] = t
            states[k] = z
            refs[k] = ref_poses[0]
            ref_ctrls_log[k] = ref_ctrls[0]
            margin_k, innov_k = _read_eso_diagnostics(controller)
            margin_log[k] = margin_k
            innov_log[k] = innov_k
            if out.pred_traj is not None:
                if pred_xy_log is None:
                    pred_xy_log = np.zeros((n_steps, out.pred_traj.shape[0], 2), dtype=np.float32)
                pred_xy_log[k] = out.pred_traj[:, :2].astype(np.float32)

        z = rk4_step_perturbed(z, out.u, dt, params, d=d_true)

    # Check post-final-step clearance as well
    if n_obs > 0:
        snaps_end = scen.obstacle_snapshots(n_steps * dt)
        for obs in snaps_end:
            clear_end = float(np.linalg.norm(z[:2] - obs.pos)) - (params.body_radius + obs.radius)
            global_min_clear = min(global_min_clear, clear_end)

    ss_idx = int(round(2.5 / dt))
    rmse_ss_cm = float(np.sqrt(np.mean(pos_err[ss_idx:] ** 2)) * 100.0)
    max_err_ss_cm = float(np.max(pos_err[ss_idx:]) * 100.0)
    has_obs = n_obs > 0
    min_clear_val = float(global_min_clear) if has_obs else float("nan")
    collision = int(has_obs and global_min_clear <= 0.0)
    feasible_rate = float(np.mean(feasible))
    tv_u = float(np.mean(np.abs(np.diff(ctrls, axis=0))))

    d_idx = int(round(1.0 / dt))
    d_err = d_true_log[d_idx:] - d_hat_log[d_idx:]
    d_rmses = np.sqrt(np.mean(d_err ** 2, axis=0))

    result = {
        "metrics": {
            "scenario": scenario_id,
            "seed": int(seed),
            "rmse_ss_cm": rmse_ss_cm,
            "max_err_ss_cm": max_err_ss_cm,
            "collision": collision,
            "min_clearance_m": min_clear_val,
            "feasible_rate": feasible_rate,
            "mean_ms": float(np.mean(solve_ms)),
            "p99_ms": float(np.percentile(solve_ms, 99)),
            "tv_u": tv_u,
            "max_slack_m": float(np.max(max_slacks)),
        },
        "d_rmses": d_rmses,
    }

    if record_traces:
        result["traces"] = {
            "t": ts,
            "refs": refs,
            "ref_ctrls": ref_ctrls_log,
            "d_true": d_true_log,
            "obs_traj": obs_traj,
            "obs_vel": obs_vel,
            "states": states,
            "ctrls": ctrls,
            "pos_err": pos_err,
            "min_clear": min_clear_ts,
            "feasible": feasible,
            "solve_ms": solve_ms,
            "d_hat": d_hat_log,
            "max_slack": max_slacks,
            "safety_margin": margin_log,
            "innov_norm": innov_log,
            "pred_xy": pred_xy_log,
        }
    return result


def _run_ablation_task(args: tuple[str, str, int, float]) -> dict:
    """Worker entrypoint for one Monte Carlo ablation trial."""
    scenario_id, ctrl_name, seed, dt = args
    ctrl = _get_cached_controller(ctrl_name, dt)
    out = simulate_rollout(ctrl, scenario_id=scenario_id, seed=seed, dt=dt, randomize=True, record_traces=False)
    row = out["metrics"]
    row["controller"] = ctrl_name
    return row


def _run_canonical_task(args: tuple[str, str, str, float]) -> tuple[str, str, str, dict, dict]:
    """Worker entrypoint for one deterministic canonical rollout trace."""
    scenario_id, ctrl_name, ctrl_slug, dt = args
    ctrl = _get_cached_controller(ctrl_name, dt)
    out = simulate_rollout(ctrl, scenario_id=scenario_id, seed=0, dt=dt, randomize=False, record_traces=True)
    return scenario_id, ctrl_name, ctrl_slug, out["metrics"], out["traces"]


def _run_pareto_task(args: tuple[float, int, float]) -> tuple[float, dict, np.ndarray]:
    """Worker entrypoint for one ESO bandwidth Pareto evaluation."""
    omega_o, seed, dt = args
    params = RobotParams()
    ctrl = ESOCBFLTVMPCController(dt=dt, horizon=16, params=params, omega_o=omega_o, max_obstacles=6)
    out = simulate_rollout(
        ctrl,
        scenario_id="S1_disturbed_tracking",
        seed=seed,
        dt=dt,
        randomize=True,
        record_traces=False,
        params=params,
    )
    return omega_o, out["metrics"], out["d_rmses"]


def _aggregate_summary(trial_rows: list[dict]) -> list[dict]:
    """Aggregate per-trial metrics into summary statistics ordered by scenario & controller."""
    ctrl_order = [name for name, _ in ABLATION_CONTROLLERS]
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in trial_rows:
        grouped.setdefault((row["scenario"], row["controller"]), []).append(row)

    summary_rows: list[dict] = []
    for scen_id in ALL_SCENARIO_IDS:
        for ctrl_name in ctrl_order:
            items = grouped.get((scen_id, ctrl_name), [])
            if not items:
                continue
            rmses = np.array([r["rmse_ss_cm"] for r in items], dtype=float)
            max_errs = np.array([r["max_err_ss_cm"] for r in items], dtype=float)
            colls = np.array([r["collision"] for r in items], dtype=int)
            clears = np.array([r["min_clearance_m"] for r in items], dtype=float)
            feas = np.array([r["feasible_rate"] * 100.0 for r in items], dtype=float)
            mean_ms = np.array([r["mean_ms"] for r in items], dtype=float)
            p99_ms = np.array([r["p99_ms"] for r in items], dtype=float)
            tv_u = np.array([r["tv_u"] for r in items], dtype=float)
            slacks = np.array([r["max_slack_m"] for r in items], dtype=float)

            finite_clears = clears[np.isfinite(clears)]
            has_clear = len(finite_clears) > 0

            summary_rows.append(
                {
                    "scenario": scen_id,
                    "controller": ctrl_name,
                    "n_trials": len(items),
                    "rmse_ss_cm_mean": round(float(np.mean(rmses)), 3),
                    "rmse_ss_cm_std": round(float(np.std(rmses)), 3),
                    "max_err_ss_cm_mean": round(float(np.mean(max_errs)), 3),
                    "max_err_ss_cm_std": round(float(np.std(max_errs)), 3),
                    "collision_count": int(np.sum(colls)),
                    "collision_rate_pct": round(float(100.0 * np.mean(colls)), 2),
                    "min_clearance_m_mean": round(float(np.mean(finite_clears)), 4) if has_clear else np.nan,
                    "min_clearance_m_min": round(float(np.min(finite_clears)), 4) if has_clear else np.nan,
                    "min_clearance_m_std": round(float(np.std(finite_clears)), 4) if has_clear else np.nan,
                    "feasible_rate_pct_mean": round(float(np.mean(feas)), 2),
                    "feasible_rate_pct_min": round(float(np.min(feas)), 2),
                    "mean_ms_mean": round(float(np.mean(mean_ms)), 3),
                    "p99_ms_mean": round(float(np.mean(p99_ms)), 3),
                    "p99_ms_median": round(float(np.median(p99_ms)), 3),
                    "tv_u_mean": round(float(np.mean(tv_u)), 5),
                    "tv_u_std": round(float(np.std(tv_u)), 5),
                    "max_slack_m_mean": round(float(np.mean(slacks)), 5),
                    "max_slack_m_max": round(float(np.max(slacks)), 5),
                }
            )
    return summary_rows


def _print_ablation_summary(summary_rows: list[dict]) -> None:
    print("\n================ Phase 2 Monte Carlo Ablation Summary ================")
    header = (
        f"{'Scenario':<22} | {'Controller':<19} | {'N':>2} | {'SS-RMSE [cm]':>14} | "
        f"{'Coll%':>6} | {'MinClr[m]':>9} | {'Feas%':>6} | {'P99[ms]':>7}"
    )
    print(header)
    print("-" * len(header))
    prev_scen = None
    for r in summary_rows:
        if prev_scen is not None and r["scenario"] != prev_scen:
            print("-" * len(header))
        prev_scen = r["scenario"]
        rmse_str = f"{r['rmse_ss_cm_mean']:5.2f} +/- {r['rmse_ss_cm_std']:4.2f}"
        clr_val = r["min_clearance_m_mean"]
        clr_str = "   N/A   " if (clr_val is None or np.isnan(clr_val)) else f"{clr_val:>8.3f}m"
        print(
            f"{r['scenario']:<22} | {r['controller']:<19} | {r['n_trials']:>2} | {rmse_str:>14} | "
            f"{r['collision_rate_pct']:>5.1f}% | {clr_str:>9} | "
            f"{r['feasible_rate_pct_mean']:>5.1f}% | {r['p99_ms_mean']:>6.2f}"
        )


def run_ablation_suite(
    trials: int,
    casadi_trials: int | None,
    workers: int,
    dt: float,
    dirs: ExperimentDirs,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    controllers: list[str] | None = None,
) -> list[dict]:
    """Execute Monte Carlo ablation across selected scenarios, seeds, and controllers."""
    n_casadi = trials if casadi_trials is None else min(trials, casadi_trials)
    active_scenarios = list(scenarios) if scenarios else list(ALL_SCENARIO_IDS)
    active_ctrls = [
        (name, slug)
        for name, slug in ABLATION_CONTROLLERS
        if not controllers or name in controllers or slug in controllers
    ]
    if not active_ctrls:
        raise ValueError(f"No matching controllers for filter: {controllers}")

    # Schedule heavy CasADi IPOPT tasks first (LPT scheduling) to minimize wall-clock makespan
    heavy_tasks: list[tuple[str, str, int, float]] = []
    light_tasks: list[tuple[str, str, int, float]] = []
    for scen_id in active_scenarios:
        for ctrl_name, _ in active_ctrls:
            if seeds is not None:
                seed_list = list(seeds)
            else:
                n_t = n_casadi if ctrl_name in CASADI_CTRL_NAMES else trials
                seed_list = list(range(n_t))
            for seed in seed_list:
                task = (scen_id, ctrl_name, seed, dt)
                if ctrl_name in CASADI_CTRL_NAMES:
                    heavy_tasks.append(task)
                else:
                    light_tasks.append(task)

    all_tasks = heavy_tasks + light_tasks
    total = len(all_tasks)
    print(
        f"[1/3] Running Monte Carlo ablation: {total} rollouts "
        f"(trials={trials}, casadi_trials={n_casadi}, workers={workers})..."
    )
    t0 = time.perf_counter()
    trial_rows: list[dict] = []

    if workers <= 1:
        _init_worker()
        for idx, task in enumerate(all_tasks, 1):
            trial_rows.append(_run_ablation_task(task))
            if idx % max(1, total // 10) == 0 or idx == total:
                elapsed = time.perf_counter() - t0
                print(f"      Progress: {idx:>4}/{total} ({100.0 * idx / total:5.1f}%) | {elapsed:6.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futures = [pool.submit(_run_ablation_task, task) for task in all_tasks]
            done = 0
            step_print = max(1, total // 10)
            for fut in as_completed(futures):
                trial_rows.append(fut.result())
                done += 1
                if done % step_print == 0 or done == total:
                    elapsed = time.perf_counter() - t0
                    print(f"      Progress: {done:>4}/{total} ({100.0 * done / total:5.1f}%) | {elapsed:6.1f}s")

    # Sort deterministically
    scen_rank = {s: i for i, s in enumerate(ALL_SCENARIO_IDS)}
    ctrl_rank = {name: i for i, (name, _) in enumerate(ABLATION_CONTROLLERS)}
    trial_rows.sort(key=lambda r: (scen_rank[r["scenario"]], ctrl_rank[r["controller"]], r["seed"]))

    # Export per-trial CSV
    tables_dir = dirs.ensure_tables()
    trials_csv = tables_dir / "ablation_trials.csv"
    trial_cols = [
        "scenario",
        "controller",
        "seed",
        "rmse_ss_cm",
        "max_err_ss_cm",
        "collision",
        "min_clearance_m",
        "feasible_rate",
        "mean_ms",
        "p99_ms",
        "tv_u",
        "max_slack_m",
    ]
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=trial_cols)
        writer.writeheader()
        for r in trial_rows:
            out_r = dict(r)
            out_r["rmse_ss_cm"] = round(r["rmse_ss_cm"], 4)
            out_r["max_err_ss_cm"] = round(r["max_err_ss_cm"], 4)
            out_r["min_clearance_m"] = "" if np.isnan(r["min_clearance_m"]) else round(r["min_clearance_m"], 5)
            out_r["feasible_rate"] = round(r["feasible_rate"], 5)
            out_r["mean_ms"] = round(r["mean_ms"], 4)
            out_r["p99_ms"] = round(r["p99_ms"], 4)
            out_r["tv_u"] = round(r["tv_u"], 6)
            out_r["max_slack_m"] = round(r["max_slack_m"], 6)
            writer.writerow(out_r)

    # Aggregate & export summary CSV
    summary_rows = _aggregate_summary(trial_rows)
    summary_csv = tables_dir / "ablation_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        for r in summary_rows:
            out_r = {k: ("" if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            writer.writerow(out_r)

    _print_ablation_summary(summary_rows)
    print(f"Saved per-trial CSV : {trials_csv}")
    print(f"Saved summary CSV   : {summary_csv}")
    return summary_rows


def run_eso_pareto_sweep(pareto_seeds: int, workers: int, dt: float, dirs: ExperimentDirs) -> None:
    """Sweep ESO bandwidth omega_o in [4..32] rad/s under sensor noise on S1_disturbed_tracking."""
    tasks = [(w, seed, dt) for w in PARETO_OMEGA_VALUES for seed in range(pareto_seeds)]
    print(
        f"\n[2/3] Running ESO bandwidth Pareto sweep "
        f"(omega_o={PARETO_OMEGA_VALUES}, {pareto_seeds} seeds each -> {len(tasks)} runs)..."
    )
    t0 = time.perf_counter()
    raw_by_w: dict[float, list[tuple[dict, np.ndarray]]] = {w: [] for w in PARETO_OMEGA_VALUES}

    if workers <= 1:
        _init_worker()
        for task in tasks:
            w, m, d_rmses = _run_pareto_task(task)
            raw_by_w[w].append((m, d_rmses))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futures = [pool.submit(_run_pareto_task, task) for task in tasks]
            for fut in as_completed(futures):
                w, m, d_rmses = fut.result()
                raw_by_w[w].append((m, d_rmses))

    pareto_rows = []
    print("\n================ ESO Bandwidth Pareto Sweep (S1, Realistic Noise) ================")
    print(f"{'omega_o [rad/s]':>15} | {'SS-RMSE [cm]':>14} | {'TV(u)':>12} | {'d_v RMSE':>9} | {'d_w RMSE':>9} | {'d_y RMSE':>9}")
    print("-" * 82)
    for w in PARETO_OMEGA_VALUES:
        entries = raw_by_w[w]
        rmses = np.array([m["rmse_ss_cm"] for m, _ in entries], dtype=float)
        max_errs = np.array([m["max_err_ss_cm"] for m, _ in entries], dtype=float)
        tvs = np.array([m["tv_u"] for m, _ in entries], dtype=float)
        ms_arr = np.array([m["mean_ms"] for m, _ in entries], dtype=float)
        d_mat = np.array([dr for _, dr in entries], dtype=float)

        row = {
            "omega_o": w,
            "n_seeds": len(entries),
            "rmse_ss_cm_mean": round(float(np.mean(rmses)), 4),
            "rmse_ss_cm_std": round(float(np.std(rmses)), 4),
            "max_err_ss_cm_mean": round(float(np.mean(max_errs)), 4),
            "tv_u_mean": round(float(np.mean(tvs)), 6),
            "tv_u_std": round(float(np.std(tvs)), 6),
            "d_v_rmse": round(float(np.mean(d_mat[:, 0])), 4),
            "d_omega_rmse": round(float(np.mean(d_mat[:, 1])), 4),
            "d_y_rmse": round(float(np.mean(d_mat[:, 2])), 4),
            "mean_ms": round(float(np.mean(ms_arr)), 4),
        }
        pareto_rows.append(row)
        print(
            f"{w:>15.1f} | {row['rmse_ss_cm_mean']:5.2f} +/- {row['rmse_ss_cm_std']:4.2f} | "
            f"{row['tv_u_mean']:12.5f} | {row['d_v_rmse']:9.4f} | {row['d_omega_rmse']:9.4f} | {row['d_y_rmse']:9.4f}"
        )

    csv_path = dirs.ensure_tables() / "eso_bandwidth_pareto.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pareto_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pareto_rows)

    print(f"Saved ESO Pareto CSV ({time.perf_counter() - t0:.1f}s): {csv_path}")


def run_canonical_traces(workers: int, dt: float, dirs: ExperimentDirs) -> None:
    """Save deterministic canonical traces (randomize=False) across S1..S4 for all 6 controllers."""
    tasks = [
        (scen_id, ctrl_name, ctrl_slug, dt)
        for scen_id in ALL_SCENARIO_IDS
        for ctrl_name, ctrl_slug in CANONICAL_CONTROLLERS
    ]
    print(f"\n[3/3] Recording deterministic canonical rollout traces ({len(tasks)} runs, including CasADi vs OSQP)...")
    t0 = time.perf_counter()

    results: list[tuple[str, str, str, dict, dict]] = []
    if workers <= 1:
        _init_worker()
        for task in tasks:
            results.append(_run_canonical_task(task))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), initializer=_init_worker) as pool:
            futures = [pool.submit(_run_canonical_task, task) for task in tasks]
            for fut in as_completed(futures):
                results.append(fut.result())

    params = RobotParams()
    payload: dict[str, np.ndarray] = {
        "dt": np.array(dt, dtype=float),
        "body_radius": np.array(params.body_radius, dtype=float),
        "scenario_ids": np.asarray(ALL_SCENARIO_IDS, dtype=str),
        "controller_names": np.asarray([n for n, _ in CANONICAL_CONTROLLERS], dtype=str),
        "controller_slugs": np.asarray([s for _, s in CANONICAL_CONTROLLERS], dtype=str),
    }

    saved_shared: set[str] = set()
    for scen_id, ctrl_name, ctrl_slug, _metrics, tr in results:
        if scen_id not in saved_shared:
            payload[f"{scen_id}__t"] = tr["t"]
            payload[f"{scen_id}__refs"] = tr["refs"]
            payload[f"{scen_id}__ref_ctrls"] = tr["ref_ctrls"]
            payload[f"{scen_id}__d_true"] = tr["d_true"]
            payload[f"{scen_id}__obs_traj"] = tr["obs_traj"]
            payload[f"{scen_id}__obs_vel"] = tr["obs_vel"]
            saved_shared.add(scen_id)

        for field in (
            "states",
            "ctrls",
            "pos_err",
            "min_clear",
            "feasible",
            "solve_ms",
            "d_hat",
            "max_slack",
            "safety_margin",
            "innov_norm",
        ):
            payload[f"{scen_id}__{ctrl_slug}__{field}"] = tr[field]

        if tr["pred_xy"] is not None:
            payload[f"{scen_id}__{ctrl_slug}__pred_xy"] = tr["pred_xy"]

    npz_path = dirs.ensure_data() / "canonical_traces.npz"
    np.savez_compressed(npz_path, **payload)
    print(f"Saved canonical traces NPZ ({time.perf_counter() - t0:.1f}s): {npz_path}")


def main() -> None:
    default_workers = min(4, max(1, (os.cpu_count() or 2) - 1))
    parser = argparse.ArgumentParser(description="Run Phase 2 Monte Carlo ablation, ESO Pareto sweep & canonical traces.")
    parser.add_argument("--trials", type=int, default=50, help="Number of Monte Carlo seeds (0..trials-1) per scenario.")
    parser.add_argument(
        "--casadi-trials",
        type=int,
        default=None,
        help="Optional override trial count for CasADi IPOPT baselines (default: match --trials).",
    )
    parser.add_argument("--scenarios", nargs="+", choices=ALL_SCENARIO_IDS, default=None, help="Optional subset of scenarios (L1/L2 fast debug).")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional explicit seed list (e.g. --seeds 0 12 31).")
    parser.add_argument("--controllers", nargs="+", default=None, help="Optional subset of controller names or slugs.")
    parser.add_argument("--workers", type=int, default=default_workers, help="Parallel worker processes.")
    parser.add_argument("--pareto-seeds", type=int, default=10, help="Seeds averaged per omega_o in ESO Pareto sweep.")
    parser.add_argument("--dt", type=float, default=0.05, help="Control sample period [s].")
    parser.add_argument("--exp-name", type=str, default="phase2_frozen", help="Experiment subfolder under outputs/.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional explicit experiment directory override.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip Monte Carlo ablation trials.")
    parser.add_argument("--skip-pareto", action="store_true", help="Skip ESO bandwidth Pareto sweep.")
    parser.add_argument("--skip-canonical", action="store_true", help="Skip deterministic canonical trace recording.")
    args = parser.parse_args()

    dirs = resolve_experiment_dirs(args.exp_name, out_dir=args.out_dir)
    t_total = time.perf_counter()

    if not args.skip_ablation:
        run_ablation_suite(
            trials=args.trials,
            casadi_trials=args.casadi_trials,
            workers=args.workers,
            dt=args.dt,
            dirs=dirs,
            scenarios=args.scenarios,
            seeds=args.seeds,
            controllers=args.controllers,
        )
    if not args.skip_pareto:
        run_eso_pareto_sweep(
            pareto_seeds=args.pareto_seeds,
            workers=args.workers,
            dt=args.dt,
            dirs=dirs,
        )
    if not args.skip_canonical:
        run_canonical_traces(
            workers=args.workers,
            dt=args.dt,
            dirs=dirs,
        )

    print(f"\nAll requested Phase 2 ablation tasks completed in {time.perf_counter() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
