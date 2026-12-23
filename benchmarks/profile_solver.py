"""Continuous 2000-step solver latency profiler comparing CasADi/IPOPT vs sparse OSQP.

Profiles closed-loop per-step solve latency across realistic disturbed + dynamic-obstacle
scenarios for:
  1. Pure-NMPC (CasADi/IPOPT, hard obs)
  2. ESO-CBF-NMPC (CasADi/IPOPT, soft D-CBF)
  3. ESO-CBF-LTV-MPC (OSQP, soft D-CBF)

Exports (under outputs/<exp_name>/, default phase2_frozen):
  - data/solver_profile.npz            (raw per-step latency & feasibility arrays)
  - tables/solver_profile_summary.csv  (Mean, Median, P95, P99, Max ms & speedup factors)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.output_layout import resolve_experiment_dirs
from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.scenarios import build_scenario
from controllers.baselines import PureNMPCController
from controllers.eso_cbf_nmpc_casadi import ESOCBFNMPCController
from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController


SOLVER_SPECS = [
    ("pure_nmpc", "Pure-NMPC (CasADi/IPOPT, hard obs)"),
    ("eso_cbf_nmpc", "ESO-CBF-NMPC (CasADi/IPOPT, soft D-CBF)"),
    ("eso_cbf_osqp", "ESO-CBF-LTV-MPC (OSQP, soft D-CBF)"),
]

# Obstacle-rich disturbed scenario cycle (5 segments x 400 steps = 2000 steps by default)
SCENARIO_SCHEDULE = [
    ("S3_dynamic_crossing", 0, False),
    ("S4_extreme_stress", 0, False),
    ("S2_slip_corridor", 0, False),
    ("S3_dynamic_crossing", 1, True),
    ("S1_disturbed_tracking", 0, False),
]


def _make_controller(key: str, dt: float, params: RobotParams, max_obstacles: int = 6):
    """Construct each solver with identical horizon (N=16) and obstacle slots (M=6) for fair profiling."""
    if key == "pure_nmpc":
        return PureNMPCController(dt=dt, horizon=16, params=params, max_obstacles=max_obstacles)
    if key == "eso_cbf_nmpc":
        return ESOCBFNMPCController(dt=dt, horizon=16, params=params, max_obstacles=max_obstacles)
    if key == "eso_cbf_osqp":
        return ESOCBFLTVMPCController(dt=dt, horizon=16, params=params, max_obstacles=max_obstacles)
    raise ValueError(f"Unknown solver key: {key}")


def _warmup_solver(controller, dt: float, n_warmup: int = 3) -> None:
    """Run a few throwaway calls before timing so one-time initialization does not skew stats."""
    scen = build_scenario("S3_dynamic_crossing", seed=0, randomize=False)
    controller.reset()
    n_h = int(getattr(controller, "N", 20))
    p0 = scen.trajectory.sample(0.0)
    z = np.array([p0.x, p0.y, p0.theta, 0.0, 0.0], dtype=float)
    for k in range(n_warmup):
        t = k * dt
        rp, rc = scen.trajectory.horizon(t, dt, n_h)
        snaps = scen.obstacle_snapshots(t)
        controller.compute(z, rp, rc, obstacles=snaps)
    controller.reset()


def profile_single_solver(
    key: str,
    n_steps: int,
    dt: float,
    params: RobotParams,
    segment_steps: int = 400,
    max_obstacles: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run continuous closed-loop stepping across disturbed + dynamic obstacle scenarios."""
    ctrl = _make_controller(key, dt=dt, params=params, max_obstacles=max_obstacles)
    _warmup_solver(ctrl, dt=dt, n_warmup=3)

    n_h = int(getattr(ctrl, "N", 20))
    latencies_ms = np.zeros(n_steps, dtype=float)
    feasible_flags = np.zeros(n_steps, dtype=bool)
    step_scenarios: list[str] = []

    step_idx = 0
    seg_idx = 0
    while step_idx < n_steps:
        base_scen_id, base_seed, base_rand = SCENARIO_SCHEDULE[seg_idx % len(SCENARIO_SCHEDULE)]
        cycle_num = seg_idx // len(SCENARIO_SCHEDULE)
        seed = base_seed + 10 * cycle_num
        randomize = base_rand or (cycle_num > 0)
        scen = build_scenario(base_scen_id, seed=seed, randomize=randomize)
        rng = np.random.default_rng(seed + 999)

        ctrl.reset()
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

        max_seg_k = min(segment_steps, int(round(scen.duration / dt)), n_steps - step_idx)
        for k in range(max_seg_k):
            t = k * dt
            ref_poses, ref_ctrls = scen.trajectory.horizon(t, dt, n_h)
            snaps = scen.obstacle_snapshots(t)

            z_meas = z.copy()
            if np.any(scen.noise_std > 0.0):
                z_meas += rng.normal(0.0, scen.noise_std)
                z_meas[2] = float(wrap_angle(z_meas[2]))

            out = ctrl.compute(z_meas, ref_poses, ref_ctrls, obstacles=snaps)
            latencies_ms[step_idx] = float(out.solve_time_ms)
            feasible_flags[step_idx] = bool(out.feasible)
            step_scenarios.append(base_scen_id)

            d_true = scen.disturbance_at(t)
            z = rk4_step_perturbed(z, out.u, dt, params, d=d_true)
            step_idx += 1

        seg_idx += 1

    return latencies_ms, feasible_flags, step_scenarios


def summarize_latencies(lat_ms: np.ndarray, feasible: np.ndarray) -> dict[str, float]:
    """Compute core latency percentiles and feasibility rate."""
    return {
        "n_steps": int(len(lat_ms)),
        "mean_ms": float(np.mean(lat_ms)),
        "median_ms": float(np.median(lat_ms)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "max_ms": float(np.max(lat_ms)),
        "feasible_rate_pct": float(100.0 * np.mean(feasible)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile solver latency across 2000 closed-loop steps.")
    parser.add_argument("--steps", type=int, default=2000, help="Total continuous control steps per solver.")
    parser.add_argument("--dt", type=float, default=0.05, help="Control sample period [s].")
    parser.add_argument("--max-obstacles", type=int, default=6, help="Fixed active obstacle slots M for all solvers.")
    parser.add_argument("--exp-name", type=str, default="phase2_frozen", help="Experiment subfolder under outputs/.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional explicit experiment directory override.")
    args = parser.parse_args()

    dirs = resolve_experiment_dirs(args.exp_name, out_dir=args.out_dir)

    params = RobotParams()
    results_ms: dict[str, np.ndarray] = {}
    results_feas: dict[str, np.ndarray] = {}
    step_scenarios: list[str] = []

    print(
        f"Running {args.steps}-step continuous closed-loop solver profiler "
        f"(dt={args.dt:.3f}s, M={args.max_obstacles})..."
    )
    for key, label in SOLVER_SPECS:
        print(f"  -> Profiling {label} ...")
        lat_ms, feas, scens = profile_single_solver(
            key=key,
            n_steps=args.steps,
            dt=args.dt,
            params=params,
            max_obstacles=args.max_obstacles,
        )
        results_ms[key] = lat_ms
        results_feas[key] = feas
        step_scenarios = scens

    stats = {key: summarize_latencies(results_ms[key], results_feas[key]) for key, _ in SOLVER_SPECS}
    pure_mean = max(stats["pure_nmpc"]["mean_ms"], 1e-9)
    esocbf_mean = max(stats["eso_cbf_nmpc"]["mean_ms"], 1e-9)
    esocbf_p99 = max(stats["eso_cbf_nmpc"]["p99_ms"], 1e-9)

    rows = []
    for key, label in SOLVER_SPECS:
        st = stats[key]
        row = {
            "solver_key": key,
            "solver": label,
            "n_steps": st["n_steps"],
            "mean_ms": round(st["mean_ms"], 4),
            "median_ms": round(st["median_ms"], 4),
            "p95_ms": round(st["p95_ms"], 4),
            "p99_ms": round(st["p99_ms"], 4),
            "max_ms": round(st["max_ms"], 4),
            "feasible_rate_pct": round(st["feasible_rate_pct"], 2),
            "speedup_vs_pure_mean": round(pure_mean / max(st["mean_ms"], 1e-9), 2),
            "speedup_vs_esocbf_mean": round(esocbf_mean / max(st["mean_ms"], 1e-9), 2),
            "speedup_vs_esocbf_p99": round(esocbf_p99 / max(st["p99_ms"], 1e-9), 2),
            "max_rate_hz_p99": round(1000.0 / max(st["p99_ms"], 1e-9), 1),
        }
        rows.append(row)

    # Save raw latency arrays (.npz)
    npz_path = dirs.ensure_data() / "solver_profile.npz"
    np.savez_compressed(
        npz_path,
        pure_nmpc_ms=results_ms["pure_nmpc"],
        eso_cbf_nmpc_ms=results_ms["eso_cbf_nmpc"],
        eso_cbf_osqp_ms=results_ms["eso_cbf_osqp"],
        pure_nmpc_feasible=results_feas["pure_nmpc"],
        eso_cbf_nmpc_feasible=results_feas["eso_cbf_nmpc"],
        eso_cbf_osqp_feasible=results_feas["eso_cbf_osqp"],
        step_scenario=np.asarray(step_scenarios, dtype=str),
        solver_keys=np.asarray([k for k, _ in SOLVER_SPECS], dtype=str),
        solver_labels=np.asarray([lbl for _, lbl in SOLVER_SPECS], dtype=str),
        dt=float(args.dt),
        n_steps=int(args.steps),
        max_obstacles=int(args.max_obstacles),
    )

    # Save summary table (.csv)
    csv_path = dirs.ensure_tables() / "solver_profile_summary.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Print formatted terminal report
    print(f"\n================ Solver Latency Profile ({args.steps} Continuous Steps) ================")
    header = (
        f"{'Solver':<40} | {'Mean':>7} | {'Med':>7} | {'P95':>7} | {'P99':>7} | {'Max':>7} | "
        f"{'Feas%':>6} | {'Speedup(Mean)':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['solver']:<40} | {r['mean_ms']:>6.2f}ms| {r['median_ms']:>6.2f}ms| "
            f"{r['p95_ms']:>6.2f}ms| {r['p99_ms']:>6.2f}ms| {r['max_ms']:>6.2f}ms| "
            f"{r['feasible_rate_pct']:>5.1f}% | {r['speedup_vs_esocbf_mean']:>11.1f}x"
        )

    osqp_row = rows[-1]
    print(
        f"\nOSQP Speedup over Pure-NMPC (IPOPT)    : {osqp_row['speedup_vs_pure_mean']:.1f}x (Mean)"
    )
    print(
        f"OSQP Speedup over ESO-CBF-NMPC (IPOPT) : {osqp_row['speedup_vs_esocbf_mean']:.1f}x (Mean), "
        f"{osqp_row['speedup_vs_esocbf_p99']:.1f}x (P99) -> {osqp_row['max_rate_hz_p99']:.0f} Hz P99 rate"
    )
    print(f"\nSaved raw arrays : {npz_path}")
    print(f"Saved summary CSV: {csv_path}")


if __name__ == "__main__":
    main()
