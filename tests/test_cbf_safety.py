"""Automated verification tests for ESO-CBF-MPC disturbance rejection, 0-collision safety, and <5ms OSQP speed."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.scenarios import build_scenario
from sim_core.trajectories import FigureEightTrajectory
from controllers.baselines import PureNMPCController
from controllers.eso_cbf_nmpc_casadi import ESOCBFNMPCController
from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController


def _simulate_scenario(controller, scenario, dt: float = 0.05, horizon: int = 20, params: RobotParams | None = None):
    params = params or RobotParams()
    controller.reset()
    rng = np.random.default_rng(scenario.seed + 999)

    p0 = scenario.trajectory.sample(0.0)
    z = np.array(
        [
            p0.x + scenario.init_offset[0],
            p0.y + scenario.init_offset[1],
            wrap_angle(p0.theta + scenario.init_offset[2]),
            0.0,
            0.0,
        ],
        dtype=float,
    )
    n_steps = int(round(scenario.duration / dt))
    pos_errs = np.zeros(n_steps)
    solve_ms = np.zeros(n_steps)
    min_clearance = float("inf")
    infeasible_count = 0

    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = scenario.trajectory.horizon(t, dt, horizon)
        snaps = scenario.obstacle_snapshots(t)

        # True obstacle surface clearance before stepping
        for obs in snaps:
            clear = float(np.linalg.norm(z[:2] - obs.pos)) - (params.body_radius + obs.radius)
            min_clearance = min(min_clearance, clear)

        z_meas = z.copy()
        if np.any(scenario.noise_std > 0.0):
            z_meas += rng.normal(0.0, scenario.noise_std)
            z_meas[2] = float(wrap_angle(z_meas[2]))

        out = controller.compute(z_meas, ref_poses, ref_ctrls, obstacles=snaps)
        if not out.feasible:
            infeasible_count += 1
        pos_errs[k] = float(np.linalg.norm(z[:2] - ref_poses[0, :2]))
        solve_ms[k] = out.solve_time_ms

        d_true = scenario.disturbance_at(t)
        z = rk4_step_perturbed(z, out.u, dt, params, d=d_true)

    ss_idx = int(round(2.5 / dt))
    return {
        "rmse_ss": float(np.sqrt(np.mean(pos_errs[ss_idx:] ** 2))),
        "max_err_ss": float(np.max(pos_errs[ss_idx:])),
        "min_clearance": min_clearance,
        "feasible_rate": 1.0 - infeasible_count / n_steps,
        "mean_ms": float(np.mean(solve_ms)),
        "p99_ms": float(np.percentile(solve_ms, 99)),
    }


def test_eso_osqp_reduces_disturbed_rmse_by_over_40_percent_vs_pure_nmpc() -> None:
    """STAR Core Metric 1: Under strong matched + unmatched disturbances, RMSE drops >= 40% vs Pure-NMPC."""
    dt = 0.05
    horizon = 20
    params = RobotParams()
    scen = build_scenario("S1_disturbed_tracking", seed=0, randomize=False)

    pure = PureNMPCController(dt=dt, horizon=horizon, params=params, max_obstacles=0)
    eso_osqp = ESOCBFLTVMPCController(dt=dt, horizon=horizon, params=params, max_obstacles=6)

    res_pure = _simulate_scenario(pure, scen, dt=dt, horizon=horizon, params=params)
    res_eso = _simulate_scenario(eso_osqp, scen, dt=dt, horizon=horizon, params=params)

    reduction = 1.0 - res_eso["rmse_ss"] / res_pure["rmse_ss"]
    assert reduction >= 0.40, (
        f"Expected >= 40% RMSE reduction, got {reduction*100:.1f}% "
        f"(Pure={res_pure['rmse_ss']*100:.2f}cm, ESO-OSQP={res_eso['rmse_ss']*100:.2f}cm)"
    )
    assert res_eso["feasible_rate"] == 1.0


def test_casadi_and_osqp_eso_cbf_both_safe_on_dynamic_crossing() -> None:
    """Verify both CasADi nonlinear prototype and fast OSQP LTV-MPC achieve 0 collisions & 100% feasibility."""
    dt = 0.05
    horizon = 16
    params = RobotParams()
    scen = build_scenario("S3_dynamic_crossing", seed=0, randomize=False)

    casadi_ctrl = ESOCBFNMPCController(dt=dt, horizon=horizon, params=params, max_obstacles=6)
    osqp_ctrl = ESOCBFLTVMPCController(dt=dt, horizon=horizon, params=params, max_obstacles=6)

    res_ca = _simulate_scenario(casadi_ctrl, scen, dt=dt, horizon=horizon, params=params)
    res_osqp = _simulate_scenario(osqp_ctrl, scen, dt=dt, horizon=horizon, params=params)

    assert res_ca["min_clearance"] > 0.0, f"CasADi ESO-CBF collided: min_clear={res_ca['min_clearance']:.4f}"
    assert res_osqp["min_clearance"] > 0.0, f"OSQP ESO-CBF collided: min_clear={res_osqp['min_clearance']:.4f}"
    assert res_osqp["feasible_rate"] == 1.0
    assert res_osqp["p99_ms"] < 5.0, f"OSQP P99 exceeded 5 ms budget: {res_osqp['p99_ms']:.2f} ms"


def test_50_monte_carlo_dynamic_obstacle_safety_and_realtime() -> None:
    """STAR Core Metric 2 & 3: 50 randomized dynamic crossing trials -> 0% collision, 100% feasible, P99 < 5 ms."""
    dt = 0.05
    horizon = 16
    params = RobotParams()
    ctrl = ESOCBFLTVMPCController(dt=dt, horizon=horizon, params=params, max_obstacles=6)

    min_clearances = []
    all_p99 = []
    for seed in range(50):
        scen = build_scenario("S3_dynamic_crossing", seed=seed, randomize=True)
        res = _simulate_scenario(ctrl, scen, dt=dt, horizon=horizon, params=params)
        min_clearances.append(res["min_clearance"])
        all_p99.append(res["p99_ms"])
        assert res["feasible_rate"] == 1.0, f"Infeasibility on seed {seed}"

    collisions = sum(1 for c in min_clearances if c <= 0.0)
    worst_clear = min(min_clearances)
    median_p99 = float(np.median(all_p99))
    assert collisions == 0, f"Detected {collisions}/50 collisions! Worst clearance={worst_clear:.4f} m"
    assert median_p99 < 5.0, f"Median P99 solve time too high: {median_p99:.2f} ms"


def test_osqp_never_fakes_feasible_on_fallback_and_reports_granular_status() -> None:
    """Audit regression: emergency fallback MUST report feasible=False and fallback_used=True."""
    params = RobotParams()
    ctrl = ESOCBFLTVMPCController(dt=0.05, horizon=16, params=params, max_obstacles=6)
    scen = build_scenario("S3_dynamic_crossing", seed=0, randomize=False)
    rp, rc = scen.trajectory.horizon(0.0, 0.05, 16)
    snaps = scen.obstacle_snapshots(0.0)
    p0 = scen.trajectory.sample(0.0)
    z0 = np.array([p0.x, p0.y, p0.theta, 0.0, 0.0], dtype=float)

    # 1) Normal step reports valid granular OSQP status & fallback_used=False
    out_ok = ctrl.compute(z0, rp, rc, obstacles=snaps)
    assert out_ok.feasible is True
    assert out_ok.fallback_used is False
    assert out_ok.solver_status in {"solved_exact", "solved_inaccurate", "max_iter_accepted"}

    # 2) Forced QP failure MUST NOT fake feasible=True
    orig_solve = ctrl._solve_one_qp
    try:
        ctrl._solve_one_qp = lambda **kw: (False, kw["x_bar"], kw["u_bar"], 0.0, "fallback")
        out_fb = ctrl.compute(z0, rp, rc, obstacles=snaps)
        assert out_fb.feasible is False
        assert out_fb.fallback_used is True
        assert out_fb.solver_status == "fallback"
        assert np.all(np.isfinite(out_fb.u))
    finally:
        ctrl._solve_one_qp = orig_solve
