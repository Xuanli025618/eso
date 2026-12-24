"""Unit and regression tests for ESO-Guided Event-Triggered Active Escape (`controllers/active_escape.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.scenarios import ObstacleSnapshot, build_scenario
from controllers.active_escape import ESOActiveEscapePlanner, VALID_ESCAPE_MODES
from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController


def _simulate_s3_seed(mode: str, seed: int, scen_id: str = "S3_dynamic_crossing") -> dict:
    params = RobotParams()
    ctrl = ESOCBFLTVMPCController(dt=0.05, horizon=16, params=params, max_obstacles=6, escape_mode=mode)
    scen = build_scenario(scen_id, seed=seed, randomize=True)
    rng = np.random.default_rng(seed + 999)
    p0 = scen.trajectory.sample(0.0)
    z = np.array(
        [p0.x + scen.init_offset[0], p0.y + scen.init_offset[1], wrap_angle(p0.theta + scen.init_offset[2]), 0.0, 0.0],
        dtype=float,
    )
    wps = [scen.trajectory.sample(t).pose[:2] for t in (3.0, 9.0, 15.0, 21.0)]
    wp_idx = 0
    ts = np.linspace(0.0, scen.trajectory.period, 1200, endpoint=False)
    curve_xy = np.array([[scen.trajectory.sample(float(t)).x, scen.trajectory.sample(float(t)).y] for t in ts])

    dt = 0.05
    n = int(round(scen.duration / dt))
    ss = int(round(2.5 / dt))
    terrs = np.zeros(n)
    ctes = np.zeros(n)
    clrs = np.full(n, np.inf)
    fallbacks = 0
    for k in range(n):
        t = k * dt
        rp, rc = scen.trajectory.horizon(t, dt, 16)
        snaps = scen.obstacle_snapshots(t)
        if snaps:
            clrs[k] = min(float(np.linalg.norm(z[:2] - o.pos)) - (params.body_radius + o.radius) for o in snaps)
        zm = z.copy()
        if np.any(scen.noise_std > 0.0):
            zm += rng.normal(0.0, scen.noise_std)
            zm[2] = float(wrap_angle(zm[2]))
        out = ctrl.compute(zm, rp, rc, obstacles=snaps)
        if out.fallback_used:
            fallbacks += 1
        terrs[k] = float(np.linalg.norm(z[:2] - rp[0, :2]))
        ctes[k] = float(np.min(np.linalg.norm(curve_xy - z[:2], axis=1)))
        if wp_idx < len(wps) and float(np.linalg.norm(z[:2] - wps[wp_idx])) <= 0.65:
            wp_idx += 1
        z = rk4_step_perturbed(z, out.u, dt, params, d=scen.disturbance_at(t))

    herd_mask = (clrs < 0.25) & (ctes > 0.35) if scen.obstacles else np.zeros(n, dtype=bool)
    max_herd = cur = 0
    for f in herd_mask:
        cur = cur + 1 if f else 0
        max_herd = max(max_herd, cur)
    return {
        "rmse_cm": float(np.sqrt(np.mean(terrs[ss:] ** 2)) * 100.0),
        "cte_cm": float(np.sqrt(np.mean(ctes[ss:] ** 2)) * 100.0),
        "min_clr_m": float(np.min(clrs)) if scen.obstacles else float("nan"),
        "herding_s": max_herd * dt,
        "seq_wps": wp_idx,
        "fallbacks": fallbacks,
        "triggers": ctrl.escape_planner.trigger_count,
    }


def test_escape_mode_none_is_bit_identical_to_default_controller() -> None:
    """Default frozen baseline (`escape_mode='none'`) must stay bit-for-bit identical."""
    params = RobotParams()
    c_def = ESOCBFLTVMPCController(dt=0.05, horizon=16, params=params, max_obstacles=6)
    c_none = ESOCBFLTVMPCController(dt=0.05, horizon=16, params=params, max_obstacles=6, escape_mode="none")
    scen = build_scenario("S3_dynamic_crossing", seed=17, randomize=True)
    p0 = scen.trajectory.sample(0.0)
    z = np.array([p0.x, p0.y, p0.theta, 0.0, 0.0], dtype=float)
    for k in range(30):
        t = k * 0.05
        rp, rc = scen.trajectory.horizon(t, 0.05, 16)
        snaps = scen.obstacle_snapshots(t)
        o1 = c_def.compute(z, rp, rc, obstacles=snaps)
        o2 = c_none.compute(z, rp, rc, obstacles=snaps)
        assert np.allclose(o1.u, o2.u, atol=0.0)
        z = rk4_step_perturbed(z, o1.u, 0.05, params, d=scen.disturbance_at(t))


def test_eso_multitopo_breaks_seed17_slip_resonance_herding_and_completes_all_4_waypoints() -> None:
    """Proposed ESO multi-topology active escape cuts Seed 17 herding from >10s to <3s and hits 4/4 WPs."""
    res_a = _simulate_s3_seed("none", seed=17)
    res_d = _simulate_s3_seed("eso_multitopo", seed=17)

    assert res_a["herding_s"] >= 8.0 and res_a["seq_wps"] < 4
    assert res_d["min_clr_m"] > 0.0, f"Collided on Seed 17: {res_d['min_clr_m']}"
    assert res_d["fallbacks"] == 0
    assert res_d["herding_s"] < 3.0, f"Expected herding < 3s, got {res_d['herding_s']:.2f}s"
    assert res_d["rmse_cm"] < 120.0, f"Expected RMSE < 120 cm, got {res_d['rmse_cm']:.1f}cm"
    assert res_d["seq_wps"] == 4, f"Expected 4/4 sequential waypoints, got {res_d['seq_wps']}/4"
    assert res_d["triggers"] >= 1


def test_static_corridor_triggers_zero_false_escapes() -> None:
    """Static corridor gates (S2, obs_speed=0) must never false-trigger dynamic-obstacle herding escape."""
    res_s2 = _simulate_s3_seed("eso_multitopo", seed=0, scen_id="S2_slip_corridor")
    assert res_s2["triggers"] == 0
    assert res_s2["min_clr_m"] > 0.0
    assert res_s2["fallbacks"] == 0


def test_safety_priority_yield_and_pinch_guard() -> None:
    """Critically close clearance (<5.5 cm) must immediately yield escape back to core D-CBF safety."""
    params = RobotParams()
    planner = ESOActiveEscapePlanner(mode="eso_multitopo", dt=0.05, horizon=16, params=params)
    x0 = np.array([0.0, 0.0, 0.0, 0.2, 0.0], dtype=float)
    u_prev = np.array([0.2, 0.0], dtype=float)
    d_hat = np.array([0.0, 0.0, 0.2], dtype=float)
    ref_poses = np.zeros((17, 3), dtype=float)

    # Obstacle 3 cm from surface (0.16 + 0.20 + 0.03 = 0.39 m) -> must yield!
    close_obs = [ObstacleSnapshot(pos=np.array([-0.39, 0.0]), vel=np.array([0.25, 0.0]), radius=0.20)]
    g = planner.evaluate(x0, u_prev, d_hat, ref_poses, close_obs, safety_margin=0.08)
    assert g.active is False
    assert g.chosen_topology == "safety_yield"


def test_invalid_escape_mode_raises() -> None:
    with pytest.raises(ValueError):
        ESOActiveEscapePlanner(mode="bogus_mode")
    assert set(VALID_ESCAPE_MODES) == {"none", "fixed_tangent", "eso_adaptive", "eso_multitopo"}
