"""Automated verification tests for DiscreteLESO convergence, unmatched slip, and noise trade-off."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.trajectories import FigureEightTrajectory
from controllers.eso_observer import DiscreteLESO, compute_disturbance_compensated_target


def test_eso_step_disturbance_converges_within_0p3s() -> None:
    """Apply step matched (d_v, d_omega) and unmatched (d_y) disturbances; verify ±5% convergence in 0.30 s."""
    dt = 0.05
    params = RobotParams()
    eso = DiscreteLESO(dt=dt, omega_o=18.0, params=params)

    z = np.array([0.0, 0.0, 0.2, 0.5, 0.3], dtype=float)
    u_cmd = np.array([0.65, 0.35], dtype=float)
    eso.reset(z)

    d_true = np.array([-1.2, 1.5, 0.25], dtype=float)
    # Warm up 10 nominal steps
    for _ in range(10):
        z = rk4_step_perturbed(z, u_cmd, dt, params, d=np.zeros(3))
        est = eso.update(z, u_cmd)
    assert np.linalg.norm(est.d_hat) < 0.02

    # Inject step disturbance and advance 0.30 s (6 steps)
    for _ in range(6):
        z = rk4_step_perturbed(z, u_cmd, dt, params, d=d_true)
        est = eso.update(z, u_cmd)

    rel_err = np.abs(est.d_hat - d_true) / np.abs(d_true)
    assert np.all(rel_err < 0.05), f"ESO step convergence > 5% at 0.30s: est={est.d_hat}, true={d_true}, rel={rel_err}"


def test_eso_tracks_sinusoidal_and_curved_lateral_slip() -> None:
    """Verify ESO tracks time-varying sinusoidal disturbances while turning rapidly on a Figure-8."""
    dt = 0.05
    params = RobotParams()
    eso = DiscreteLESO(dt=dt, omega_o=18.0, params=params)
    traj = FigureEightTrajectory(amp_x=2.0, amp_y=1.2, period=20.0)

    p0 = traj.sample(0.0)
    z = np.array([p0.x, p0.y, p0.theta, p0.v, p0.omega], dtype=float)
    eso.reset(z)

    errs = []
    for k in range(200):
        t = k * dt
        pt = traj.sample(t)
        u_cmd = np.array([pt.v, pt.omega], dtype=float)
        d_true = np.array([
            -0.8 * np.sin(0.9 * t),
            0.9 * np.cos(0.8 * t),
            0.22 * np.sin(0.7 * t),
        ])
        z = rk4_step_perturbed(z, u_cmd, dt, params, d=d_true)
        est = eso.update(z, u_cmd)
        if k >= 20:
            errs.append(np.abs(est.d_hat - d_true))

    mean_errs = np.mean(errs, axis=0)
    assert mean_errs[0] < 0.10, f"Sinusoidal d_v tracking error too high: {mean_errs[0]:.4f}"
    assert mean_errs[1] < 0.12, f"Sinusoidal d_w tracking error too high: {mean_errs[1]:.4f}"
    assert mean_errs[2] < 0.035, f"Sinusoidal d_y tracking error too high: {mean_errs[2]:.4f}"


def test_eso_bandwidth_always_stable_across_wide_range() -> None:
    """Verify exact ZOH pole placement remains strictly stable for both tiny (2 rad/s) and high (40 rad/s) omega_o."""
    dt = 0.05
    params = RobotParams()
    for omega_o in (2.0, 6.0, 16.0, 40.0):
        eso = DiscreteLESO(dt=dt, omega_o=omega_o, params=params)
        z = np.array([0.0, 0.0, 0.0, 0.5, 0.0], dtype=float)
        eso.reset(z)
        u = np.array([0.5, 0.2], dtype=float)
        d_true = np.array([-0.8, 0.6, 0.18], dtype=float)
        for _ in range(120):
            z = rk4_step_perturbed(z, u, dt, params, d=d_true)
            est = eso.update(z, u)
        assert np.all(np.isfinite(est.d_hat))
        assert np.linalg.norm(est.d_hat - d_true) < 0.08, f"Failed convergence at omega_o={omega_o}: {est.d_hat}"


def test_eso_adaptive_safety_margin_inflates_on_shock() -> None:
    """Verify Robust D-CBF uncertainty margin rises immediately on unmodeled shock and decays after convergence."""
    dt = 0.05
    params = RobotParams()
    eso = DiscreteLESO(dt=dt, omega_o=16.0, params=params, margin_min=0.04, margin_max=0.13)
    z = np.array([0.0, 0.0, 0.0, 0.6, 0.0], dtype=float)
    u = np.array([0.6, 0.0], dtype=float)
    eso.reset(z)

    for _ in range(10):
        z = rk4_step_perturbed(z, u, dt, params, d=np.zeros(3))
        est_nom = eso.update(z, u)
    assert est_nom.safety_margin == pytest.approx(0.04, abs=1e-3)

    # Sudden strong lateral slip & longitudinal brake shock
    peak_margin = est_nom.safety_margin
    for _ in range(5):
        z = rk4_step_perturbed(z, u, dt, params, d=np.array([-2.2, 1.8, 0.35]))
        est_shock = eso.update(z, u)
        peak_margin = max(peak_margin, est_shock.safety_margin)
    assert peak_margin > 0.075, f"Safety margin did not inflate on shock: {peak_margin:.4f}"

    # Hold constant disturbance and confirm margin settles back down after ESO converges
    for _ in range(30):
        z = rk4_step_perturbed(z, u, dt, params, d=np.array([-2.2, 1.8, 0.35]))
        est_settled = eso.update(z, u)
    assert est_settled.safety_margin < peak_margin - 0.02


def test_offset_free_target_right_triangle_identity() -> None:
    """Verify right-triangle lateral-slip equilibrium yields exact zero lateral world velocity and exact v_r."""
    params = RobotParams()
    ref_poses = np.array([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]], dtype=float)
    ref_ctrls = np.array([[0.8, 0.0]], dtype=float)
    d_hat = np.array([-1.0, 0.5, 0.24], dtype=float)

    comp_poses, comp_ctrls = compute_disturbance_compensated_target(ref_poses, ref_ctrls, d_hat, params)
    theta_eq = comp_poses[0, 2]
    v_eq = comp_ctrls[0, 0] + params.tau_v * d_hat[0]

    vx_world = v_eq * np.cos(theta_eq) - d_hat[2] * np.sin(theta_eq)
    vy_world = v_eq * np.sin(theta_eq) + d_hat[2] * np.cos(theta_eq)
    assert np.isclose(vx_world, 0.8, atol=1e-5)
    assert np.isclose(vy_world, 0.0, atol=1e-5)
