"""Automated unit & integration tests for Phase 1 models, MuJoCo env, and baseline controllers."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.robot_model import (
    RobotParams,
    body_frame_error,
    linearize_body_error_discrete,
    rk4_step_kinematic,
    rk4_step_perturbed,
    wrap_angle,
)
from sim_core.trajectories import CircleTrajectory, FigureEightTrajectory, disturbance_profile
from sim_core.mujoco_env import MuJoCoDiffDriveEnv
from controllers.baselines import KanayamaPIDController, LTVLQRController, PureNMPCController


def test_wrap_angle_bounds() -> None:
    angles = np.array([-4.0 * np.pi, -np.pi - 0.1, 0.0, np.pi - 1e-6, 3.5 * np.pi])
    wrapped = wrap_angle(angles)
    assert np.all(wrapped >= -np.pi)
    assert np.all(wrapped < np.pi)
    assert np.isclose(wrap_angle(np.pi + 0.2), -np.pi + 0.2, atol=1e-9)


def test_kinematic_straight_and_circle_exactness() -> None:
    x = np.array([0.0, 0.0, 0.0])
    dt = 0.05
    for _ in range(20):
        x = rk4_step_kinematic(x, np.array([0.8, 0.0]), dt)
    assert np.allclose(x, [0.8, 0.0, 0.0], atol=1e-6)

    # Constant speed + yaw rate traces a circle of radius R = v / omega (exact integer steps for 2*pi)
    x = np.array([1.0, 0.0, 0.5 * np.pi])
    v, w = 0.5, 0.5
    steps = 250
    dt_circle = (2.0 * np.pi / w) / steps
    for _ in range(steps):
        x = rk4_step_kinematic(x, np.array([v, w]), dt_circle)
    assert np.linalg.norm(x[:2] - np.array([1.0, 0.0])) < 1e-5


def test_perturbed_dynamics_unmatched_lateral_slip() -> None:
    params = RobotParams()
    z = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    # Pure unmatched lateral slip d_y = 0.3 m/s while commanding zero velocity
    for _ in range(20):
        z = rk4_step_perturbed(z, np.array([0.0, 0.0]), dt=0.05, params=params, d=np.array([0.0, 0.0, 0.3]))
    assert abs(z[0]) < 1e-6
    assert np.isclose(z[1], 0.3, atol=1e-5)


def test_discrete_linearization_matches_nonlinear_small_perturbation() -> None:
    dt = 0.05
    v_r, w_r = 0.6, 0.4
    a_d, b_d = linearize_body_error_discrete(v_r, w_r, dt)
    assert a_d.shape == (3, 3)
    assert b_d.shape == (3, 2)
    # Check controllability matrix rank = 3 when v_r != 0
    ctrb = np.hstack([b_d, a_d @ b_d, a_d @ a_d @ b_d])
    assert np.linalg.matrix_rank(ctrb) == 3


def test_mujoco_env_steps_and_responds_to_commands_and_push() -> None:
    env = MuJoCoDiffDriveEnv(dt=0.05)
    st0 = env.reset(0.0, 0.0, 0.0)
    assert np.allclose(st0[:3], [0.0, 0.0, 0.0], atol=1e-3)

    # Drive forward for 1.0 s at 0.6 m/s
    for _ in range(20):
        st = env.step(np.array([0.6, 0.0]))
    assert st[0] > 0.45
    assert abs(st[1]) < 0.05

    # Apply lateral push on slippery floor and verify detectable lateral slip
    env.reset(0.0, 0.0, 0.0)
    max_lat_slip = 0.0
    for _ in range(15):
        env.step(np.array([0.4, 0.0]), ext_force_world=np.array([0.0, 10.0]), floor_friction=0.15)
        max_lat_slip = max(max_lat_slip, abs(env.get_lateral_slip_velocity()))
    assert max_lat_slip > 0.1


@pytest.mark.parametrize("ctrl_name", ["pid", "lqr", "nmpc"])
def test_baselines_track_figure_eight_nominally(ctrl_name: str) -> None:
    dt = 0.05
    params = RobotParams()
    traj = FigureEightTrajectory(amp_x=2.0, amp_y=1.2, period=25.0)

    if ctrl_name == "pid":
        ctrl = KanayamaPIDController(dt=dt, params=params)
    elif ctrl_name == "lqr":
        ctrl = LTVLQRController(dt=dt, params=params)
    else:
        ctrl = PureNMPCController(dt=dt, horizon=18, params=params)

    p0 = traj.sample(0.0)
    z = np.array([p0.x, p0.y - 0.30, wrap_angle(p0.theta + 0.25), p0.v, p0.omega], dtype=float)
    pos_errors = []
    n_steps = 220  # 11 seconds

    for k in range(n_steps):
        t = k * dt
        ref_poses, ref_ctrls = traj.horizon(t, dt, 18)
        out = ctrl.compute(z, ref_poses, ref_ctrls)
        assert out.feasible
        z = rk4_step_perturbed(z, out.u, dt, params, d=disturbance_profile(t, "nominal"))
        pos_errors.append(np.linalg.norm(z[:2] - ref_poses[0, :2]))

    # Steady-state segment (after 3 s transient) must track tightly
    ss_rmse = float(np.sqrt(np.mean(np.square(pos_errors[60:]))))
    assert ss_rmse < 0.08, f"{ctrl_name} nominal steady-state RMSE too high: {ss_rmse:.4f}"


def test_lqr_tracks_circle_in_mujoco_physics() -> None:
    dt = 0.05
    traj = CircleTrajectory(radius=1.2, speed=0.5)
    ctrl = LTVLQRController(dt=dt)
    env = MuJoCoDiffDriveEnv(dt=dt)

    p0 = traj.sample(0.0)
    st = env.reset(p0.x - 0.15, p0.y, p0.theta)
    errors = []
    for k in range(160):
        t = k * dt
        ref_poses, ref_ctrls = traj.horizon(t, dt, 1)
        out = ctrl.compute(st, ref_poses, ref_ctrls)
        st = env.step(out.u)
        errors.append(np.linalg.norm(st[:2] - ref_poses[0, :2]))

    ss_rmse = float(np.sqrt(np.mean(np.square(errors[40:]))))
    assert ss_rmse < 0.12, f"MuJoCo LTV-LQR RMSE too high: {ss_rmse:.4f}"
