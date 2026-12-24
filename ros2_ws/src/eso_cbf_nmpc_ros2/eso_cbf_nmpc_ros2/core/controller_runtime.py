"""Dual-rate pure-Python ROS 2 controller orchestrator wrapping the frozen Phase 2 OSQP MPC.

Architecture:
- Directly imports `ESOCBFLTVMPCController`, `RobotParams`, and trajectories from the frozen
  Phase 2 repository via `repo_bridge` (zero duplicated math).
- Separates the 20 Hz (`dt = 0.05 s`) frozen MPC solve loop from the 50 Hz (`dt = 0.02 s`)
  watchdog + `/cmd_vel` keepalive loop so Phase 2 calibration (`N=16 -> 0.8 s` lookahead,
  `cbf_gamma = 0.22`) never drifts while emergency stops remain responsive within 20 ms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .config_models import ControllerRuntimeConfig
from .repo_bridge import load_frozen_modules
from .safety_supervisor import SafeCommandResult, SafetySupervisor

_FROZEN = load_frozen_modules()
RobotParams = _FROZEN.RobotParams
ObstacleSnapshot = _FROZEN.ObstacleSnapshot
rk4_step_perturbed = _FROZEN.rk4_step_perturbed
FigureEightTrajectory = _FROZEN.FigureEightTrajectory
CircleTrajectory = _FROZEN.CircleTrajectory
ESOCBFLTVMPCController = _FROZEN.ESOCBFLTVMPCController


@dataclass(frozen=True)
class RuntimeTickResult:
    """Output of one MPC solve tick (for RViz2 visualization & diagnostics)."""

    u_raw: np.ndarray
    pred_traj: np.ndarray          # (N+1, 3) [x, y, theta]
    ref_poses: np.ndarray          # (N+1, 3) [x, y, theta]
    d_hat: np.ndarray              # [d_v, d_omega, d_y]
    solve_time_ms: float
    feasible: bool
    min_cbf_h: float | None
    max_slack: float
    traj_time_s: float


class ControllerRuntime:
    """Stateful pure-Python wrapper driving the frozen `ESOCBFLTVMPCController`."""

    def __init__(self, config: ControllerRuntimeConfig | None = None) -> None:
        self.cfg = config or ControllerRuntimeConfig()
        self.params = RobotParams(
            track_width=self.cfg.track_width,
            wheel_radius=self.cfg.wheel_radius,
            body_radius=self.cfg.body_radius,
            mass=self.cfg.mass,
            v_max=self.cfg.v_max,
            v_min=self.cfg.v_min,
            omega_max=self.cfg.omega_max,
            a_max=self.cfg.a_max,
            alpha_max=self.cfg.alpha_max,
            tau_v=self.cfg.tau_v,
            tau_omega=self.cfg.tau_omega,
        )

        if self.cfg.trajectory_type.lower() == "circle":
            self.trajectory = CircleTrajectory(
                radius=self.cfg.circle_radius,
                speed=self.cfg.circle_speed,
            )
        else:
            self.trajectory = FigureEightTrajectory(
                amp_x=self.cfg.traj_amp_x,
                amp_y=self.cfg.traj_amp_y,
                period=self.cfg.traj_period,
            )

        self.controller = ESOCBFLTVMPCController(
            dt=self.cfg.mpc_dt,
            horizon=self.cfg.horizon,
            cbf_horizon=self.cfg.cbf_horizon,
            params=self.params,
            omega_o=self.cfg.omega_o,
            max_obstacles=self.cfg.max_obstacles,
            cbf_gamma=self.cfg.cbf_gamma,
            slack_w1=self.cfg.slack_w1,
            slack_w2=self.cfg.slack_w2,
            safety_margin=self.cfg.safety_margin,
            margin_max=self.cfg.margin_max,
            use_eso=self.cfg.use_eso,
            use_safety_filter=self.cfg.use_safety_filter,
            sqp_iters_near_obs=self.cfg.sqp_iters_near_obs,
        )
        self.supervisor = SafetySupervisor(self.cfg.to_watchdog_config())

        self._start_time: float | None = None
        self._last_raw_u: np.ndarray | None = None
        self._last_tick: RuntimeTickResult | None = None
        self._solve_count = 0

    def reset(self, start_time: float | None = None) -> None:
        self.controller.reset()
        self.supervisor.reset()
        self._start_time = None if start_time is None else float(start_time)
        self._last_raw_u = None
        self._last_tick = None
        self._solve_count = 0

    def sample_full_reference_path(self, n_points: int = 120) -> np.ndarray:
        """Sample one complete period of the reference trajectory for RViz2 static Path overlay."""
        if hasattr(self.trajectory, "period"):
            T = float(self.trajectory.period)
        else:
            T = 2.0 * np.pi / max(float(self.trajectory.omega), 1e-6)
        ts = np.linspace(0.0, T, int(max(10, n_points)))
        poses = np.zeros((len(ts), 3), dtype=float)
        for i, t in enumerate(ts):
            poses[i] = self.trajectory.sample(float(t)).pose
        return poses

    def step_mpc(
        self,
        now: float,
        state_5d: np.ndarray,
        state_timestamp: float | None,
        obstacles: Sequence | None = None,
    ) -> RuntimeTickResult | None:
        """Execute one MPC solve step if state is fresh and E-stop is inactive."""
        t_now = float(now)
        if self.supervisor.estop_active:
            self._last_raw_u = np.zeros(2, dtype=float)
            return None

        if state_timestamp is None or (t_now - float(state_timestamp)) > self.cfg.pose_timeout_s:
            self._last_raw_u = None
            return None

        if self._start_time is None:
            self._start_time = t_now

        traj_t = max(0.0, t_now - self._start_time)
        state_in = np.asarray(state_5d, dtype=float)
        obs_in = obstacles
        comp_s = max(0.0, float(self.cfg.cmd_latency_comp_s))
        if comp_s > 1e-6 and self._solve_count > 0:
            # Time-aligned nominal Smith-predictor rollout: advance robot state, dynamic
            # obstacles, and reference horizon consistently by the estimated transport lag
            # so the frozen Phase 2 LESO/MPC operates without delay-induced phase lag.
            state_in = rk4_step_perturbed(
                state_in,
                self.supervisor.last_cmd,
                comp_s,
                self.params,
            )
            if obstacles:
                obs_in = [
                    ObstacleSnapshot(
                        pos=np.asarray(o.pos, dtype=float) + comp_s * np.asarray(o.vel, dtype=float),
                        vel=np.asarray(o.vel, dtype=float),
                        radius=float(o.radius),
                    )
                    for o in obstacles
                ]

        ref_poses, ref_ctrls = self.trajectory.horizon(
            traj_t + (comp_s if self._solve_count > 0 else 0.0),
            self.cfg.mpc_dt,
            self.cfg.horizon,
        )

        out = self.controller.compute(
            state_in,
            ref_poses,
            ref_ctrls,
            obstacles=obs_in,
        )
        self._last_raw_u = out.u.copy()
        self._solve_count += 1

        tick = RuntimeTickResult(
            u_raw=out.u.copy(),
            pred_traj=out.pred_traj.copy() if out.pred_traj is not None else ref_poses.copy(),
            ref_poses=ref_poses.copy(),
            d_hat=out.d_hat.copy() if out.d_hat is not None else np.zeros(3, dtype=float),
            solve_time_ms=float(out.solve_time_ms),
            feasible=bool(out.feasible),
            min_cbf_h=out.min_cbf_h,
            max_slack=float(out.max_slack),
            traj_time_s=traj_t,
        )
        self._last_tick = tick
        return tick

    def step_publish(
        self,
        now: float,
        state_timestamp: float | None,
        dt_step: float | None = None,
    ) -> SafeCommandResult:
        """Execute one 50 Hz watchdog & `/cmd_vel` output gating step."""
        dt = self.cfg.pub_dt if dt_step is None else float(dt_step)
        return self.supervisor.filter_command(
            raw_u=self._last_raw_u,
            now=now,
            pose_timestamp=state_timestamp,
            dt_step=dt,
        )

    @property
    def last_tick(self) -> RuntimeTickResult | None:
        return self._last_tick

    @property
    def solve_count(self) -> int:
        return self._solve_count
