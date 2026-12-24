"""Typed configuration dataclasses for Phase 3 ROS 2 perception, safety, and control modules."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class ArucoCameraConfig:
    """Configuration for overhead USB camera ArUco ground-plane localization."""

    robot_marker_id: int = 0
    obstacle_marker_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    default_obstacle_radius: float = 0.20
    obstacle_radii: dict[int, float] = field(default_factory=dict)
    min_marker_area_px: float = 100.0
    min_world_edge_m: float = 0.04
    max_world_edge_m: float = 0.45
    max_aspect_ratio: float = 2.2
    world_bounds: tuple[float, float, float, float] = (-6.0, 6.0, -6.0, 6.0)
    camera_yaw_offset_rad: float = 0.0

    def radius_for_marker(self, marker_id: int) -> float:
        return float(self.obstacle_radii.get(marker_id, self.default_obstacle_radius))


@dataclass(frozen=True)
class EKFConfig:
    """5-state [px, py, theta, v, omega] EKF fusion & outlier-gating configuration."""

    tau_v: float = 0.08
    tau_omega: float = 0.08
    # Continuous-equivalent process noise standard deviations (per sqrt(s))
    proc_std_xy: float = 0.08
    proc_std_theta: float = 0.06
    proc_std_v: float = 0.45
    proc_std_omega: float = 0.75
    # Measurement noise standard deviations
    odom_std_v: float = 0.06
    odom_std_omega: float = 0.10
    imu_std_omega: float = 0.04
    aruco_std_xy: float = 0.015
    aruco_std_theta: float = 0.03
    # Static IMU yaw bias (rad/s) measured during standstill calibration
    imu_gyro_bias_z: float = 0.0
    # Outlier gating thresholds
    odom_vel_gate_mps: float = 1.2
    odom_omega_gate_rps: float = 2.5
    imu_omega_gate_rps: float = 3.0
    aruco_chi2_pos_thresh: float = 13.82   # 2-DoF chi-square ~99.9%
    aruco_yaw_gate_rad: float = 0.65       # Rejects 180-deg overhead flip glitches
    # Controlled recovery if robot is manually relocated on the floor
    allow_reinit_after_rejects: int = 8
    reinit_cluster_radius_m: float = 0.15


@dataclass(frozen=True)
class ObstacleTrackerConfig:
    """Constant-velocity alpha-beta multi-obstacle tracking and latency-extrapolation configuration."""

    pos_alpha: float = 0.30
    vel_beta: float = 0.04
    vel_ema_alpha: float = 0.45
    max_speed_mps: float = 2.5
    vel_deadband_mps: float = 0.03
    track_timeout_s: float = 0.60
    max_extrapolate_s: float = 0.45
    default_radius_m: float = 0.20
    association_gate_m: float = 0.55
    max_obstacles: int = 6


@dataclass(frozen=True)
class WatchdogConfig:
    """Real-robot safety gate sitting immediately upstream of `/cmd_vel`."""

    pose_timeout_s: float = 0.25
    v_max: float = 1.0
    v_min: float = -0.5
    omega_max: float = 2.0
    a_max: float = 1.5
    alpha_max: float = 3.5
    # Optional real-motor deadzone lift (keep 0.0 in simulation)
    deadzone_v: float = 0.0
    deadzone_omega: float = 0.0
    deadzone_eps: float = 1e-3


@dataclass(frozen=True)
class ControllerRuntimeConfig:
    """Dual-rate ROS 2 runtime config wrapping the frozen Phase 2 OSQP controller.

    Design note:
    - `mpc_rate_hz = 20.0` (`dt = 0.05 s`) matches the exact frozen Phase 2 calibration
      (`N = 16` -> `0.80 s` lookahead, `cbf_gamma = 0.22`) with zero parameter drift.
    - `pub_rate_hz = 50.0` (`dt = 0.02 s`) keeps `/cmd_vel` alive and enforces fast
      watchdog emergency braking on stale pose or E-stop.
    """

    mpc_rate_hz: float = 20.0
    pub_rate_hz: float = 50.0
    horizon: int = 16
    cbf_horizon: int = 12
    max_obstacles: int = 6
    omega_o: float = 16.0
    cbf_gamma: float = 0.22
    slack_w1: float = 800.0
    slack_w2: float = 1500.0
    safety_margin: float = 0.08
    margin_max: float = 0.14
    use_eso: bool = True
    use_safety_filter: bool = True
    sqp_iters_near_obs: int = 2

    # Reference trajectory settings
    trajectory_type: str = "figure8"  # "figure8" or "circle"
    traj_amp_x: float = 2.0
    traj_amp_y: float = 1.2
    traj_period: float = 24.0
    circle_radius: float = 1.5
    circle_speed: float = 0.6

    # Robot physical parameters (frozen defaults calibrated to T3 chassis)
    track_width: float = 0.24
    wheel_radius: float = 0.04
    body_radius: float = 0.16
    mass: float = 3.0
    v_max: float = 1.0
    v_min: float = -0.5
    omega_max: float = 2.0
    a_max: float = 1.5
    alpha_max: float = 3.5
    tau_v: float = 0.08
    tau_omega: float = 0.08

    # Safety supervisor & latency compensation settings
    pose_timeout_s: float = 0.25
    deadzone_v: float = 0.0
    deadzone_omega: float = 0.0
    cmd_latency_comp_s: float = 0.0

    @property
    def mpc_dt(self) -> float:
        return 1.0 / float(self.mpc_rate_hz)

    @property
    def pub_dt(self) -> float:
        return 1.0 / float(self.pub_rate_hz)

    def to_watchdog_config(self) -> WatchdogConfig:
        # Scale per-tick slew ceiling by dual-rate ratio (mpc_dt / pub_dt) so physically
        # rate-feasible 20 Hz MPC commands pass on the first 50 Hz tick without staircase lag,
        # while abnormal single-step command jumps exceeding `a_max * mpc_dt` are still clamped.
        rate_ratio = max(1.0, self.mpc_dt / max(self.pub_dt, 1e-6))
        return WatchdogConfig(
            pose_timeout_s=self.pose_timeout_s,
            v_max=self.v_max,
            v_min=self.v_min,
            omega_max=self.omega_max,
            a_max=self.a_max * rate_ratio,
            alpha_max=self.alpha_max * rate_ratio,
            deadzone_v=self.deadzone_v,
            deadzone_omega=self.deadzone_omega,
        )


def default_homography_matrix() -> np.ndarray:
    """Identity fallback homography for tests when pixel coordinates equal world coordinates."""
    return np.eye(3, dtype=float)
