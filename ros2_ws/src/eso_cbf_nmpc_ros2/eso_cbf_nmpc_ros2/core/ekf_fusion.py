"""5-state differential-drive EKF fusing /odom, /imu, and drop-prone overhead ArUco poses.

Design highlights for real-robot Sim2Real robustness:
1. State vector matches frozen Phase 2 controller directly: x = [px, py, theta, v, omega]^T.
2. Uses Joseph-form covariance updates to preserve strict symmetry and positive-definiteness.
3. Rejects reflection flips & pixel glitches via 2-DoF Mahalanobis gating + yaw flip gate.
4. Supports smooth recovery during multi-frame camera occlusion (covariance inflates naturally
   during open-loop propagation, then cleanly re-locks when ArUco returns) and controlled
   re-initialization if the robot is manually picked up and relocated.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config_models import EKFConfig
from .repo_bridge import load_frozen_modules

_FROZEN = load_frozen_modules()
wrap_angle = _FROZEN.wrap_angle


@dataclass(frozen=True)
class ArucoUpdateResult:
    """Diagnostics returned for every overhead ArUco pose update."""

    accepted: bool
    maha_pos_sq: float
    yaw_innov_rad: float
    reinitialized: bool = False
    reason: str = "accepted"


@dataclass(frozen=True)
class EKFState:
    """Snapshot of the fused 5D robot state and observer health."""

    state: np.ndarray                 # [px, py, theta, v, omega]
    covariance: np.ndarray            # (5, 5) SPD covariance
    timestamp: float
    last_aruco_time: float | None
    aruco_age_s: float
    initialized: bool
    rejected_aruco_count: int


class DiffDriveEKF:
    """Lightweight 5-state EKF tailored to indoor diff-drive + overhead ArUco localization."""

    def __init__(self, config: EKFConfig | None = None) -> None:
        self.cfg = config or EKFConfig()
        self.reset()

    def reset(
        self,
        state0: np.ndarray | None = None,
        timestamp: float = 0.0,
    ) -> None:
        self._x = np.zeros(5, dtype=float)
        self._P = np.diag([0.25, 0.25, 0.25, 0.20, 0.25]).astype(float)
        self._initialized = False
        self._t = float(timestamp)
        self._last_aruco_t: float | None = None
        self._rejected_aruco_count = 0
        self._reject_cluster: list[np.ndarray] = []

        if state0 is not None:
            s = np.asarray(state0, dtype=float).ravel()
            if s.size != 5 or not np.all(np.isfinite(s)):
                raise ValueError("state0 must be a finite 5-element vector [px, py, theta, v, omega].")
            self._x = s.copy()
            self._x[2] = float(wrap_angle(self._x[2]))
            self._P = np.diag([0.02, 0.02, 0.03, 0.05, 0.05]).astype(float)
            self._initialized = True
            self._last_aruco_t = float(timestamp)

    @property
    def initialized(self) -> bool:
        return self._initialized

    def predict_to(
        self,
        timestamp: float,
        u_cmd: np.ndarray | None = None,
    ) -> None:
        """Advance EKF mean and covariance from internal timestamp to `timestamp`."""
        t_new = float(timestamp)
        if not self._initialized:
            self._t = t_new
            return
        dt = t_new - self._t
        if dt <= 1e-6:
            return
        # Cap giant pause jumps so covariance stays well-conditioned
        dt = min(dt, 0.5)
        self._predict_step(dt, u_cmd=u_cmd)
        self._t = t_new

    def _predict_step(self, dt: float, u_cmd: np.ndarray | None = None) -> None:
        px, py, th, v, w = self._x

        if u_cmd is not None and np.all(np.isfinite(u_cmd)):
            a_v = float(np.exp(-dt / max(self.cfg.tau_v, 1e-3)))
            b_v = 1.0 - a_v
            a_w = float(np.exp(-dt / max(self.cfg.tau_omega, 1e-3)))
            b_w = 1.0 - a_w
            v_next = a_v * v + b_v * float(u_cmd[0])
            w_next = a_w * w + b_w * float(u_cmd[1])
        else:
            a_v = 1.0
            a_w = 1.0
            v_next = v
            w_next = w

        v_mid = 0.5 * (v + v_next)
        w_mid = 0.5 * (w + w_next)
        th_mid = th + 0.5 * dt * w_mid
        c_mid = float(np.cos(th_mid))
        s_mid = float(np.sin(th_mid))

        px_next = px + dt * v_mid * c_mid
        py_next = py + dt * v_mid * s_mid
        th_next = float(wrap_angle(th + dt * w_mid))

        self._x = np.array([px_next, py_next, th_next, v_next, w_next], dtype=float)

        # Analytical Jacobian F = df/dx
        F = np.eye(5, dtype=float)
        dv_mid_dv = 0.5 * (1.0 + a_v)
        dw_mid_dw = 0.5 * (1.0 + a_w)
        F[0, 2] = -dt * v_mid * s_mid
        F[0, 3] = dt * dv_mid_dv * c_mid
        F[0, 4] = -0.5 * (dt ** 2) * v_mid * s_mid * dw_mid_dw

        F[1, 2] = dt * v_mid * c_mid
        F[1, 3] = dt * dv_mid_dv * s_mid
        F[1, 4] = 0.5 * (dt ** 2) * v_mid * c_mid * dw_mid_dw

        F[2, 4] = dt * dw_mid_dw
        F[3, 3] = a_v
        F[4, 4] = a_w

        # Scale xy process variance slightly with speed so slip uncertainty grows while moving
        xy_scale = 1.0 + 1.5 * abs(v_mid)
        Q = np.diag(
            [
                (self.cfg.proc_std_xy ** 2) * dt * xy_scale,
                (self.cfg.proc_std_xy ** 2) * dt * xy_scale,
                (self.cfg.proc_std_theta ** 2) * dt,
                (self.cfg.proc_std_v ** 2) * dt,
                (self.cfg.proc_std_omega ** 2) * dt,
            ]
        )
        P_pred = F @ self._P @ F.T + Q
        self._P = 0.5 * (P_pred + P_pred.T)

    def _joseph_update(self, H: np.ndarray, innov: np.ndarray, R: np.ndarray) -> None:
        """Standard Joseph-form EKF measurement update guaranteeing SPD covariance."""
        S = H @ self._P @ H.T + R
        K = self._P @ H.T @ np.linalg.inv(S)
        self._x = self._x + K @ innov
        self._x[2] = float(wrap_angle(self._x[2]))
        I_KH = np.eye(5, dtype=float) - K @ H
        P_new = I_KH @ self._P @ I_KH.T + K @ R @ K.T
        self._P = 0.5 * (P_new + P_new.T)

    def update_odom(
        self,
        v_meas: float,
        omega_meas: float,
        timestamp: float,
        u_cmd: np.ndarray | None = None,
    ) -> bool:
        """Fuse wheel odometry twist `[v, omega]`."""
        if not (np.isfinite(v_meas) and np.isfinite(omega_meas)):
            return False
        self.predict_to(timestamp, u_cmd=u_cmd)
        if not self._initialized:
            self._x[3] = float(v_meas)
            self._x[4] = float(omega_meas)
            return True

        dv = float(v_meas) - self._x[3]
        dw = float(omega_meas) - self._x[4]
        if (
            abs(dv) > self.cfg.odom_vel_gate_mps
            or abs(dw) > self.cfg.odom_omega_gate_rps
        ):
            return False

        H = np.zeros((2, 5), dtype=float)
        H[0, 3] = 1.0
        H[1, 4] = 1.0
        R = np.diag([self.cfg.odom_std_v ** 2, self.cfg.odom_std_omega ** 2])
        self._joseph_update(H, np.array([dv, dw], dtype=float), R)
        return True

    def update_imu(
        self,
        omega_imu: float,
        timestamp: float,
        u_cmd: np.ndarray | None = None,
    ) -> bool:
        """Fuse IMU yaw rate (with static z-gyro bias subtraction)."""
        if not np.isfinite(omega_imu):
            return False
        self.predict_to(timestamp, u_cmd=u_cmd)
        w_corr = float(omega_imu) - self.cfg.imu_gyro_bias_z
        if not self._initialized:
            self._x[4] = w_corr
            return True

        dw = w_corr - self._x[4]
        if abs(dw) > self.cfg.imu_omega_gate_rps:
            return False

        H = np.zeros((1, 5), dtype=float)
        H[0, 4] = 1.0
        R = np.array([[self.cfg.imu_std_omega ** 2]], dtype=float)
        self._joseph_update(H, np.array([dw], dtype=float), R)
        return True

    def update_aruco(
        self,
        x_meas: float,
        y_meas: float,
        theta_meas: float,
        timestamp: float,
        u_cmd: np.ndarray | None = None,
    ) -> ArucoUpdateResult:
        """Fuse overhead ArUco absolute ground-plane pose with Mahalanobis & yaw-flip gating."""
        if not (np.isfinite(x_meas) and np.isfinite(y_meas) and np.isfinite(theta_meas)):
            self._rejected_aruco_count += 1
            return ArucoUpdateResult(False, float("inf"), float("inf"), False, "non_finite")

        t_now = float(timestamp)
        if not self._initialized:
            self._x[0] = float(x_meas)
            self._x[1] = float(y_meas)
            self._x[2] = float(wrap_angle(theta_meas))
            self._P[0, 0] = self.cfg.aruco_std_xy ** 2 * 4.0
            self._P[1, 1] = self.cfg.aruco_std_xy ** 2 * 4.0
            self._P[2, 2] = self.cfg.aruco_std_theta ** 2 * 4.0
            self._initialized = True
            self._t = t_now
            self._last_aruco_t = t_now
            self._reject_cluster.clear()
            return ArucoUpdateResult(True, 0.0, 0.0, True, "initial_lock")

        self.predict_to(t_now, u_cmd=u_cmd)

        r_p = np.array([float(x_meas) - self._x[0], float(y_meas) - self._x[1]], dtype=float)
        r_th = float(wrap_angle(float(theta_meas) - self._x[2]))

        R_p = np.diag([self.cfg.aruco_std_xy ** 2, self.cfg.aruco_std_xy ** 2])
        S_p = self._P[:2, :2] + R_p
        maha_pos_sq = float(r_p @ np.linalg.solve(S_p, r_p))

        pos_ok = maha_pos_sq <= self.cfg.aruco_chi2_pos_thresh
        yaw_ok = abs(r_th) <= self.cfg.aruco_yaw_gate_rad

        if not (pos_ok and yaw_ok):
            self._rejected_aruco_count += 1
            pose_vec = np.array([float(x_meas), float(y_meas), float(wrap_angle(theta_meas))], dtype=float)
            self._reject_cluster.append(pose_vec)
            max_keep = max(2, self.cfg.allow_reinit_after_rejects)
            if len(self._reject_cluster) > max_keep:
                self._reject_cluster.pop(0)

            # Controlled recovery ONLY if N consecutive rejected poses form a tight consistent cluster
            if len(self._reject_cluster) >= max_keep:
                pts = np.asarray(self._reject_cluster, dtype=float)
                spread = float(np.max(np.linalg.norm(pts[:, :2] - np.mean(pts[:, :2], axis=0), axis=1)))
                if spread <= self.cfg.reinit_cluster_radius_m:
                    self._x[0] = float(x_meas)
                    self._x[1] = float(y_meas)
                    self._x[2] = float(wrap_angle(theta_meas))
                    self._P[:3, :3] = np.diag([0.04, 0.04, 0.06])
                    self._last_aruco_t = t_now
                    self._reject_cluster.clear()
                    return ArucoUpdateResult(True, maha_pos_sq, r_th, True, "consistent_relock")

            reason = "yaw_flip_gate" if not yaw_ok else "mahalanobis_pos_gate"
            return ArucoUpdateResult(False, maha_pos_sq, r_th, False, reason)

        # Accepted ArUco pose -> Joseph-form 3-DoF update
        self._reject_cluster.clear()
        H = np.zeros((3, 5), dtype=float)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        R = np.diag(
            [
                self.cfg.aruco_std_xy ** 2,
                self.cfg.aruco_std_xy ** 2,
                self.cfg.aruco_std_theta ** 2,
            ]
        )
        self._joseph_update(H, np.array([r_p[0], r_p[1], r_th], dtype=float), R)
        self._last_aruco_t = t_now
        return ArucoUpdateResult(True, maha_pos_sq, r_th, False, "accepted")

    def estimate(self, now: float | None = None) -> EKFState:
        """Return an immutable snapshot of the fused 5D state."""
        t_ref = self._t if now is None else float(now)
        aruco_age = float("inf") if self._last_aruco_t is None else max(0.0, t_ref - self._last_aruco_t)
        return EKFState(
            state=self._x.copy(),
            covariance=self._P.copy(),
            timestamp=self._t,
            last_aruco_time=self._last_aruco_t,
            aruco_age_s=aruco_age,
            initialized=self._initialized,
            rejected_aruco_count=self._rejected_aruco_count,
        )
