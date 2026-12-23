"""Analytic smooth reference trajectories with exact feedforward (v_ref, omega_ref)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sim_core.robot_model import wrap_angle


@dataclass(frozen=True)
class TrajectoryPoint:
    """Reference pose and feedforward velocity at time t."""

    x: float
    y: float
    theta: float
    v: float
    omega: float

    @property
    def pose(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta], dtype=float)

    @property
    def control(self) -> np.ndarray:
        return np.array([self.v, self.omega], dtype=float)


class FigureEightTrajectory:
    """Smooth Lissajous figure-8 trajectory: x(t) = A sin(W t), y(t) = B sin(2 W t)."""

    def __init__(self, amp_x: float = 2.0, amp_y: float = 1.2, period: float = 25.0) -> None:
        self.amp_x = float(amp_x)
        self.amp_y = float(amp_y)
        self.period = float(period)
        self.w = 2.0 * np.pi / self.period

    def sample(self, t: float) -> TrajectoryPoint:
        wt = self.w * t
        x = self.amp_x * np.sin(wt)
        y = self.amp_y * np.sin(2.0 * wt)

        dx = self.amp_x * self.w * np.cos(wt)
        dy = 2.0 * self.amp_y * self.w * np.cos(2.0 * wt)

        ddx = -self.amp_x * (self.w ** 2) * np.sin(wt)
        ddy = -4.0 * self.amp_y * (self.w ** 2) * np.sin(2.0 * wt)

        v_sq = dx * dx + dy * dy
        v = float(np.sqrt(v_sq))
        theta = float(wrap_angle(np.arctan2(dy, dx)))
        omega = float((dx * ddy - dy * ddx) / max(v_sq, 1e-9))
        return TrajectoryPoint(x=float(x), y=float(y), theta=theta, v=v, omega=omega)

    def horizon(self, t: float, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """Return reference pose sequence (n_steps+1, 3) and control sequence (n_steps, 2)."""
        poses = np.zeros((n_steps + 1, 3), dtype=float)
        controls = np.zeros((n_steps, 2), dtype=float)
        for k in range(n_steps + 1):
            pt = self.sample(t + k * dt)
            poses[k] = pt.pose
            if k < n_steps:
                controls[k] = pt.control
        return poses, controls


class CircleTrajectory:
    """Constant-speed circular trajectory for quick verification and steady-state error tests."""

    def __init__(self, radius: float = 1.5, speed: float = 0.6) -> None:
        self.radius = float(radius)
        self.speed = float(speed)
        self.omega = self.speed / self.radius

    def sample(self, t: float) -> TrajectoryPoint:
        ang = self.omega * t
        x = self.radius * np.cos(ang)
        y = self.radius * np.sin(ang)
        theta = float(wrap_angle(ang + 0.5 * np.pi))
        return TrajectoryPoint(x=float(x), y=float(y), theta=theta, v=self.speed, omega=self.omega)

    def horizon(self, t: float, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        poses = np.zeros((n_steps + 1, 3), dtype=float)
        controls = np.zeros((n_steps, 2), dtype=float)
        for k in range(n_steps + 1):
            pt = self.sample(t + k * dt)
            poses[k] = pt.pose
            if k < n_steps:
                controls[k] = pt.control
        return poses, controls


def disturbance_profile(t: float, mode: str = "nominal") -> np.ndarray:
    """Standard Phase 1 disturbance benchmark profiles d = [d_v, d_omega, d_y].

    Modes
    -----
    - 'nominal'   : zero disturbance.
    - 'perturbed' : combines longitudinal drag/payload step (t in [6, 13]s),
                    lateral slip patch (t in [10, 16]s), and yaw impact (t in [17, 21]s).
    """
    if mode == "nominal":
        return np.zeros(3, dtype=float)
    if mode == "perturbed":
        d_v = -0.9 if 6.0 <= t <= 13.0 else 0.0
        d_y = 0.22 if 10.0 <= t <= 16.0 else 0.0
        d_omega = 1.1 if 17.0 <= t <= 21.0 else 0.0
        return np.array([d_v, d_omega, d_y], dtype=float)
    raise ValueError(f"Unknown disturbance mode: {mode}")
