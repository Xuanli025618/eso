"""Differential-drive mobile robot kinematics, perturbed dynamics, and linearization.

State conventions
-----------------
1. Nominal 3-state kinematic vector:
       x = [px, py, theta]^T
   Control input:
       u = [v, omega]^T

2. Perturbed 5-state dynamic vector (captures STM32 velocity-loop lag + disturbances):
       z = [px, py, theta, v, omega]^T
   Command input:
       u_cmd = [v_cmd, omega_cmd]^T
   Lumped disturbance:
       d = [d_v, d_omega, d_y]^T
   where:
       - d_v     : matched longitudinal acceleration disturbance (drag, slope, payload)
       - d_omega : matched yaw angular acceleration disturbance (asymmetric drag, yaw kick)
       - d_y     : UNMATCHED body-frame lateral slip velocity (floor slip, lateral push)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RobotParams:
    """Physical and actuator parameters calibrated to a typical T3 indoor ROS 2 diff-drive robot."""

    track_width: float = 0.24     # Distance between left and right wheels L [m]
    wheel_radius: float = 0.04    # Wheel radius r [m]
    body_radius: float = 0.16     # Bounding safety radius r_rob [m]
    mass: float = 3.0             # Nominal chassis mass [kg]

    v_max: float = 1.0            # Max linear velocity [m/s]
    v_min: float = -0.5           # Min linear velocity [m/s]
    omega_max: float = 2.0        # Max yaw rate [rad/s]
    a_max: float = 1.5            # Max linear acceleration [m/s^2]
    alpha_max: float = 3.5        # Max angular acceleration [rad/s^2]

    tau_v: float = 0.08           # Bottom-level STM32 linear velocity loop time constant [s]
    tau_omega: float = 0.08       # Bottom-level STM32 yaw velocity loop time constant [s]


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) cleanly into [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def clip_control(u: np.ndarray, params: RobotParams) -> np.ndarray:
    """Clip [v, omega] control command to physical actuator limits."""
    v = float(np.clip(u[0], params.v_min, params.v_max))
    omega = float(np.clip(u[1], -params.omega_max, params.omega_max))
    return np.array([v, omega], dtype=float)


def body_frame_error(state: np.ndarray, ref_pose: np.ndarray) -> np.ndarray:
    """Compute Kanayama body-frame tracking error e = [e_x, e_y, e_theta]^T.

    e = R(theta)^T * (p_ref - p), with e_theta = wrap(theta_ref - theta).
    """
    dx = ref_pose[0] - state[0]
    dy = ref_pose[1] - state[1]
    theta = state[2]
    c = np.cos(theta)
    s = np.sin(theta)
    e_x = c * dx + s * dy
    e_y = -s * dx + c * dy
    e_theta = float(wrap_angle(ref_pose[2] - theta))
    return np.array([e_x, e_y, e_theta], dtype=float)


def kinematic_rhs(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Continuous-time 3-state nominal unicycle kinematics."""
    theta = x[2]
    v, omega = u[0], u[1]
    return np.array([v * np.cos(theta), v * np.sin(theta), omega], dtype=float)


def rk4_step_kinematic(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """One 4th-order Runge-Kutta integration step for 3-state kinematics."""
    k1 = kinematic_rhs(x, u)
    k2 = kinematic_rhs(x + 0.5 * dt * k1, u)
    k3 = kinematic_rhs(x + 0.5 * dt * k2, u)
    k4 = kinematic_rhs(x + dt * k3, u)
    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    x_next[2] = float(wrap_angle(x_next[2]))
    return x_next


def perturbed_dynamic_rhs(
    z: np.ndarray,
    u_cmd: np.ndarray,
    d: np.ndarray,
    params: RobotParams,
) -> np.ndarray:
    """Continuous-time 5-state velocity-coupled model with matched & unmatched disturbances.

    Parameters
    ----------
    z : array of shape (5,)
        [px, py, theta, v, omega].
    u_cmd : array of shape (2,)
        [v_cmd, omega_cmd].
    d : array of shape (3,)
        [d_v, d_omega, d_y] where d_y is body-frame lateral slip velocity [m/s].
    """
    _, _, theta, v, omega = z
    v_cmd, omega_cmd = u_cmd
    d_v, d_omega, d_y = d

    c = np.cos(theta)
    s = np.sin(theta)

    px_dot = v * c - d_y * s
    py_dot = v * s + d_y * c
    theta_dot = omega
    v_dot = (v_cmd - v) / params.tau_v + d_v
    omega_dot = (omega_cmd - omega) / params.tau_omega + d_omega
    return np.array([px_dot, py_dot, theta_dot, v_dot, omega_dot], dtype=float)


def rk4_step_perturbed(
    z: np.ndarray,
    u_cmd: np.ndarray,
    dt: float,
    params: RobotParams,
    d: np.ndarray | None = None,
) -> np.ndarray:
    """One RK4 integration step for the 5-state perturbed dynamic model."""
    dist = np.zeros(3, dtype=float) if d is None else np.asarray(d, dtype=float)
    u_sat = clip_control(u_cmd, params)

    k1 = perturbed_dynamic_rhs(z, u_sat, dist, params)
    k2 = perturbed_dynamic_rhs(z + 0.5 * dt * k1, u_sat, dist, params)
    k3 = perturbed_dynamic_rhs(z + 0.5 * dt * k2, u_sat, dist, params)
    k4 = perturbed_dynamic_rhs(z + dt * k3, u_sat, dist, params)

    z_next = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    z_next[2] = float(wrap_angle(z_next[2]))
    return z_next


def linearize_body_error_discrete(v_ref: float, omega_ref: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Discrete-time LTV body-frame error matrices (A_d, B_d) via 2nd-order Taylor / exact Euler-like expm.

    Continuous-time linearized error dynamics around e = 0, delta_u = [v - v_ref, omega - omega_ref]:
        e_dot = A_c * e + B_c * delta_u
    with:
        A_c = [[0, omega_ref, 0],
               [-omega_ref, 0, v_ref],
               [0, 0, 0]]
        B_c = [[-1, 0],
               [0, 0],
               [0, -1]]
    Uses exact matrix exponential on augmented matrix [[A_c, B_c], [0, 0]] * dt for zero discretization bias.
    """
    from scipy.linalg import expm

    a_c = np.array(
        [
            [0.0, omega_ref, 0.0],
            [-omega_ref, 0.0, v_ref],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    b_c = np.array(
        [
            [-1.0, 0.0],
            [0.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=float,
    )
    m_aug = np.zeros((5, 5), dtype=float)
    m_aug[:3, :3] = a_c * dt
    m_aug[:3, 3:] = b_c * dt
    exp_m = expm(m_aug)
    return exp_m[:3, :3], exp_m[:3, 3:]
