"""Discrete Model-Assisted Linear Extended State Observer (LESO) with Bandwidth Parameterization.

Estimates the 3-channel lumped disturbance vector:
    d_hat = [d_v_hat, d_omega_hat, d_y_hat]^T
where:
    - d_v_hat     : matched longitudinal acceleration disturbance [m/s^2]
    - d_omega_hat : matched yaw angular acceleration disturbance [rad/s^2]
    - d_y_hat     : UNMATCHED body-frame lateral slip velocity [m/s]

Mathematical highlights (Whiteboard-Ready):
1. Uses exact Zero-Order-Hold (ZOH) discretization of the known velocity loops:
       v_{k+1} = a_v v_k + b_v v_{cmd,k} + g_v d_{v,k}
   with a_v = exp(-dt / tau_v), b_v = 1 - a_v, g_v = tau_v (1 - a_v).
2. Unified Current-Step (Filtering) ESO gain parameterization driven by a single
   bandwidth knob omega_o > 0 (beta = exp(-omega_o * dt)):
       l_1 = 1 - beta^2
       l_2 = (1 - beta) * (1 - a * beta) / g
   Error transition matrix (I - L C) A has exact eigenvalues {a * beta, beta}, strictly
   inside the unit circle for ALL omega_o > 0 and dt > 0 (zero Euler instability!).
3. Unmatched lateral slip d_y is extracted by projecting the 2D kinematic position innovation
   onto the body lateral unit normal e_perp(theta_mid) = [-sin(theta_mid), cos(theta_mid)]^T,
   decoupling lateral slip from rapid turning on curved trajectories.
4. Outputs an adaptive disturbance-error safety margin delta_margin(e_d) for Robust D-CBF.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim_core.robot_model import RobotParams, wrap_angle


@dataclass(frozen=True)
class ESOEstimate:
    """Snapshot of filtered states, lumped disturbances, and Robust-CBF uncertainty margin."""

    state_hat: np.ndarray        # Filtered [px, py, theta, v, omega]
    d_hat: np.ndarray            # Lumped disturbance [d_v, d_omega, d_y]
    innovation_norm: float       # Dimensionless normalized innovation metric
    safety_margin: float         # Adaptive Robust D-CBF safety inflation delta_margin [m]


class DiscreteLESO:
    """Discrete Model-Assisted LESO for differential-drive matched & unmatched disturbances."""

    def __init__(
        self,
        dt: float = 0.05,
        omega_o: float = 16.0,
        omega_o_lat: float | None = None,
        params: RobotParams | None = None,
        d_bounds: tuple[float, float, float] = (5.0, 7.0, 1.0),
        lpf_alpha: float = 1.0,
        margin_min: float = 0.04,
        margin_max: float = 0.13,
        margin_gain: float = 0.035,
    ) -> None:
        self.dt = float(dt)
        self.omega_o = float(omega_o)
        self.omega_o_lat = float(omega_o if omega_o_lat is None else omega_o_lat)
        self.params = params or RobotParams()
        self.d_bounds = np.asarray(d_bounds, dtype=float)
        self.lpf_alpha = float(np.clip(lpf_alpha, 0.05, 1.0))
        self.margin_min = float(margin_min)
        self.margin_max = float(margin_max)
        self.margin_gain = float(margin_gain)

        # Exact ZOH velocity-loop coefficients
        self._a_v = float(np.exp(-self.dt / self.params.tau_v))
        self._b_v = 1.0 - self._a_v
        self._g_v = self.params.tau_v * (1.0 - self._a_v)

        self._a_w = float(np.exp(-self.dt / self.params.tau_omega))
        self._b_w = 1.0 - self._a_w
        self._g_w = self.params.tau_omega * (1.0 - self._a_w)

        # Discrete bandwidth poles beta = exp(-omega_o * dt) in (0, 1)
        self._beta_vel = float(np.exp(-self.omega_o * self.dt))
        self._beta_lat = float(np.exp(-self.omega_o_lat * self.dt))

        # Unified exact filtering-ESO gains (eigenvalues {a * beta, beta})
        self._lv1 = 1.0 - self._beta_vel ** 2
        self._lv2 = (1.0 - self._beta_vel) * (1.0 - self._a_v * self._beta_vel) / self._g_v

        self._lw1 = 1.0 - self._beta_vel ** 2
        self._lw2 = (1.0 - self._beta_vel) * (1.0 - self._a_w * self._beta_vel) / self._g_w

        # Lateral position-slip channel (a = 1, g = dt)
        self._lp1 = 1.0 - self._beta_lat ** 2
        self._lp2 = ((1.0 - self._beta_lat) ** 2) / self.dt

        # Internal observer states
        self._initialized = False
        self._p_hat = np.zeros(2, dtype=float)
        self._theta_prev = 0.0
        self._v_hat = 0.0
        self._w_hat = 0.0
        self._d_hat = np.zeros(3, dtype=float)
        self._d_filt = np.zeros(3, dtype=float)
        self._innov_ema = 0.0

    def reset(self, state0: np.ndarray | None = None) -> None:
        self._initialized = False
        self._p_hat = np.zeros(2, dtype=float)
        self._theta_prev = 0.0
        self._v_hat = 0.0
        self._w_hat = 0.0
        self._d_hat = np.zeros(3, dtype=float)
        self._d_filt = np.zeros(3, dtype=float)
        self._innov_ema = 0.0
        if state0 is not None:
            self._init_from_state(state0)

    def _init_from_state(self, state: np.ndarray) -> None:
        self._p_hat = np.array([state[0], state[1]], dtype=float)
        self._theta_prev = float(state[2])
        self._v_hat = float(state[3])
        self._w_hat = float(state[4])
        self._d_hat = np.zeros(3, dtype=float)
        self._d_filt = np.zeros(3, dtype=float)
        self._innov_ema = 0.0
        self._initialized = True

    def update(self, state_meas: np.ndarray, u_prev: np.ndarray) -> ESOEstimate:
        """Update ESO with current measurement state_meas=[px, py, theta, v, omega] and u_prev=[v_cmd, w_cmd]."""
        st = np.asarray(state_meas, dtype=float)
        u = np.asarray(u_prev, dtype=float)

        if not self._initialized:
            self._init_from_state(st)
            return ESOEstimate(
                state_hat=st.copy(),
                d_hat=self._d_filt.copy(),
                innovation_norm=0.0,
                safety_margin=self.margin_min,
            )

        p_meas = st[:2]
        theta_meas = float(st[2])
        v_meas = float(st[3])
        w_meas = float(st[4])

        v_hat_prev = self._v_hat

        # 1) Matched longitudinal velocity channel (v, d_v)
        v_pred = self._a_v * self._v_hat + self._b_v * float(u[0]) + self._g_v * self._d_hat[0]
        err_v = v_meas - v_pred
        self._v_hat = v_pred + self._lv1 * err_v
        self._d_hat[0] = float(np.clip(self._d_hat[0] + self._lv2 * err_v, -self.d_bounds[0], self.d_bounds[0]))

        # 2) Matched yaw angular velocity channel (omega, d_omega)
        w_pred = self._a_w * self._w_hat + self._b_w * float(u[1]) + self._g_w * self._d_hat[1]
        err_w = w_meas - w_pred
        self._w_hat = w_pred + self._lw1 * err_w
        self._d_hat[1] = float(np.clip(self._d_hat[1] + self._lw2 * err_w, -self.d_bounds[1], self.d_bounds[1]))

        # 3) Unmatched body-frame lateral slip channel (px, py, d_y) via midpoint kinematics
        dtheta = float(wrap_angle(theta_meas - self._theta_prev))
        theta_mid = float(wrap_angle(self._theta_prev + 0.5 * dtheta))
        v_mid = 0.5 * (v_hat_prev + self._v_hat)

        c_mid = np.cos(theta_mid)
        s_mid = np.sin(theta_mid)
        e_par = np.array([c_mid, s_mid], dtype=float)
        e_perp = np.array([-s_mid, c_mid], dtype=float)

        # Midpoint kinematic prediction including previous lateral slip estimate
        p_pred = self._p_hat + self.dt * (v_mid * e_par + self._d_hat[2] * e_perp)
        err_p = p_meas - p_pred
        err_lat = float(np.dot(err_p, e_perp))

        self._p_hat = p_pred + self._lp1 * err_p
        self._d_hat[2] = float(np.clip(self._d_hat[2] + self._lp2 * err_lat, -self.d_bounds[2], self.d_bounds[2]))
        self._theta_prev = theta_meas

        # Optional mild exponential low-pass smoothing on disturbance output
        self._d_filt = self.lpf_alpha * self._d_hat + (1.0 - self.lpf_alpha) * self._d_filt

        # Adaptive disturbance-error safety margin for Robust D-CBF:
        # Express innovation in physical disturbance-error units so unmodeled kicks/slip
        # trigger a fast-attack / slow-decay margin inflation until ESO locks on.
        dv_err_est = abs(err_v) / max(self._g_v, 1e-4)
        dw_err_est = abs(err_w) / max(self._g_w, 1e-4)
        dy_err_est = abs(err_lat) / max(self.dt, 1e-4)
        innov_inst = float(
            np.sqrt((dv_err_est / 1.0) ** 2 + (dw_err_est / 1.5) ** 2 + (dy_err_est / 0.14) ** 2)
        )
        # Fast-attack, smooth-decay envelope for Robust D-CBF safety buffer
        if innov_inst > self._innov_ema:
            self._innov_ema = 0.25 * self._innov_ema + 0.75 * innov_inst
        else:
            self._innov_ema = 0.84 * self._innov_ema + 0.16 * innov_inst
        safety_margin = float(
            np.clip(
                self.margin_min + self.margin_gain * max(self._innov_ema - 0.40, 0.0),
                self.margin_min,
                self.margin_max,
            )
        )

        state_hat = np.array(
            [self._p_hat[0], self._p_hat[1], theta_meas, self._v_hat, self._w_hat],
            dtype=float,
        )
        return ESOEstimate(
            state_hat=state_hat,
            d_hat=self._d_filt.copy(),
            innovation_norm=self._innov_ema,
            safety_margin=safety_margin,
        )


def compute_disturbance_compensated_target(
    ref_poses: np.ndarray,
    ref_controls: np.ndarray,
    d_hat: np.ndarray,
    params: RobotParams,
    max_crab_angle: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Offset-free MPC target calculator for BOTH matched (d_v, d_w) and unmatched (d_y) disturbances.

    Geometry (Right-Triangle Lateral-Slip Cancellation):
    To track ground-frame tangent speed v_r along heading theta_r despite body-frame lateral
    slip d_y, the robot's body velocity vector (v, d_y) must satisfy:
        v * cos(dtheta) - d_y * sin(dtheta) = v_r
        v * sin(dtheta) + d_y * cos(dtheta) = 0
    Squaring and adding yields v^2 + d_y^2 = v_r^2, so:
        dtheta_crab = -arcsin(clip(d_y / v_eff, -sin(max_crab), sin(max_crab)))
        v_eq        = sqrt(max(v_r^2 - d_y^2, 0.04))   (when v_r >= 0)
    And steady-state actuator feedforward cancels matched disturbances:
        v_cmd_eq     = clip(v_eq - tau_v * d_v, v_min, v_max)
        omega_cmd_eq = clip(omega_r - tau_omega * d_w, -omega_max, omega_max)
    """
    d_v, d_w, d_y = float(d_hat[0]), float(d_hat[1]), float(d_hat[2])
    comp_poses = ref_poses.copy()
    comp_ctrls = np.zeros_like(ref_controls)

    n_steps = len(ref_controls)
    sin_max = float(np.sin(max_crab_angle))

    for k in range(n_steps + 1):
        idx_u = min(k, n_steps - 1)
        v_r = float(ref_controls[idx_u, 0])
        w_r = float(ref_controls[idx_u, 1])

        v_eff = max(abs(v_r), 0.25)
        ratio = float(np.clip(d_y / v_eff, -sin_max, sin_max))
        # Sign matches forward/reverse motion
        sign_v = 1.0 if v_r >= 0.0 else -1.0
        crab = -sign_v * float(np.arcsin(ratio))
        comp_poses[k, 2] = float(wrap_angle(ref_poses[k, 2] + crab))

        if k < n_steps:
            v_eq_mag = float(np.sqrt(max(v_r * v_r - (ratio * v_eff) ** 2, 0.04)))
            v_eq = sign_v * min(v_eq_mag, abs(v_r)) if abs(v_r) > 0.05 else v_r
            v_cmd_ff = float(np.clip(v_eq - params.tau_v * d_v, params.v_min, params.v_max))
            w_cmd_ff = float(np.clip(w_r - params.tau_omega * d_w, -params.omega_max, params.omega_max))
            comp_ctrls[k, 0] = v_cmd_ff
            comp_ctrls[k, 1] = w_cmd_ff

    return comp_poses, comp_ctrls
