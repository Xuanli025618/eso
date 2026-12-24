"""Phase 1 & 2 baseline controllers for differential-drive trajectory tracking and avoidance.

Implements clean, progressively advanced baselines:
1. KanayamaPIDController    : Body-frame nonlinear feedback + feedforward + anti-windup integral.
2. KanayamaPIDAPFController : Kanayama-PID + Artificial Potential Field (APF) reactive avoidance.
3. LTVLQRController         : Discrete-time Linear Time-Varying LQR via DARE along reference.
4. PureNMPCController       : CasADi (IPOPT) multiple-shooting kinematic NMPC (optional hard Euclidean obstacles).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import time
import numpy as np
from scipy.linalg import solve_discrete_are
import casadi as ca

from sim_core.robot_model import (
    RobotParams,
    body_frame_error,
    clip_control,
    linearize_body_error_discrete,
    wrap_angle,
)


@dataclass
class ControlOutput:
    """Standardized return container for all controllers."""

    u: np.ndarray                         # Applied command [v_cmd, omega_cmd]
    solve_time_ms: float                  # Computation latency [ms]
    pred_traj: np.ndarray | None = None   # Optional predicted horizon (N+1, 3+)
    feasible: bool = True                 # True iff solver produced an accepted solution (never faked on fallback)
    d_hat: np.ndarray | None = None       # Optional ESO disturbance estimate [d_v, d_w, d_y]
    min_cbf_h: float | None = None        # Optional instantaneous min CBF margin [m]
    max_slack: float = 0.0                # Optional max CBF slack variable [m]
    solver_status: str = "solved_exact"   # Granular status: solved_exact | solved_inaccurate | max_iter_accepted | fallback
    fallback_used: bool = False           # True iff reactive emergency fallback took over after QP failure


class KanayamaPIDController:
    """Lyapunov-motivated body-frame nonlinear feedback + feedforward + mild integral action."""

    def __init__(
        self,
        dt: float = 0.05,
        params: RobotParams | None = None,
        kx: float = 1.6,
        ky: float = 3.2,
        ktheta: float = 2.4,
        kix: float = 0.25,
        kiy: float = 0.35,
        int_limit: float = 0.5,
    ) -> None:
        self.dt = float(dt)
        self.params = params or RobotParams()
        self.kx = float(kx)
        self.ky = float(ky)
        self.ktheta = float(ktheta)
        self.kix = float(kix)
        self.kiy = float(kiy)
        self.int_limit = float(int_limit)
        self._ix = 0.0
        self._iy = 0.0

    def reset(self) -> None:
        self._ix = 0.0
        self._iy = 0.0

    def compute(
        self,
        state: np.ndarray,
        ref_poses: np.ndarray,
        ref_controls: np.ndarray,
        obstacles: Sequence | None = None,
    ) -> ControlOutput:
        del obstacles
        t0 = time.perf_counter()
        ref_pose = ref_poses[0]
        v_r, w_r = float(ref_controls[0, 0]), float(ref_controls[0, 1])

        e_x, e_y, e_theta = body_frame_error(state[:3], ref_pose)

        self._ix = float(np.clip(self._ix + e_x * self.dt, -self.int_limit, self.int_limit))
        self._iy = float(np.clip(self._iy + e_y * self.dt, -self.int_limit, self.int_limit))

        v_cmd = v_r * np.cos(e_theta) + self.kx * e_x + self.kix * self._ix
        w_cmd = w_r + v_r * (self.ky * e_y + self.ktheta * np.sin(e_theta)) + self.kiy * self._iy

        u = clip_control(np.array([v_cmd, w_cmd], dtype=float), self.params)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(u=u, solve_time_ms=elapsed_ms)


class KanayamaPIDAPFController(KanayamaPIDController):
    """Kanayama-PID combined with Artificial Potential Field (APF) reactive obstacle avoidance."""

    def __init__(
        self,
        dt: float = 0.05,
        params: RobotParams | None = None,
        influence_dist: float = 0.72,
        repulsive_gain: float = 0.55,
        tangential_gain: float = 0.35,
        safety_margin: float = 0.06,
        **kwargs,
    ) -> None:
        super().__init__(dt=dt, params=params, **kwargs)
        self.influence_dist = float(influence_dist)
        self.repulsive_gain = float(repulsive_gain)
        self.tangential_gain = float(tangential_gain)
        self.safety_margin = float(safety_margin)

    def compute(
        self,
        state: np.ndarray,
        ref_poses: np.ndarray,
        ref_controls: np.ndarray,
        obstacles: Sequence | None = None,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        base = super().compute(state, ref_poses, ref_controls, obstacles=None)
        if not obstacles:
            return base

        p = state[:2]
        theta = float(state[2])
        f_rep = np.zeros(2, dtype=float)
        min_clear = float("inf")

        for obs in obstacles:
            o_pos = obs.pos + 0.15 * obs.vel
            diff = p - o_pos
            dist = float(np.linalg.norm(diff))
            r_safe = self.params.body_radius + float(obs.radius) + self.safety_margin
            clear = dist - r_safe
            min_clear = min(min_clear, clear)

            if clear < self.influence_dist:
                d_eff = max(clear, 0.03)
                n_vec = diff / max(dist, 1e-6)
                mag = self.repulsive_gain * (1.0 / d_eff - 1.0 / self.influence_dist) / (d_eff ** 2)
                mag = min(mag, 3.5)
                t_vec = np.array([-n_vec[1], n_vec[0]], dtype=float)
                heading_vec = np.array([np.cos(theta), np.sin(theta)], dtype=float)
                if np.dot(t_vec, heading_vec) < 0.0:
                    t_vec = -t_vec
                f_rep += mag * n_vec + (self.tangential_gain * min(mag, 2.0)) * t_vec

        if np.linalg.norm(f_rep) > 1e-6:
            c, s = np.cos(theta), np.sin(theta)
            f_bx = c * f_rep[0] + s * f_rep[1]
            f_by = -s * f_rep[0] + c * f_rep[1]
            v_cmd = base.u[0] + 0.35 * f_bx
            w_cmd = base.u[1] + 1.45 * f_by
            if min_clear < 0.12 and f_bx < 0.0:
                v_cmd = min(v_cmd, 0.12)
            u = clip_control(np.array([v_cmd, w_cmd], dtype=float), self.params)
        else:
            u = base.u

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=u,
            solve_time_ms=elapsed_ms,
            min_cbf_h=min_clear if np.isfinite(min_clear) else None,
        )


class LTVLQRController:
    """Discrete-time Linear Time-Varying LQR around the instantaneous reference velocity."""

    def __init__(
        self,
        dt: float = 0.05,
        params: RobotParams | None = None,
        q_diag: tuple[float, float, float] = (18.0, 28.0, 6.0),
        r_diag: tuple[float, float] = (1.0, 0.8),
    ) -> None:
        self.dt = float(dt)
        self.params = params or RobotParams()
        self.Q = np.diag(np.asarray(q_diag, dtype=float))
        self.R = np.diag(np.asarray(r_diag, dtype=float))

    def reset(self) -> None:
        pass

    def compute(
        self,
        state: np.ndarray,
        ref_poses: np.ndarray,
        ref_controls: np.ndarray,
        obstacles: Sequence | None = None,
    ) -> ControlOutput:
        del obstacles
        t0 = time.perf_counter()
        ref_pose = ref_poses[0]
        v_r, w_r = float(ref_controls[0, 0]), float(ref_controls[0, 1])

        e = body_frame_error(state[:3], ref_pose)

        # Note: At v_r == 0, nonholonomic differential-drive linear model loses lateral controllability!
        # Use a tiny speed floor purely for the Riccati linearization to stay well-conditioned.
        v_lin = v_r if abs(v_r) >= 0.05 else (0.05 if v_r >= 0.0 else -0.05)
        a_d, b_d = linearize_body_error_discrete(v_lin, w_r, self.dt)

        p_mat = solve_discrete_are(a_d, b_d, self.Q, self.R)
        k_gain = np.linalg.solve(self.R + b_d.T @ p_mat @ b_d, b_d.T @ p_mat @ a_d)

        du = -k_gain @ e
        u = clip_control(np.array([v_r + du[0], w_r + du[1]], dtype=float), self.params)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(u=u, solve_time_ms=elapsed_ms)


class PureNMPCController:
    """CasADi + IPOPT Multiple-Shooting Nonlinear MPC (nominal 3-state kinematic model).

    Builds the parametric NLP solver ONCE in __init__ for efficient online solving,
    uses continuous heading unwrapping to eliminate +/-pi jumps, and applies shift warm-start.
    """

    def __init__(
        self,
        dt: float = 0.05,
        horizon: int = 20,
        params: RobotParams | None = None,
        q_diag: tuple[float, float, float] = (25.0, 25.0, 6.0),
        q_term_scale: float = 2.0,
        r_diag: tuple[float, float] = (0.5, 0.3),
        r_delta_diag: tuple[float, float] = (1.5, 1.0),
        max_obstacles: int = 0,
        safety_margin: float = 0.04,
    ) -> None:
        self.dt = float(dt)
        self.N = int(horizon)
        self.params = params or RobotParams()
        self.q_diag = np.asarray(q_diag, dtype=float)
        self.q_term = self.q_diag * float(q_term_scale)
        self.r_diag = np.asarray(r_diag, dtype=float)
        self.r_delta = np.asarray(r_delta_diag, dtype=float)
        self.max_obstacles = int(max_obstacles)
        self.safety_margin = float(safety_margin)

        self._u_prev = np.zeros(2, dtype=float)
        self._warm_x: np.ndarray | None = None
        self._warm_u: np.ndarray | None = None

        self._build_solver()

    def reset(self) -> None:
        self._u_prev = np.zeros(2, dtype=float)
        self._warm_x = None
        self._warm_u = None

    @staticmethod
    def _rk4_casadi(x: ca.SX, u: ca.SX, dt: float) -> ca.SX:
        def f(st: ca.SX, ctrl: ca.SX) -> ca.SX:
            return ca.vertcat(ctrl[0] * ca.cos(st[2]), ctrl[0] * ca.sin(st[2]), ctrl[1])

        k1 = f(x, u)
        k2 = f(x + 0.5 * dt * k1, u)
        k3 = f(x + 0.5 * dt * k2, u)
        k4 = f(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _build_solver(self) -> None:
        N = self.N
        X = ca.SX.sym("X", 3, N + 1)
        U = ca.SX.sym("U", 2, N)

        # Parameters: x0 (3), u_prev (2), X_ref (3, N+1), U_ref (2, N), optional obstacles
        x0_p = ca.SX.sym("x0", 3)
        u_prev_p = ca.SX.sym("u_prev", 2)
        x_ref_p = ca.SX.sym("x_ref", 3, N + 1)
        u_ref_p = ca.SX.sym("u_ref", 2, N)

        M = self.max_obstacles
        obs_xy_p = ca.SX.sym("obs_xy", 2 * M, N + 1) if M > 0 else None
        obs_r_p = ca.SX.sym("obs_r", M) if M > 0 else None

        Q = ca.diag(ca.DM(self.q_diag))
        Q_f = ca.diag(ca.DM(self.q_term))
        R = ca.diag(ca.DM(self.r_diag))
        R_d = ca.diag(ca.DM(self.r_delta))

        cost = 0
        g_list = []
        lbg_list = []
        ubg_list = []

        # Initial state equality constraint
        g_list.append(X[:, 0] - x0_p)
        lbg_list.extend([0.0, 0.0, 0.0])
        ubg_list.extend([0.0, 0.0, 0.0])

        dv_max = self.params.a_max * self.dt
        dw_max = self.params.alpha_max * self.dt

        for k in range(N):
            ex = X[:, k] - x_ref_p[:, k]
            eu = U[:, k] - u_ref_p[:, k]
            du = U[:, k] - (u_prev_p if k == 0 else U[:, k - 1])

            cost += ca.mtimes([ex.T, Q, ex]) + ca.mtimes([eu.T, R, eu]) + ca.mtimes([du.T, R_d, du])

            # Multiple-shooting dynamics continuity
            x_next = self._rk4_casadi(X[:, k], U[:, k], self.dt)
            g_list.append(X[:, k + 1] - x_next)
            lbg_list.extend([0.0, 0.0, 0.0])
            ubg_list.extend([0.0, 0.0, 0.0])

            # Actuator acceleration (rate) limits
            g_list.append(du)
            lbg_list.extend([-dv_max, -dw_max])
            ubg_list.extend([dv_max, dw_max])

            # Optional hard Euclidean distance obstacle constraints (standard Pure-NMPC baseline)
            if M > 0:
                p_next = X[:2, k + 1]
                for j in range(M):
                    o_jk = obs_xy_p[2 * j : 2 * j + 2, k + 1]
                    r_safe = self.params.body_radius + obs_r_p[j] + self.safety_margin
                    dist_sq = ca.sumsqr(p_next - o_jk) - r_safe * r_safe
                    g_list.append(dist_sq)
                    lbg_list.append(0.0)
                    ubg_list.append(ca.inf)

        # Terminal cost
        ex_f = X[:, N] - x_ref_p[:, N]
        cost += ca.mtimes([ex_f.T, Q_f, ex_f])

        # Decision vector ordering: flatten(X) column-major then flatten(U) column-major
        opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        p_parts = [
            x0_p,
            u_prev_p,
            ca.reshape(x_ref_p, -1, 1),
            ca.reshape(u_ref_p, -1, 1),
        ]
        if M > 0:
            p_parts.extend([ca.reshape(obs_xy_p, -1, 1), obs_r_p])
        params_vec = ca.vertcat(*p_parts)
        g_vec = ca.vertcat(*g_list)

        nlp = {"x": opt_vars, "f": cost, "g": g_vec, "p": params_vec}
        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": 80,
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.warm_start_init_point": "yes",
        }
        self._solver = ca.nlpsol("pure_nmpc", "ipopt", nlp, opts)

        n_x_vars = 3 * (N + 1)
        lbx = [-ca.inf] * n_x_vars
        ubx = [ca.inf] * n_x_vars
        for _ in range(N):
            lbx.extend([self.params.v_min, -self.params.omega_max])
            ubx.extend([self.params.v_max, self.params.omega_max])

        self._lbx = np.asarray(lbx, dtype=float)
        self._ubx = np.asarray(ubx, dtype=float)
        self._lbg = np.asarray(lbg_list, dtype=float)
        self._ubg = np.asarray(ubg_list, dtype=float)

    @staticmethod
    def _unwrap_ref_headings(theta0: float, ref_poses: np.ndarray) -> np.ndarray:
        """Make reference heading sequence continuous relative to current robot heading theta0."""
        unwrapped = ref_poses.copy()
        prev_ang = theta0
        for k in range(len(unwrapped)):
            diff = float(wrap_angle(unwrapped[k, 2] - prev_ang))
            unwrapped[k, 2] = prev_ang + diff
            prev_ang = unwrapped[k, 2]
        return unwrapped

    def _pack_obstacles(self, p0: np.ndarray, obstacles: Sequence | None) -> tuple[np.ndarray, np.ndarray]:
        """Pack up to max_obstacles closest obstacles into fixed-size horizon arrays."""
        M = self.max_obstacles
        obs_xy = np.full((2 * M, self.N + 1), 1e3, dtype=float)
        obs_r = np.zeros(M, dtype=float)
        if not obstacles or M == 0:
            return obs_xy, obs_r

        ranked = sorted(obstacles, key=lambda o: float(np.linalg.norm(o.pos - p0)))[:M]
        for j, obs in enumerate(ranked):
            pred = obs.predict(self.dt, self.N)
            obs_xy[2 * j, :] = pred[:, 0]
            obs_xy[2 * j + 1, :] = pred[:, 1]
            obs_r[j] = float(obs.radius)
        return obs_xy, obs_r

    def compute(
        self,
        state: np.ndarray,
        ref_poses: np.ndarray,
        ref_controls: np.ndarray,
        obstacles: Sequence | None = None,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        N = self.N
        x0 = state[:3].astype(float).copy()
        ref_unwrapped = self._unwrap_ref_headings(float(x0[2]), ref_poses)

        p_list = [
            x0,
            self._u_prev,
            ref_unwrapped.T.reshape(-1, order="F"),
            ref_controls.T.reshape(-1, order="F"),
        ]
        if self.max_obstacles > 0:
            obs_xy, obs_r = self._pack_obstacles(x0[:2], obstacles)
            p_list.extend([obs_xy.reshape(-1, order="F"), obs_r])
        p_val = np.concatenate(p_list)

        # Shift warm-start guess
        if self._warm_x is None or self._warm_u is None:
            x_guess = ref_unwrapped.copy()
            x_guess[0] = x0
            u_guess = ref_controls.copy()
        else:
            x_guess = np.vstack([self._warm_x[1:], self._warm_x[-1:]])
            shift_ang = float(x0[2] - x_guess[0, 2])
            if abs(shift_ang) > np.pi:
                x_guess[:, 2] += np.round(shift_ang / (2.0 * np.pi)) * 2.0 * np.pi
            u_guess = np.vstack([self._warm_u[1:], self._warm_u[-1:]])

        z_guess = np.concatenate(
            [
                x_guess.T.reshape(-1, order="F"),
                u_guess.T.reshape(-1, order="F"),
            ]
        )

        sol = self._solver(
            x0=z_guess,
            lbx=self._lbx,
            ubx=self._ubx,
            lbg=self._lbg,
            ubg=self._ubg,
            p=p_val,
        )
        stats = self._solver.stats()
        status = str(stats.get("return_status", ""))
        feasible = bool(stats.get("success", False)) or status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")

        z_opt = np.asarray(sol["x"], dtype=float).ravel()
        n_x_vars = 3 * (N + 1)
        x_opt = z_opt[:n_x_vars].reshape((3, N + 1), order="F").T
        u_opt = z_opt[n_x_vars:].reshape((2, N), order="F").T

        if feasible and np.all(np.isfinite(u_opt[0])):
            self._warm_x = x_opt
            self._warm_u = u_opt
            u_cmd = clip_control(u_opt[0], self.params)
        else:
            # Hard-constraint infeasibility fallback: decelerate safely to avoid NaNs
            self._warm_x = None
            self._warm_u = None
            u_cmd = clip_control(np.array([0.45 * self._u_prev[0], 0.45 * self._u_prev[1]]), self.params)

        self._u_prev = u_cmd.copy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=u_cmd,
            solve_time_ms=elapsed_ms,
            pred_traj=x_opt,
            feasible=feasible,
        )
