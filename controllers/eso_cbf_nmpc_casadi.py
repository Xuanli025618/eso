"""CasADi (IPOPT) Nonlinear MPC prototypes with Discrete ESO and Robust Soft D-CBF.

Implements two cleanly ablated nonlinear MPC controllers:
1. ESONMPCController     : 5-state perturbed dynamics + Discrete LESO (matched + unmatched lateral slip)
                           + standard HARD Euclidean distance obstacle constraints.
                           (Isolates ESO disturbance rejection & exposes hard-constraint infeasibility.)
2. ESOCBFNMPCController  : Full nonlinear ESO + Robust Soft D-CBF prototype solved via IPOPT.
                           (Reference nonlinear gold-standard for validating our fast OSQP solver.)
"""

from __future__ import annotations

from typing import Sequence
import time
import numpy as np
import casadi as ca

from sim_core.robot_model import RobotParams, clip_control, wrap_angle
from controllers.baselines import ControlOutput
from controllers.eso_observer import DiscreteLESO, compute_disturbance_compensated_target


class _BaseESONMPC:
    """Shared 5-state CasADi multiple-shooting NMPC base with DiscreteLESO integration."""

    def __init__(
        self,
        dt: float = 0.05,
        horizon: int = 20,
        params: RobotParams | None = None,
        omega_o: float = 16.0,
        q_diag: tuple[float, float, float, float, float] = (32.0, 32.0, 5.0, 0.8, 0.4),
        q_term_scale: float = 2.2,
        r_diag: tuple[float, float] = (0.35, 0.25),
        r_delta_diag: tuple[float, float] = (1.2, 0.8),
        max_obstacles: int = 6,
        use_cbf: bool = True,
        cbf_gamma: float = 0.22,
        slack_w1: float = 2500.0,
        slack_w2: float = 60000.0,
        safety_margin: float = 0.05,
        lpf_alpha: float = 1.0,
    ) -> None:
        self.dt = float(dt)
        self.N = int(horizon)
        self.params = params or RobotParams()
        self.q_diag = np.asarray(q_diag, dtype=float)
        self.q_term = self.q_diag * float(q_term_scale)
        self.r_diag = np.asarray(r_diag, dtype=float)
        self.r_delta = np.asarray(r_delta_diag, dtype=float)
        self.max_obstacles = int(max_obstacles)
        self.use_cbf = bool(use_cbf)
        self.cbf_gamma = float(cbf_gamma)
        self.slack_w1 = float(slack_w1)
        self.slack_w2 = float(slack_w2)
        self.safety_margin = float(safety_margin)

        self.eso = DiscreteLESO(
            dt=self.dt,
            omega_o=omega_o,
            params=self.params,
            lpf_alpha=lpf_alpha,
            margin_min=self.safety_margin,
        )

        self._u_prev = np.zeros(2, dtype=float)
        self._warm_x: np.ndarray | None = None
        self._warm_u: np.ndarray | None = None
        self._warm_s: np.ndarray | None = None

        self._build_solver()

    def reset(self) -> None:
        self.eso.reset()
        self._u_prev = np.zeros(2, dtype=float)
        self._warm_x = None
        self._warm_u = None
        self._warm_s = None

    def _rk4_5state(self, x: ca.SX, u: ca.SX, d: ca.SX, dt: float) -> ca.SX:
        tau_v = self.params.tau_v
        tau_w = self.params.tau_omega

        def f(st: ca.SX, ctrl: ca.SX) -> ca.SX:
            th, v, w = st[2], st[3], st[4]
            c, s = ca.cos(th), ca.sin(th)
            return ca.vertcat(
                v * c - d[2] * s,
                v * s + d[2] * c,
                w,
                (ctrl[0] - v) / tau_v + d[0],
                (ctrl[1] - w) / tau_w + d[1],
            )

        k1 = f(x, u)
        k2 = f(x + 0.5 * dt * k1, u)
        k3 = f(x + 0.5 * dt * k2, u)
        k4 = f(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _build_solver(self) -> None:
        N = self.N
        M = self.max_obstacles
        X = ca.SX.sym("X", 5, N + 1)
        U = ca.SX.sym("U", 2, N)
        S = ca.SX.sym("S", M, N) if (self.use_cbf and M > 0) else None

        x0_p = ca.SX.sym("x0", 5)
        u_prev_p = ca.SX.sym("u_prev", 2)
        d_hat_p = ca.SX.sym("d_hat", 3)
        x_ref_p = ca.SX.sym("x_ref", 5, N + 1)
        u_ref_p = ca.SX.sym("u_ref", 2, N)
        obs_xy_p = ca.SX.sym("obs_xy", 2 * M, N + 1) if M > 0 else None
        obs_r_p = ca.SX.sym("obs_r", M) if M > 0 else None
        margin_p = ca.SX.sym("margin", 1)

        Q = ca.diag(ca.DM(self.q_diag))
        Q_f = ca.diag(ca.DM(self.q_term))
        R = ca.diag(ca.DM(self.r_diag))
        R_d = ca.diag(ca.DM(self.r_delta))

        cost = 0
        g_list = []
        lbg_list = []
        ubg_list = []

        # Initial state equality
        g_list.append(X[:, 0] - x0_p)
        lbg_list.extend([0.0] * 5)
        ubg_list.extend([0.0] * 5)

        dv_max = self.params.a_max * self.dt
        dw_max = self.params.alpha_max * self.dt
        eps_dist = 1e-4

        for k in range(N):
            ex = X[:, k] - x_ref_p[:, k]
            eu = U[:, k] - u_ref_p[:, k]
            du = U[:, k] - (u_prev_p if k == 0 else U[:, k - 1])

            cost += ca.mtimes([ex.T, Q, ex]) + ca.mtimes([eu.T, R, eu]) + ca.mtimes([du.T, R_d, du])

            # 5-state perturbed dynamics continuity
            x_next = self._rk4_5state(X[:, k], U[:, k], d_hat_p, self.dt)
            g_list.append(X[:, k + 1] - x_next)
            lbg_list.extend([0.0] * 5)
            ubg_list.extend([0.0] * 5)

            # Command rate limits
            g_list.append(du)
            lbg_list.extend([-dv_max, -dw_max])
            ubg_list.extend([dv_max, dw_max])

            if M > 0:
                p_k = X[:2, k]
                p_next = X[:2, k + 1]
                for j in range(M):
                    o_k = obs_xy_p[2 * j : 2 * j + 2, k]
                    o_next = obs_xy_p[2 * j : 2 * j + 2, k + 1]
                    r_safe = self.params.body_radius + obs_r_p[j] + margin_p[0]
                    if self.use_cbf:
                        h_k = ca.sqrt(ca.sumsqr(p_k - o_k) + eps_dist) - r_safe
                        h_next = ca.sqrt(ca.sumsqr(p_next - o_next) + eps_dist) - r_safe
                        s_jk = S[j, k]
                        cost += self.slack_w1 * s_jk + self.slack_w2 * (s_jk * s_jk)
                        g_list.append(h_next - (1.0 - self.cbf_gamma) * h_k + s_jk)
                        lbg_list.append(0.0)
                        ubg_list.append(ca.inf)
                    else:
                        # Hard Euclidean distance constraint (no slack)
                        dist_sq = ca.sumsqr(p_next - o_next) - r_safe * r_safe
                        g_list.append(dist_sq)
                        lbg_list.append(0.0)
                        ubg_list.append(ca.inf)

        ex_f = X[:, N] - x_ref_p[:, N]
        cost += ca.mtimes([ex_f.T, Q_f, ex_f])

        var_parts = [ca.reshape(X, -1, 1), ca.reshape(U, -1, 1)]
        if S is not None:
            var_parts.append(ca.reshape(S, -1, 1))
        opt_vars = ca.vertcat(*var_parts)

        p_parts = [
            x0_p,
            u_prev_p,
            d_hat_p,
            ca.reshape(x_ref_p, -1, 1),
            ca.reshape(u_ref_p, -1, 1),
            margin_p,
        ]
        if M > 0:
            p_parts.extend([ca.reshape(obs_xy_p, -1, 1), obs_r_p])
        params_vec = ca.vertcat(*p_parts)

        nlp = {"x": opt_vars, "f": cost, "g": ca.vertcat(*g_list), "p": params_vec}
        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": 75,
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.warm_start_init_point": "yes",
        }
        name = "eso_cbf_nmpc" if self.use_cbf else "eso_nmpc_hard"
        self._solver = ca.nlpsol(name, "ipopt", nlp, opts)

        n_x = 5 * (N + 1)
        lbx = [-ca.inf] * n_x
        ubx = [ca.inf] * n_x
        for _ in range(N):
            lbx.extend([self.params.v_min, -self.params.omega_max])
            ubx.extend([self.params.v_max, self.params.omega_max])
        if S is not None:
            lbx.extend([0.0] * (M * N))
            ubx.extend([ca.inf] * (M * N))

        self._lbx = np.asarray(lbx, dtype=float)
        self._ubx = np.asarray(ubx, dtype=float)
        self._lbg = np.asarray(lbg_list, dtype=float)
        self._ubg = np.asarray(ubg_list, dtype=float)

    @staticmethod
    def _unwrap_ref_headings(theta0: float, ref_poses: np.ndarray) -> np.ndarray:
        unwrapped = ref_poses.copy()
        prev_ang = theta0
        for k in range(len(unwrapped)):
            diff = float(wrap_angle(unwrapped[k, 2] - prev_ang))
            unwrapped[k, 2] = prev_ang + diff
            prev_ang = unwrapped[k, 2]
        return unwrapped

    def _pack_obstacles(self, p0: np.ndarray, obstacles: Sequence | None) -> tuple[np.ndarray, np.ndarray, float | None]:
        M = self.max_obstacles
        obs_xy = np.full((2 * M, self.N + 1), 1e3, dtype=float)
        obs_r = np.zeros(M, dtype=float)
        if not obstacles or M == 0:
            return obs_xy, obs_r, None

        ranked = sorted(obstacles, key=lambda o: float(np.linalg.norm(o.pos - p0)))[:M]
        min_h = float("inf")
        for j, obs in enumerate(ranked):
            pred = obs.predict(self.dt, self.N)
            obs_xy[2 * j, :] = pred[:, 0]
            obs_xy[2 * j + 1, :] = pred[:, 1]
            obs_r[j] = float(obs.radius)
            dist = float(np.linalg.norm(p0 - obs.pos))
            min_h = min(min_h, dist - (self.params.body_radius + obs.radius))
        return obs_xy, obs_r, min_h

    def compute(
        self,
        state: np.ndarray,
        ref_poses: np.ndarray,
        ref_controls: np.ndarray,
        obstacles: Sequence | None = None,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        N = self.N
        M = self.max_obstacles

        # 1) Update discrete ESO using measured 5-state and previous command
        eso_est = self.eso.update(state, self._u_prev)
        x0 = eso_est.state_hat.copy()
        d_hat = eso_est.d_hat
        margin = eso_est.safety_margin if self.use_cbf else self.safety_margin

        # 2) Compute offset-free target under matched + unmatched disturbances
        comp_poses, comp_ctrls = compute_disturbance_compensated_target(
            ref_poses, ref_controls, d_hat, self.params
        )
        comp_poses = self._unwrap_ref_headings(float(x0[2]), comp_poses)

        # Build 5-state reference trajectory [px, py, theta, v_eq, omega_r]
        x_ref_5 = np.zeros((N + 1, 5), dtype=float)
        x_ref_5[:, :3] = comp_poses
        for k in range(N + 1):
            idx = min(k, N - 1)
            x_ref_5[k, 3] = float(ref_controls[idx, 0])
            x_ref_5[k, 4] = float(ref_controls[idx, 1])

        obs_xy, obs_r, min_h = self._pack_obstacles(x0[:2], obstacles)

        p_list = [
            x0,
            self._u_prev,
            d_hat,
            x_ref_5.T.reshape(-1, order="F"),
            comp_ctrls.T.reshape(-1, order="F"),
            np.array([margin], dtype=float),
        ]
        if M > 0:
            p_list.extend([obs_xy.reshape(-1, order="F"), obs_r])
        p_val = np.concatenate(p_list)

        # Shift warm-start guess
        if self._warm_x is None or self._warm_u is None:
            x_guess = x_ref_5.copy()
            x_guess[0] = x0
            u_guess = comp_ctrls.copy()
            s_guess = np.zeros((M, N), dtype=float)
        else:
            x_guess = np.vstack([self._warm_x[1:], self._warm_x[-1:]])
            shift_ang = float(x0[2] - x_guess[0, 2])
            if abs(shift_ang) > np.pi:
                x_guess[:, 2] += np.round(shift_ang / (2.0 * np.pi)) * 2.0 * np.pi
            u_guess = np.vstack([self._warm_u[1:], self._warm_u[-1:]])
            s_guess = np.zeros((M, N), dtype=float)

        guess_parts = [
            x_guess.T.reshape(-1, order="F"),
            u_guess.T.reshape(-1, order="F"),
        ]
        if self.use_cbf and M > 0:
            guess_parts.append(s_guess.reshape(-1, order="F"))
        z_guess = np.concatenate(guess_parts)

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
        n_x = 5 * (N + 1)
        n_u = 2 * N
        x_opt = z_opt[:n_x].reshape((5, N + 1), order="F").T
        u_opt = z_opt[n_x : n_x + n_u].reshape((2, N), order="F").T
        max_slack = 0.0
        if self.use_cbf and M > 0:
            s_opt = z_opt[n_x + n_u :]
            max_slack = float(np.max(np.maximum(s_opt, 0.0))) if len(s_opt) > 0 else 0.0

        if feasible and np.all(np.isfinite(u_opt[0])):
            self._warm_x = x_opt
            self._warm_u = u_opt
            u_cmd = clip_control(u_opt[0], self.params)
        else:
            self._warm_x = None
            self._warm_u = None
            u_cmd = clip_control(np.array([0.45 * self._u_prev[0], 0.45 * self._u_prev[1]]), self.params)

        self._u_prev = u_cmd.copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=u_cmd,
            solve_time_ms=elapsed_ms,
            pred_traj=x_opt[:, :3],
            feasible=feasible,
            d_hat=d_hat.copy(),
            min_cbf_h=min_h,
            max_slack=max_slack,
        )


class ESONMPCController(_BaseESONMPC):
    """Ablation Group 4: Discrete ESO + 5-state NMPC + Hard Euclidean Obstacle Constraints."""

    def __init__(self, **kwargs) -> None:
        kwargs["use_cbf"] = False
        super().__init__(**kwargs)


class ESOCBFNMPCController(_BaseESONMPC):
    """Nonlinear Prototype: Discrete ESO + 5-state NMPC + Robust Soft D-CBF (CasADi/IPOPT)."""

    def __init__(self, **kwargs) -> None:
        kwargs["use_cbf"] = True
        super().__init__(**kwargs)
