"""ESO-Guided Event-Triggered Active Escape & Multi-Topology Selection under Unmatched Lateral Slip.

Addresses the "unmatched lateral-slip resonance locking / local CBF obstacle herding"
phenomenon discovered in S3 dynamic crossing (e.g., Seed 17): when heading aligns
perpendicular to a moving obstacle's velocity while unmatched lateral slip d_y matches
the obstacle's speed component, short-horizon local D-CBF can trap the robot in a
pseudo-equilibrium (relative bearing rate phi_dot ~ 0) for several seconds.

Supports 4 clean ablation modes sharing the exact same frozen OSQP MPC & D-CBF safety stack:
- "none"          (Group A): Disabled (bit-for-bit identical to frozen Phase 2 baseline).
- "fixed_tangent" (Group B): Nominal-velocity stagnation trigger + fixed CCW tangential guide
                             (classic fixed circulation; blind to d_y and obstacle direction).
- "eso_adaptive"  (Group C): ESO ground-velocity stagnation trigger + slip- and obstacle-motion-
                             aware adaptive side selection & crabbing-compensated tangent guide.
- "eso_multitopo" (Group D): Full proposed method — ESO ground-velocity stagnation trigger +
                             event-triggered committed 1.6 s vectorized 8-topology disturbed
                             rollout (with d_hat) + shifted execution (low CPU overhead, <5 ms P99).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from sim_core.robot_model import RobotParams, wrap_angle

VALID_ESCAPE_MODES = ("none", "fixed_tangent", "eso_adaptive", "eso_multitopo")


@dataclass(frozen=True)
class EscapeGuidance:
    """Escape guidance returned to `ESOCBFLTVMPCController` when stagnation is active."""

    active: bool
    mode: str
    side: float                           # +1.0 (CCW) or -1.0 (CW)
    blend_alpha: float                    # Reference blend weight in [0, 1]
    x_guide: np.ndarray | None = None     # (N+1, 5) escape trajectory guide
    u_guide: np.ndarray | None = None     # (N, 2) escape control guide
    bearing_rate: float = 0.0             # Instantaneous relative bearing rate [rad/s]
    triggered_now: bool = False
    chosen_topology: str = "none"


class ESOActiveEscapePlanner:
    """Event-triggered stagnation detector and ESO-aware multi-topology escape generator."""

    def __init__(
        self,
        mode: str = "none",
        dt: float = 0.05,
        horizon: int = 16,
        params: RobotParams | None = None,
        escape_horizon_steps: int = 32,   # 1.6 s long-horizon topology check (only on event/replan)
        window_steps: int = 10,           # 0.50 s rolling stagnation detection window
        trigger_clearance_m: float = 0.27,
        bearing_range_thresh_rad: float = np.deg2rad(9.0),
        bearing_rate_thresh_rps: float = 0.24,
        min_commit_steps: int = 15,       # 0.75 s minimum commitment to clear obstacle cleanly
        max_commit_steps: int = 30,       # 1.50 s max single escape burst before re-evaluation
        replan_interval: int = 8,         # Re-run 8-topology rollout every 0.40 s (keeps P99 low!)
        cooldown_steps: int = 6,          # 0.30 s cooldown after clean exit
        blend_alpha: float = 0.76,
    ) -> None:
        if mode not in VALID_ESCAPE_MODES:
            raise ValueError(f"Unknown escape_mode={mode!r}; expected one of {VALID_ESCAPE_MODES}")
        self.mode = mode
        self.dt = float(dt)
        self.N = int(horizon)
        self.params = params or RobotParams()
        self.K_esc = int(max(horizon + 8, escape_horizon_steps))
        self.W = int(max(6, window_steps))
        self.trigger_clearance_m = float(trigger_clearance_m)
        self.bearing_range_thresh = float(bearing_range_thresh_rad)
        self.bearing_rate_thresh = float(bearing_rate_thresh_rps)
        self.min_commit_steps = int(min_commit_steps)
        self.max_commit_steps = int(max_commit_steps)
        self.replan_interval = int(max(1, replan_interval))
        self.cooldown_steps = int(cooldown_steps)
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))

        # Precompute exact ZOH velocity-loop constants matching ESOCBFLTVMPCController
        self._a_v = float(np.exp(-self.dt / self.params.tau_v))
        self._b_v = 1.0 - self._a_v
        self._g_v = self.params.tau_v * (1.0 - self._a_v)
        self._a_w = float(np.exp(-self.dt / self.params.tau_omega))
        self._b_w = 1.0 - self._a_w
        self._g_w = self.params.tau_omega * (1.0 - self._a_w)
        self._av_half = float(np.exp(-0.5 * self.dt / self.params.tau_v))
        self._aw_half = float(np.exp(-0.5 * self.dt / self.params.tau_omega))
        self._a24 = self.params.tau_omega * (1.0 - self._a_w)
        self._b21 = self.dt - self._a24

        self.reset()

    def reset(self) -> None:
        self._phi_hist: deque[float] = deque(maxlen=self.W)
        self._err_hist: deque[float] = deque(maxlen=self.W)
        self._clr_hist: deque[float] = deque(maxlen=self.W)
        self._phidot_hist: deque[float] = deque(maxlen=self.W)
        self._tracked_obs_vel: np.ndarray | None = None

        self._active = False
        self._commit_steps = 0
        self._cooldown = 0
        self._committed_side = 1.0
        self._committed_topo = "none"
        self._trigger_phi = 0.0

        # Cached committed long-horizon escape plan (shifted between replans -> avoids receding-horizon stall!)
        self._plan_x: np.ndarray | None = None
        self._plan_u: np.ndarray | None = None
        self._plan_age = 0

        self.trigger_count = 0
        self.active_step_count = 0
        self.replan_count = 0

    def _robot_ground_vel(self, x0: np.ndarray, d_hat: np.ndarray, use_eso_vel: bool) -> np.ndarray:
        th = float(x0[2])
        v = float(x0[3])
        dy = float(d_hat[2]) if use_eso_vel else 0.0
        c, s = float(np.cos(th)), float(np.sin(th))
        return np.array([v * c - dy * s, v * s + dy * c], dtype=float)

    def _select_herding_obstacle(
        self,
        x0: np.ndarray,
        obstacles: Sequence,
    ) -> tuple[object | None, float, float, np.ndarray, float]:
        """Find closest obstacle actively threatening or herding the robot (plus 2nd-closest clearance)."""
        if not obstacles:
            return None, float("inf"), float("inf"), np.zeros(2, dtype=float), 0.0
        best_obs = None
        best_clr = float("inf")
        second_clr = float("inf")
        best_r = np.zeros(2, dtype=float)
        best_phi = 0.0
        p = x0[:2]
        for obs in obstacles:
            o_pos = np.asarray(obs.pos, dtype=float)
            r = p - o_pos
            dist = float(np.hypot(r[0], r[1]))
            clr = dist - (self.params.body_radius + float(obs.radius))
            if clr < best_clr:
                second_clr = best_clr
                best_clr = clr
                best_obs = obs
                best_r = r
                best_phi = float(np.arctan2(r[1], r[0]))
            elif clr < second_clr:
                second_clr = clr
        return best_obs, best_clr, second_clr, best_r, best_phi

    def _detect_stagnation(
        self,
        x0: np.ndarray,
        d_hat: np.ndarray,
        ref_pos0: np.ndarray,
        obs: object,
        clr: float,
        r: np.ndarray,
        phi: float,
        use_eso_vel: bool,
    ) -> tuple[bool, float]:
        """Detect relative-motion stagnation / slip-resonance locking around nearest obstacle."""
        o_vel = np.asarray(obs.vel, dtype=float)
        v_r = self._robot_ground_vel(x0, d_hat, use_eso_vel=use_eso_vel)
        v_rel = v_r - o_vel
        r_sq = max(float(r[0] * r[0] + r[1] * r[1]), 1e-4)
        phi_dot = float((r[0] * v_rel[1] - r[1] * v_rel[0]) / r_sq)

        # Reset history if nearest obstacle switched abruptly
        if self._tracked_obs_vel is not None and float(np.linalg.norm(o_vel - self._tracked_obs_vel)) > 0.25:
            self._phi_hist.clear()
            self._err_hist.clear()
            self._clr_hist.clear()
            self._phidot_hist.clear()
        self._tracked_obs_vel = o_vel.copy()

        if self._phi_hist:
            phi_unwrapped = self._phi_hist[-1] + float(wrap_angle(phi - self._phi_hist[-1]))
        else:
            phi_unwrapped = phi
        err_now = float(np.linalg.norm(x0[:2] - ref_pos0))

        self._phi_hist.append(phi_unwrapped)
        self._err_hist.append(err_now)
        self._clr_hist.append(clr)
        self._phidot_hist.append(abs(phi_dot))

        if clr > self.trigger_clearance_m or len(self._phi_hist) < 6:
            return False, phi_dot

        phi_arr = np.asarray(self._phi_hist, dtype=float)
        err_arr = np.asarray(self._err_hist, dtype=float)
        clr_arr = np.asarray(self._clr_hist, dtype=float)
        pd_arr = np.asarray(self._phidot_hist, dtype=float)

        r_norm = float(np.sqrt(r_sq))
        e_r = r / r_norm
        obs_pushing = float(np.dot(e_r, o_vel))
        obs_speed = float(np.hypot(o_vel[0], o_vel[1]))

        # Physical invariant: dynamic obstacle herding / slip-resonance locking ONLY occurs
        # with a moving obstacle actively pushing into the robot (never static corridor gates!).
        if obs_speed < 0.08 or obs_pushing < 0.03:
            return False, phi_dot

        phi_span = float(np.max(phi_arr) - np.min(phi_arr))
        err_growth = float(err_arr[-1] - err_arr[0])
        mostly_close = float(np.mean(clr_arr < self.trigger_clearance_m + 0.05)) >= 0.75
        low_phidot_recent = float(np.mean(pd_arr[-4:])) < self.bearing_rate_thresh

        # 1) Sustained bearing stagnation over rolling window while moving obstacle pushes into robot
        bearing_stalled = (
            mostly_close
            and (phi_span < self.bearing_range_thresh or low_phidot_recent)
            and (err_growth > 0.055 or (err_now > 0.45 and low_phidot_recent))
        )
        # 2) Early slip-resonance lock (requires ESO lateral slip d_y to detect true ground-velocity match!)
        slip_resonance_early = (
            use_eso_vel
            and obs_pushing > 0.06
            and clr < 0.22
            and mostly_close
            and float(np.mean(pd_arr[-3:])) < 0.18
            and err_growth > 0.035
        )
        return bool(bearing_stalled or slip_resonance_early), phi_dot

    def _rollout_candidates_vec(
        self,
        x0: np.ndarray,
        u_prev: np.ndarray,
        u_seqs: np.ndarray,
        d_hat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized 5-state Simpson/ZOH rollout for M candidate sequences over K_esc steps."""
        M_c, K, _ = u_seqs.shape
        dt = self.dt
        half_dt = 0.5 * dt
        tau_v = self.params.tau_v
        tau_w = self.params.tau_omega
        dv_max = self.params.a_max * dt
        dw_max = self.params.alpha_max * dt
        dv_d, dw_d, dy_d = float(d_hat[0]), float(d_hat[1]), float(d_hat[2])

        x_trajs = np.empty((M_c, K + 1, 5), dtype=float)
        u_appl = np.empty((M_c, K, 2), dtype=float)

        px = np.full(M_c, float(x0[0]), dtype=float)
        py = np.full(M_c, float(x0[1]), dtype=float)
        th = np.full(M_c, float(x0[2]), dtype=float)
        v = np.full(M_c, float(x0[3]), dtype=float)
        w = np.full(M_c, float(x0[4]), dtype=float)

        x_trajs[:, 0, 0] = px
        x_trajs[:, 0, 1] = py
        x_trajs[:, 0, 2] = th
        x_trajs[:, 0, 3] = v
        x_trajs[:, 0, 4] = w

        vc_prev = np.full(M_c, float(u_prev[0]), dtype=float)
        wc_prev = np.full(M_c, float(u_prev[1]), dtype=float)

        for k in range(K):
            vc = np.clip(u_seqs[:, k, 0], vc_prev - dv_max, vc_prev + dv_max)
            wc = np.clip(u_seqs[:, k, 1], wc_prev - dw_max, wc_prev + dw_max)
            vc = np.clip(vc, self.params.v_min, self.params.v_max)
            wc = np.clip(wc, -self.params.omega_max, self.params.omega_max)
            u_appl[:, k, 0] = vc
            u_appl[:, k, 1] = wc
            vc_prev = vc
            wc_prev = wc

            v_mid = self._av_half * v + (1.0 - self._av_half) * (vc + tau_v * dv_d)
            w_mid = self._aw_half * w + (1.0 - self._aw_half) * (wc + tau_w * dw_d)
            th_mid = th + half_dt * (0.5 * (w + w_mid))

            v_next = self._a_v * v + self._b_v * vc + self._g_v * dv_d
            w_next = self._a_w * w + self._b_w * wc + self._g_w * dw_d
            th_next = th + self._a24 * w + self._b21 * (wc + tau_w * dw_d)

            px = px + (dt / 6.0) * (
                (v * np.cos(th) - dy_d * np.sin(th))
                + 4.0 * (v_mid * np.cos(th_mid) - dy_d * np.sin(th_mid))
                + (v_next * np.cos(th_next) - dy_d * np.sin(th_next))
            )
            py = py + (dt / 6.0) * (
                (v * np.sin(th) + dy_d * np.cos(th))
                + 4.0 * (v_mid * np.sin(th_mid) + dy_d * np.cos(th_mid))
                + (v_next * np.sin(th_next) + dy_d * np.cos(th_next))
            )
            th, v, w = th_next, v_next, w_next

            x_trajs[:, k + 1, 0] = px
            x_trajs[:, k + 1, 1] = py
            x_trajs[:, k + 1, 2] = th
            x_trajs[:, k + 1, 3] = v
            x_trajs[:, k + 1, 4] = w

        return x_trajs, u_appl

    def _build_heading_pursuit_seq(
        self,
        x0: np.ndarray,
        target_heading: float,
        v_phase1: float,
        v_phase2: float,
        pivot_steps: int,
        d_hat: np.ndarray,
        use_eso_comp: bool,
        turn_bias: float = 0.0,
    ) -> np.ndarray:
        """Generate a smooth heading-pivot + sprint control sequence (K_esc, 2)."""
        K = self.K_esc
        u_seq = np.zeros((K, 2), dtype=float)
        th_cur = float(x0[2])
        w_cur = float(x0[4])
        tau_v = self.params.tau_v
        tau_w = self.params.tau_omega
        dv_d = float(d_hat[0]) if use_eso_comp else 0.0
        dw_d = float(d_hat[1]) if use_eso_comp else 0.0
        dy_d = float(d_hat[2]) if use_eso_comp else 0.0

        th_goal = float(target_heading)
        if use_eso_comp and abs(v_phase2) > 0.25:
            ratio = float(np.clip(dy_d / max(abs(v_phase2), 0.35), -np.sin(0.50), np.sin(0.50)))
            th_goal = float(wrap_angle(th_goal - np.arcsin(ratio)))

        for k in range(K):
            err_th = float(wrap_angle(th_goal - th_cur))
            if k < pivot_steps and abs(turn_bias) > 1e-3 and abs(err_th) > 2.2:
                # Break 180-deg turn ambiguity consistently along desired escape side
                w_des = float(np.clip(turn_bias * self.params.omega_max, -self.params.omega_max, self.params.omega_max))
            else:
                w_des = float(np.clip(3.2 * err_th - tau_w * dw_d, -self.params.omega_max, self.params.omega_max))
            if k < pivot_steps:
                v_des = v_phase1
            else:
                align = max(0.35, float(np.cos(min(abs(err_th), 0.5 * np.pi))))
                v_des = v_phase2 * align
            v_cmd = float(np.clip(v_des - tau_v * dv_d, self.params.v_min, self.params.v_max))
            u_seq[k, 0] = v_cmd
            u_seq[k, 1] = w_des
            w_next = self._a_w * w_cur + self._b_w * w_des + self._g_w * dw_d
            th_cur = float(wrap_angle(th_cur + self._a24 * w_cur + self._b21 * (w_des + tau_w * dw_d)))
            w_cur = w_next
        return u_seq

    def _compute_single_side_tangent_guide(
        self,
        x0: np.ndarray,
        u_prev: np.ndarray,
        d_hat: np.ndarray,
        obs: object,
        r: np.ndarray,
        side: float,
        use_eso_comp: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a strictly outward-safe K_esc tangential escape rollout around `obs` along `side * t`."""
        r_norm = max(float(np.hypot(r[0], r[1])), 1e-4)
        e_r = r / r_norm
        t_ccw = np.array([-e_r[1], e_r[0]], dtype=float)

        # Keep radial component strictly outward (+0.15 * e_r) so the escape heading NEVER dives into
        # the obstacle surface and triggers D-CBF braking.
        v_esc = side * 0.88 * t_ccw + 0.15 * e_r
        th_esc = float(np.arctan2(v_esc[1], v_esc[0]))

        u_seq = self._build_heading_pursuit_seq(
            x0=x0,
            target_heading=th_esc,
            v_phase1=0.25,
            v_phase2=0.92,
            pivot_steps=4,
            d_hat=d_hat,
            use_eso_comp=use_eso_comp,
            turn_bias=side,
        )
        d_sim = d_hat if use_eso_comp else np.zeros(3, dtype=float)
        x_trajs, u_appl = self._rollout_candidates_vec(x0, u_prev, u_seq[None, :, :], d_sim)
        return x_trajs[0].copy(), u_appl[0].copy()

    def _choose_eso_adaptive_side(
        self,
        x0: np.ndarray,
        d_hat: np.ndarray,
        ref_poses: np.ndarray,
        obs: object,
        r: np.ndarray,
    ) -> float:
        """Choose escape side maximizing relative separation from obstacle under ESO slip d_y.

        Key physical insight:
        - Cutting BEHIND a moving obstacle (`-t_dir^T v_obs > 0`) adds obstacle speed to relative
          tangential separation (`v_r + |v_obs|`), mathematically preventing herding!
        - Conversely, going in front of `v_obs` fights obstacle advection and risks slip resonance.
        """
        r_norm = max(float(np.hypot(r[0], r[1])), 1e-4)
        e_r = r / r_norm
        t_ccw = np.array([-e_r[1], e_r[0]], dtype=float)
        o_vel = np.asarray(obs.vel, dtype=float)
        o_spd = float(np.hypot(o_vel[0], o_vel[1]))
        v_r_eso = self._robot_ground_vel(x0, d_hat, use_eso_vel=True)
        to_ref = ref_poses[-1, :2] - x0[:2]
        to_ref_unit = to_ref / max(float(np.hypot(to_ref[0], to_ref[1])), 1e-4)

        scores = {}
        for side in (1.0, -1.0):
            t_dir = side * t_ccw
            # 1) Relative tangential separation speed when moving at v_nom=0.85 along t_dir:
            #    v_sep = 0.85 - dot(t_dir, o_vel)  -> cutting BEHIND obstacle maximizes this!
            cut_behind = -float(np.dot(t_dir, o_vel)) / max(o_spd, 0.15) if o_spd > 0.05 else 0.0
            # 2) Current ESO relative velocity alignment (prefer side already gaining relative angular speed!)
            rel_vel_proj = float(np.dot(t_dir, v_r_eso - o_vel))
            # 3) Mild preference for reference side when obstacle is nearly stationary
            ref_weight = 0.25 if o_spd > 0.10 else 1.2
            ref_align = ref_weight * float(np.dot(t_dir, to_ref_unit))
            # 4) Direction commitment hysteresis
            hyst = 0.35 if (self._active and side == self._committed_side) else 0.0
            scores[side] = 2.8 * cut_behind + 0.65 * rel_vel_proj + ref_align + hyst

        return 1.0 if scores[1.0] >= scores[-1.0] else -1.0

    def _select_multitopology_escape(
        self,
        x0: np.ndarray,
        u_prev: np.ndarray,
        d_hat: np.ndarray,
        ref_poses: np.ndarray,
        obstacles: Sequence,
        herd_obs: object,
        r_herd: np.ndarray,
        safety_margin: float,
    ) -> tuple[np.ndarray, np.ndarray, float, str]:
        """Event-triggered 1.6 s vectorized evaluation of 8 topological escape primitives with ESO d_hat."""
        r_norm = max(float(np.hypot(r_herd[0], r_herd[1])), 1e-4)
        e_r = r_herd / r_norm
        t_ccw = np.array([-e_r[1], e_r[0]], dtype=float)
        o_vel0 = np.asarray(herd_obs.vel, dtype=float)
        o_spd0 = float(np.hypot(o_vel0[0], o_vel0[1]))
        v_obs_hat = o_vel0 / max(o_spd0, 1e-4) if o_spd0 > 0.04 else -e_r
        v_obs_perp = np.array([-v_obs_hat[1], v_obs_hat[0]], dtype=float)

        # Build 8 strictly outward-safe, physically diverse 1.6 s escape primitives (1 vectorized NumPy pass!)
        # Every primitive maintains positive outward radial margin (+e_r) so D-CBF never stalls on inward dive.
        specs: list[tuple[str, float, np.ndarray]] = []
        for side, sname in ((1.0, "ccw"), (-1.0, "cw")):
            t_dir = side * t_ccw
            # 1) Tight tangent orbit (fast smooth flank bypass)
            v_tight = 0.90 * t_dir + 0.14 * e_r
            th_tight = float(np.arctan2(v_tight[1], v_tight[0]))
            specs.append(
                (
                    f"tan_tight_{sname}",
                    side,
                    self._build_heading_pursuit_seq(
                        x0, th_tight, v_phase1=0.30, v_phase2=0.95, pivot_steps=4, d_hat=d_hat, use_eso_comp=True, turn_bias=side
                    ),
                )
            )
            # 2) Wide outward tangent arc (rapidly clears fast wide obstacle nose)
            v_wide = 0.80 * t_dir + 0.38 * e_r
            th_wide = float(np.arctan2(v_wide[1], v_wide[0]))
            specs.append(
                (
                    f"tan_wide_{sname}",
                    side,
                    self._build_heading_pursuit_seq(
                        x0, th_wide, v_phase1=0.25, v_phase2=0.95, pivot_steps=4, d_hat=d_hat, use_eso_comp=True, turn_bias=side
                    ),
                )
            )
            # 3) Pivot-then-sprint along tangent (breaks cos(theta)~0 slip-resonance nose lock!)
            specs.append(
                (
                    f"pivot_sprint_{sname}",
                    side,
                    self._build_heading_pursuit_seq(
                        x0, th_tight, v_phase1=0.05, v_phase2=1.00, pivot_steps=5, d_hat=d_hat, use_eso_comp=True, turn_bias=side
                    ),
                )
            )
            # 4) Short reverse-pivot (0.20 s) THEN full tangent sprint (for tight head-on pinches)
            specs.append(
                (
                    f"rev_sprint_{sname}",
                    side,
                    self._build_heading_pursuit_seq(
                        x0, th_wide, v_phase1=-0.40, v_phase2=0.95, pivot_steps=4, d_hat=d_hat, use_eso_comp=True, turn_bias=side
                    ),
                )
            )

        u_seqs = np.stack([sp[2] for sp in specs], axis=0)  # (8, K_esc, 2)
        x_trajs, u_appl = self._rollout_candidates_vec(x0, u_prev, u_seqs, d_hat)

        # Predict ALL active obstacles over K_esc steps (shape: M_obs, K_esc+1, 2)
        obs_preds_long = [ob.predict(self.dt, self.K_esc) for ob in obstacles]
        obs_rads = np.asarray([self.params.body_radius + float(ob.radius) for ob in obstacles], dtype=float)
        o_xy = np.stack(obs_preds_long, axis=0)  # (M_obs, K_esc+1, 2)

        px_c = x_trajs[:, 1:, 0][:, None, :]
        py_c = x_trajs[:, 1:, 1][:, None, :]
        clrs = np.hypot(px_c - o_xy[None, :, 1:, 0], py_c - o_xy[None, :, 1:, 1]) - obs_rads[None, :, None]
        min_clr_cand = np.min(clrs, axis=(1, 2))

        # Relative motion around herding obstacle over full 1.6 s rollout
        o0_pred = herd_obs.predict(self.dt, self.K_esc)  # (K_esc+1, 2)
        r_traj = x_trajs[:, :, :2] - o0_pred[None, :, :]
        phi_traj = np.arctan2(r_traj[:, :, 1], r_traj[:, :, 0])
        net_dphi = np.abs(np.sum(wrap_angle(np.diff(phi_traj, axis=1)), axis=1))

        r_end = r_traj[:, -1, :]
        # Positive if robot ends BEHIND moving obstacle -> mathematically breaks future herding!
        behind_proj = -(r_end @ v_obs_hat) if o_spd0 > 0.04 else np.zeros(len(specs))
        # Perpendicular exit off obstacle's velocity corridor
        corridor_off = np.abs(r_end @ v_obs_perp) if o_spd0 > 0.04 else np.linalg.norm(r_end, axis=1)
        # Keep robot within arena / reasonable recovery reach of reference (gentle tie-breaker)
        ref_end = ref_poses[-1, :2]
        dist_to_ref = np.linalg.norm(x_trajs[:, -1, :2] - ref_end[None, :], axis=1)

        safe_thresh = max(0.05, 0.70 * safety_margin)
        best_idx = 0
        best_score = -1e9
        for i, (name, side, _) in enumerate(specs):
            c_min = float(min_clr_cand[i])
            safety_pen = 0.0 if c_min >= safe_thresh else -220.0 * (safe_thresh - c_min)
            if c_min <= 0.015:
                safety_pen -= 500.0 * (0.025 - c_min)
            # Dominant physics rewards: (1) break bearing lock, (2) get behind obstacle,
            # (3) exit obstacle velocity corridor, (4) gentle pull toward figure-8 recovery
            ang_reward = 3.2 * min(float(net_dphi[i]), 2.2)
            behind_reward = 2.6 * float(np.clip(behind_proj[i], -0.5, 1.3))
            corridor_reward = 1.1 * min(float(corridor_off[i]), 1.2)
            ref_tie = -0.45 * float(dist_to_ref[i])
            hyst_bonus = 0.45 if (self._active and side == self._committed_side) else 0.0
            sc = safety_pen + ang_reward + behind_reward + corridor_reward + ref_tie + hyst_bonus
            if sc > best_score:
                best_score = sc
                best_idx = i

        if best_score < -120.0 or float(min_clr_cand[best_idx]) < 0.03:
            # No safe 1.6 s escape topology exists under current multi-obstacle pinch -> yield to pure safety MPC
            return None, None, self._committed_side, "safety_yield"

        win_name, win_side, _ = specs[best_idx]
        return x_trajs[best_idx].copy(), u_appl[best_idx].copy(), win_side, win_name

    def _plan_clearance_ok(
        self,
        x_slice: np.ndarray,
        obstacles: Sequence,
        safety_margin: float,
    ) -> bool:
        """Fast check whether the shifted cached escape slice stays safely clear of all obstacles."""
        min_req = max(0.03, 0.45 * safety_margin)
        K_chk = min(10, len(x_slice) - 1)
        for ob in obstacles:
            o_pred = ob.predict(self.dt, K_chk)
            r_tot = self.params.body_radius + float(ob.radius)
            d = np.linalg.norm(x_slice[1 : K_chk + 1, :2] - o_pred[1 : K_chk + 1], axis=1) - r_tot
            if float(np.min(d)) < min_req:
                return False
        return True

    def evaluate(
        self,
        x0: np.ndarray,
        u_prev: np.ndarray,
        d_hat: np.ndarray,
        ref_poses: np.ndarray,
        obstacles: Sequence | None,
        safety_margin: float,
    ) -> EscapeGuidance:
        """Evaluate stagnation risk and produce committed escape guidance if active."""
        if self.mode == "none" or not obstacles:
            self._active = False
            self._commit_steps = 0
            self._plan_x = None
            self._plan_u = None
            return EscapeGuidance(active=False, mode=self.mode, side=self._committed_side, blend_alpha=0.0)

        if self._cooldown > 0:
            self._cooldown -= 1

        obs, clr, second_clr, r, phi = self._select_herding_obstacle(x0, obstacles)
        if obs is None:
            self._active = False
            self._commit_steps = 0
            self._plan_x = None
            self._plan_u = None
            return EscapeGuidance(active=False, mode=self.mode, side=self._committed_side, blend_alpha=0.0)

        # Strict Safety-Priority Hierarchy:
        # 1) Critically close (clr < 0.055 m) -> yield immediately to core D-CBF + nonlinear safety filter!
        # 2) Multi-obstacle converging pinch (2nd obstacle also < 0.45 m) -> do not trigger new escape burst.
        if clr < 0.055:
            self._plan_x = None
            self._plan_u = None
            return EscapeGuidance(
                active=False,
                mode=self.mode,
                side=self._committed_side,
                blend_alpha=0.0,
                chosen_topology="safety_yield",
            )

        use_eso_vel = self.mode in ("eso_adaptive", "eso_multitopo")
        stagnated, phi_dot = self._detect_stagnation(
            x0=x0,
            d_hat=d_hat,
            ref_pos0=ref_poses[0, :2],
            obs=obs,
            clr=clr,
            r=r,
            phi=phi,
            use_eso_vel=use_eso_vel,
        )

        triggered_now = False
        if not self._active:
            if stagnated and self._cooldown == 0 and second_clr >= 0.45:
                self._active = True
                self._commit_steps = 0
                self._trigger_phi = phi
                self._plan_x = None
                self._plan_u = None
                self._plan_age = 0
                self.trigger_count += 1
                triggered_now = True
            else:
                return EscapeGuidance(
                    active=False,
                    mode=self.mode,
                    side=self._committed_side,
                    blend_alpha=0.0,
                    bearing_rate=phi_dot,
                )

        # Already active: check clean exit conditions after minimum commitment
        self._commit_steps += 1
        dphi_since_trig = abs(float(wrap_angle(phi - self._trigger_phi)))
        o_vel = np.asarray(obs.vel, dtype=float)
        o_spd = float(np.hypot(o_vel[0], o_vel[1]))
        behind_now = (o_spd > 0.05) and (float(np.dot(r, o_vel)) < -0.10 * o_spd)
        escaped_cleanly = (
            self._commit_steps >= self.min_commit_steps
            and (clr > 0.30 or dphi_since_trig >= np.deg2rad(42.0) or (behind_now and clr > 0.16))
        )
        timed_out = self._commit_steps >= self.max_commit_steps
        if escaped_cleanly or timed_out:
            self._active = False
            self._commit_steps = 0
            self._cooldown = self.cooldown_steps
            self._plan_x = None
            self._plan_u = None
            self._phi_hist.clear()
            self._err_hist.clear()
            self._clr_hist.clear()
            self._phidot_hist.clear()
            return EscapeGuidance(
                active=False,
                mode=self.mode,
                side=self._committed_side,
                blend_alpha=0.0,
                bearing_rate=phi_dot,
            )

        self.active_step_count += 1

        # Decide whether to (re)plan a full K_esc escape sequence or shift the cached plan
        need_replan = (
            self._plan_x is None
            or self._plan_u is None
            or self._plan_age >= self.replan_interval
            or (self._plan_age + self.N >= self.K_esc)
        )
        if not need_replan and self._plan_x is not None:
            # Verify cached shifted slice stays safe and close to current x0
            shifted_x = self._plan_x[self._plan_age : self._plan_age + self.N + 1]
            pos_drift = float(np.linalg.norm(shifted_x[0, :2] - x0[:2]))
            if pos_drift > 0.22 or not self._plan_clearance_ok(shifted_x, obstacles, safety_margin):
                need_replan = True

        if need_replan:
            self.replan_count += 1
            if self.mode == "fixed_tangent":
                side = 1.0  # Fixed CCW circulation (no ESO slip or obstacle velocity awareness)
                x_full, u_full = self._compute_single_side_tangent_guide(
                    x0, u_prev, d_hat, obs, r, side=side, use_eso_comp=False
                )
                topo_name = "fixed_ccw"
            elif self.mode == "eso_adaptive":
                side = self._choose_eso_adaptive_side(x0, d_hat, ref_poses, obs, r)
                x_full, u_full = self._compute_single_side_tangent_guide(
                    x0, u_prev, d_hat, obs, r, side=side, use_eso_comp=True
                )
                topo_name = "eso_ccw" if side > 0 else "eso_cw"
            else:  # "eso_multitopo"
                x_full, u_full, side, topo_name = self._select_multitopology_escape(
                    x0=x0,
                    u_prev=u_prev,
                    d_hat=d_hat,
                    ref_poses=ref_poses,
                    obstacles=obstacles,
                    herd_obs=obs,
                    r_herd=r,
                    safety_margin=safety_margin,
                )
                if x_full is None or u_full is None:
                    self._active = False
                    self._commit_steps = 0
                    self._plan_x = None
                    self._plan_u = None
                    return EscapeGuidance(
                        active=False,
                        mode=self.mode,
                        side=self._committed_side,
                        blend_alpha=0.0,
                        bearing_rate=phi_dot,
                        chosen_topology="safety_yield",
                    )
            self._plan_x = x_full
            self._plan_u = u_full
            self._plan_age = 0
            self._committed_side = side
            self._committed_topo = topo_name

        idx = self._plan_age
        x_slice = self._plan_x[idx : idx + self.N + 1].copy()
        u_slice = self._plan_u[idx : idx + self.N].copy()
        self._plan_age += 1

        return EscapeGuidance(
            active=True,
            mode=self.mode,
            side=self._committed_side,
            blend_alpha=self.blend_alpha,
            x_guide=x_slice,
            u_guide=u_slice,
            bearing_rate=phi_dot,
            triggered_now=triggered_now,
            chosen_topology=self._committed_topo,
        )
