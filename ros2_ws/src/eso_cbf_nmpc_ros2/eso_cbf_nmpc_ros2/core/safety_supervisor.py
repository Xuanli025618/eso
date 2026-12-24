"""Real-robot safety supervisor & watchdog gate sitting immediately before `/cmd_vel`.

Responsibilities:
1. Immediate zero-velocity cut on latched E-stop, missing/stale pose (`age > pose_timeout_s`),
   or non-finite MPC command (NaN/Inf).
2. Hard actuator velocity saturation + per-step slew-rate limiting (normal driving only;
   emergency stops bypass slew limiting to brake immediately).
3. Optional static motor deadzone compensation for physical T3 DC gearmotors.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config_models import WatchdogConfig


@dataclass(frozen=True)
class SafeCommandResult:
    """Validated `/cmd_vel` output plus safety-gate status flags."""

    u_cmd: np.ndarray           # [v_cmd, omega_cmd]
    watchdog_tripped: bool
    estop_active: bool
    pose_age_s: float
    reason: str


class SafetySupervisor:
    """Hardware-grade command gate & freshness watchdog."""

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self.cfg = config or WatchdogConfig()
        self._estop = False
        self._estop_reason = ""
        self._last_cmd = np.zeros(2, dtype=float)

    @property
    def estop_active(self) -> bool:
        return self._estop

    @property
    def last_cmd(self) -> np.ndarray:
        return self._last_cmd.copy()

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        self._estop = True
        self._estop_reason = str(reason)
        self._last_cmd = np.zeros(2, dtype=float)

    def clear_estop(self) -> None:
        self._estop = False
        self._estop_reason = ""
        self._last_cmd = np.zeros(2, dtype=float)

    def reset(self) -> None:
        self.clear_estop()

    def _apply_deadzone_comp(self, u: np.ndarray) -> np.ndarray:
        v, w = float(u[0]), float(u[1])
        eps = self.cfg.deadzone_eps
        if self.cfg.deadzone_v > 0.0 and abs(v) > eps:
            v = float(np.sign(v)) * min(self.cfg.v_max if v > 0 else abs(self.cfg.v_min), abs(v) + self.cfg.deadzone_v)
        if self.cfg.deadzone_omega > 0.0 and abs(w) > eps:
            w = float(np.sign(w)) * min(self.cfg.omega_max, abs(w) + self.cfg.deadzone_omega)
        return np.array([v, w], dtype=float)

    def filter_command(
        self,
        raw_u: np.ndarray | None,
        now: float,
        pose_timestamp: float | None,
        dt_step: float,
    ) -> SafeCommandResult:
        """Gate raw MPC velocity command through E-stop, watchdog, NaN guard, and actuator limits."""
        t_now = float(now)
        pose_age = float("inf") if pose_timestamp is None else max(0.0, t_now - float(pose_timestamp))

        if self._estop:
            self._last_cmd = np.zeros(2, dtype=float)
            return SafeCommandResult(
                u_cmd=np.zeros(2, dtype=float),
                watchdog_tripped=False,
                estop_active=True,
                pose_age_s=pose_age,
                reason=self._estop_reason or "estop",
            )

        if pose_timestamp is None or pose_age > self.cfg.pose_timeout_s:
            self._last_cmd = np.zeros(2, dtype=float)
            return SafeCommandResult(
                u_cmd=np.zeros(2, dtype=float),
                watchdog_tripped=True,
                estop_active=False,
                pose_age_s=pose_age,
                reason="pose_timeout",
            )

        if raw_u is None:
            self._last_cmd = np.zeros(2, dtype=float)
            return SafeCommandResult(
                u_cmd=np.zeros(2, dtype=float),
                watchdog_tripped=True,
                estop_active=False,
                pose_age_s=pose_age,
                reason="no_mpc_command",
            )

        u = np.asarray(raw_u, dtype=float).ravel()
        if u.size != 2 or not np.all(np.isfinite(u)):
            self._last_cmd = np.zeros(2, dtype=float)
            return SafeCommandResult(
                u_cmd=np.zeros(2, dtype=float),
                watchdog_tripped=True,
                estop_active=False,
                pose_age_s=pose_age,
                reason="non_finite_cmd",
            )

        # Hard actuator bounds
        v = float(np.clip(u[0], self.cfg.v_min, self.cfg.v_max))
        w = float(np.clip(u[1], -self.cfg.omega_max, self.cfg.omega_max))

        # Slew-rate clamp (protects gearbox & tires during normal operation)
        dt = max(float(dt_step), 1e-4)
        dv_max = self.cfg.a_max * dt
        dw_max = self.cfg.alpha_max * dt
        v = float(np.clip(v, self._last_cmd[0] - dv_max, self._last_cmd[0] + dv_max))
        w = float(np.clip(w, self._last_cmd[1] - dw_max, self._last_cmd[1] + dw_max))
        v = float(np.clip(v, self.cfg.v_min, self.cfg.v_max))
        w = float(np.clip(w, -self.cfg.omega_max, self.cfg.omega_max))

        u_safe = np.array([v, w], dtype=float)
        self._last_cmd = u_safe.copy()
        u_out = self._apply_deadzone_comp(u_safe)
        return SafeCommandResult(
            u_cmd=u_out,
            watchdog_tripped=False,
            estop_active=False,
            pose_age_s=pose_age,
            reason="ok",
        )
