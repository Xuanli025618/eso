"""Multi-obstacle constant-velocity tracker producing frozen `ObstacleSnapshot` objects.

Supports two real-world input sources:
1. ID-tagged overhead ArUco obstacle markers (`update_tagged_obstacles`).
2. Anonymous 2D obstacle detections e.g. from LiDAR/PoseArray (`update_anonymous_obstacles`),
   using greedy nearest-neighbor association with distance gating.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config_models import ObstacleTrackerConfig
from .repo_bridge import load_frozen_modules

_FROZEN = load_frozen_modules()
ObstacleSnapshot = _FROZEN.ObstacleSnapshot


@dataclass
class _TrackedObstacle:
    track_id: int
    pos: np.ndarray        # [x, y]
    vel: np.ndarray        # [vx, vy]
    radius: float
    last_seen: float
    missed_frames: int = 0


class DynamicObstacleTracker:
    """Tracks moving obstacles with EMA velocity estimation, latency extrapolation, and stale expiry."""

    def __init__(self, config: ObstacleTrackerConfig | None = None) -> None:
        self.cfg = config or ObstacleTrackerConfig()
        self._tracks: dict[int, _TrackedObstacle] = {}
        self._next_anon_id = 1000

    def reset(self) -> None:
        self._tracks.clear()
        self._next_anon_id = 1000

    def _update_single_track(
        self,
        track_id: int,
        pos: np.ndarray,
        radius: float,
        timestamp: float,
        explicit_vel: np.ndarray | None = None,
    ) -> None:
        p = np.asarray(pos, dtype=float).ravel()[:2]
        if not np.all(np.isfinite(p)):
            return
        t_now = float(timestamp)
        rad = float(radius if radius > 0.0 else self.cfg.default_radius_m)

        if track_id not in self._tracks:
            vel = np.zeros(2, dtype=float)
            if explicit_vel is not None and np.all(np.isfinite(explicit_vel)):
                vel = self._clamp_vel(np.asarray(explicit_vel, dtype=float).ravel()[:2])
            self._tracks[track_id] = _TrackedObstacle(
                track_id=track_id,
                pos=p.copy(),
                vel=vel,
                radius=rad,
                last_seen=t_now,
            )
            return

        tr = self._tracks[track_id]
        dt = t_now - tr.last_seen
        if explicit_vel is not None and np.all(np.isfinite(explicit_vel)):
            vel_new = self._clamp_vel(np.asarray(explicit_vel, dtype=float).ravel()[:2])
            tr.pos = p.copy()
            tr.vel = (1.0 - self.cfg.vel_ema_alpha) * tr.vel + self.cfg.vel_ema_alpha * vel_new
        elif dt > self.cfg.track_timeout_s:
            tr.pos = p.copy()
            tr.vel = np.zeros(2, dtype=float)
        elif dt > 1e-4:
            # Constant-velocity alpha-beta filter: suppresses 30 Hz pixel noise (~8x lower
            # velocity jitter than 1-frame finite differences) with zero steady-state CV lag.
            pos_pred = tr.pos + dt * tr.vel
            innov = p - pos_pred
            tr.pos = pos_pred + self.cfg.pos_alpha * innov
            tr.vel = self._clamp_vel(tr.vel + (self.cfg.vel_beta / dt) * innov)
        else:
            tr.pos = p.copy()

        tr.radius = rad
        tr.last_seen = max(t_now, tr.last_seen)
        tr.missed_frames = 0

    def _clamp_vel(self, vel: np.ndarray) -> np.ndarray:
        speed = float(np.linalg.norm(vel))
        if speed > self.cfg.max_speed_mps and speed > 1e-9:
            return vel * (self.cfg.max_speed_mps / speed)
        return vel

    def update_tagged_obstacles(
        self,
        observations: list[tuple[int, np.ndarray, float, np.ndarray | None]],
        timestamp: float,
    ) -> None:
        """Update tracks from ID-tagged observations: (id, pos_xy, radius, optional_vel_xy)."""
        for obs_id, pos, rad, vel in observations:
            self._update_single_track(int(obs_id), pos, rad, timestamp, explicit_vel=vel)
        self.prune_stale(timestamp)

    def update_anonymous_obstacles(
        self,
        positions_and_radii: list[tuple[np.ndarray, float]],
        timestamp: float,
    ) -> None:
        """Associate anonymous detections (e.g. PoseArray) to active tracks via nearest-neighbor."""
        t_now = float(timestamp)
        self.prune_stale(t_now)

        unmatched_tracks = set(self._tracks.keys())
        for pos, rad in positions_and_radii:
            p = np.asarray(pos, dtype=float).ravel()[:2]
            if not np.all(np.isfinite(p)):
                continue
            best_id: int | None = None
            best_dist = self.cfg.association_gate_m
            for tid in unmatched_tracks:
                tr = self._tracks[tid]
                dt = max(0.0, min(t_now - tr.last_seen, self.cfg.max_extrapolate_s))
                pred_p = tr.pos + dt * tr.vel
                d = float(np.linalg.norm(p - pred_p))
                if d < best_dist:
                    best_dist = d
                    best_id = tid

            if best_id is not None:
                unmatched_tracks.remove(best_id)
                self._update_single_track(best_id, p, rad, t_now)
            else:
                new_id = self._next_anon_id
                self._next_anon_id += 1
                self._update_single_track(new_id, p, rad, t_now)

        # Drop anonymous tracks missing across several consecutive full-frame scans
        # (prevents lingering ghost obstacles on lap reset or out-of-FOV exit).
        if positions_and_radii:
            for tid in list(unmatched_tracks):
                tr = self._tracks.get(tid)
                if tr is not None:
                    tr.missed_frames += 1
                    if tr.missed_frames >= 3:
                        del self._tracks[tid]

    def prune_stale(self, now: float) -> None:
        """Drop obstacles unseen for longer than `track_timeout_s`."""
        t_now = float(now)
        stale_ids = [
            tid for tid, tr in self._tracks.items() if (t_now - tr.last_seen) > self.cfg.track_timeout_s
        ]
        for tid in stale_ids:
            del self._tracks[tid]

    def get_snapshots(
        self,
        now: float,
        robot_xy: np.ndarray | None = None,
    ) -> list:
        """Return latency-extrapolated `ObstacleSnapshot` list sorted closest-first to robot."""
        t_now = float(now)
        self.prune_stale(t_now)

        snaps = []
        deadband = max(0.0, float(self.cfg.vel_deadband_mps))
        for tr in self._tracks.values():
            dt_ext = max(0.0, min(t_now - tr.last_seen, self.cfg.max_extrapolate_s))
            vel_out = tr.vel.copy()
            if deadband > 0.0:
                speed = float(np.linalg.norm(vel_out))
                if speed <= deadband:
                    vel_out = np.zeros(2, dtype=float)
                elif speed < 2.0 * deadband:
                    # Continuous linear ramp from 0 at deadband to full velocity at 2*deadband
                    # (suppresses static-obstacle noise arrows without hard step chatter).
                    vel_out = vel_out * ((speed - deadband) / deadband)
            pos_now = tr.pos + dt_ext * vel_out
            snaps.append(
                ObstacleSnapshot(
                    pos=pos_now.copy(),
                    vel=vel_out,
                    radius=float(tr.radius),
                )
            )

        if robot_xy is not None and len(snaps) > 1:
            r_xy = np.asarray(robot_xy, dtype=float).ravel()[:2]
            snaps.sort(key=lambda s: float(np.linalg.norm(s.pos - r_xy)) - s.radius)

        return snaps[: self.cfg.max_obstacles]
