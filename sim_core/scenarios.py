"""Standardized Phase 2 scenarios: dynamic obstacles, complex disturbances, and Monte Carlo trials.

Defines 4 reproducible benchmark scenarios used across all 5 controllers in the ablation study:
1. S1_disturbed_tracking : Figure-8 tracking under randomized matched + unmatched disturbances (no obstacles).
2. S2_slip_corridor      : Tight obstacle passage with wet-floor lateral slip & yaw kick (tests soft D-CBF feasibility).
3. S3_dynamic_crossing   : Multi-dynamic pedestrian/cart crossing along Figure-8 + simultaneous drag & lateral slip.
4. S4_extreme_stress     : Converging dynamic obstacles + strong impulse push + realistic sensor noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from sim_core.trajectories import CircleTrajectory, FigureEightTrajectory


@dataclass
class DynamicObstacle:
    """2D circular moving obstacle with piecewise-constant or sinusoidal motion."""

    x0: float
    y0: float
    vx: float
    vy: float
    radius: float = 0.20
    # Optional sinusoidal oscillation around the linear drift (simulates weaving pedestrian)
    osc_amp_x: float = 0.0
    osc_amp_y: float = 0.0
    osc_omega: float = 0.0
    osc_phase: float = 0.0

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (center [x, y], instantaneous velocity [vx, vy]) at time t."""
        px = self.x0 + self.vx * t
        py = self.y0 + self.vy * t
        vx = self.vx
        vy = self.vy
        if self.osc_omega > 0.0:
            ang = self.osc_omega * t + self.osc_phase
            px += self.osc_amp_x * np.sin(ang)
            py += self.osc_amp_y * np.sin(ang)
            vx += self.osc_amp_x * self.osc_omega * np.cos(ang)
            vy += self.osc_amp_y * self.osc_omega * np.cos(ang)
        return np.array([px, py], dtype=float), np.array([vx, vy], dtype=float)

    def predict_horizon(self, t: float, dt: float, n_steps: int) -> np.ndarray:
        """Constant-velocity prediction from current (p(t), v(t)) over k=0..n_steps.

        Uses constant-velocity extrapolation (realistic online tracker assumption: the
        controller only observes instantaneous position and velocity, not future weaving).
        """
        p0, v0 = self.state_at(t)
        ks = np.arange(n_steps + 1, dtype=float)[:, None]
        return p0[None, :] + (ks * dt) * v0[None, :]


@dataclass(frozen=True)
class ObstacleSnapshot:
    """Instantaneous obstacle observation passed to controllers at time t."""

    pos: np.ndarray        # Current center [ox, oy]
    vel: np.ndarray        # Current velocity [vx, vy]
    radius: float          # Physical obstacle radius [m]

    def predict(self, dt: float, n_steps: int) -> np.ndarray:
        ks = np.arange(n_steps + 1, dtype=float)[:, None]
        return self.pos[None, :] + (ks * dt) * self.vel[None, :]


@dataclass
class DisturbanceEvent:
    """Time-windowed disturbance pulse d = [d_v, d_omega, d_y] (optional smooth/sinusoidal)."""

    t_start: float
    t_end: float
    d_v: float = 0.0
    d_omega: float = 0.0
    d_y: float = 0.0
    sin_freq: float = 0.0   # Optional sinusoidal modulation [rad/s]

    def evaluate(self, t: float) -> np.ndarray:
        if t < self.t_start or t > self.t_end:
            return np.zeros(3, dtype=float)
        scale = 1.0
        if self.sin_freq > 0.0:
            scale = float(0.65 + 0.35 * np.sin(self.sin_freq * (t - self.t_start)))
        return np.array([self.d_v * scale, self.d_omega * scale, self.d_y * scale], dtype=float)


@dataclass
class BenchmarkScenario:
    """Complete deterministic specification of one simulation trial."""

    name: str
    trajectory: FigureEightTrajectory | CircleTrajectory
    duration: float
    init_offset: np.ndarray                        # [dx0, dy0, dtheta0]
    obstacles: list[DynamicObstacle] = field(default_factory=list)
    disturbances: list[DisturbanceEvent] = field(default_factory=list)
    # Realistic measurement noise stds: [px, py, theta, v, omega]
    noise_std: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=float))
    seed: int = 0

    def disturbance_at(self, t: float) -> np.ndarray:
        total = np.zeros(3, dtype=float)
        for ev in self.disturbances:
            total += ev.evaluate(t)
        return total

    def obstacle_snapshots(self, t: float) -> list[ObstacleSnapshot]:
        snaps: list[ObstacleSnapshot] = []
        for obs in self.obstacles:
            p, v = obs.state_at(t)
            snaps.append(ObstacleSnapshot(pos=p, vel=v, radius=obs.radius))
        return snaps


def _intercept_obstacle(
    traj: FigureEightTrajectory | CircleTrajectory,
    t_hit: float,
    vx: float,
    vy: float,
    radius: float,
    lateral_shift: float = 0.0,
    osc_amp_y: float = 0.0,
    osc_omega: float = 0.0,
) -> DynamicObstacle:
    """Construct an obstacle guaranteed to pass near traj.sample(t_hit) at time t_hit."""
    pt = traj.sample(t_hit)
    nx = -np.sin(pt.theta)
    ny = np.cos(pt.theta)
    x_hit = pt.x + lateral_shift * nx
    y_hit = pt.y + lateral_shift * ny
    x0 = x_hit - vx * t_hit
    y0 = y_hit - vy * t_hit
    return DynamicObstacle(
        x0=float(x0),
        y0=float(y0),
        vx=float(vx),
        vy=float(vy),
        radius=float(radius),
        osc_amp_y=float(osc_amp_y),
        osc_omega=float(osc_omega),
    )


def _cross_tangent_obstacle(
    traj: FigureEightTrajectory | CircleTrajectory,
    t_hit: float,
    cross_speed: float,
    radius: float,
    side_sign: float = 1.0,
    along_speed: float = 0.0,
    lateral_shift: float = 0.0,
    osc_amp_y: float = 0.0,
    osc_omega: float = 0.0,
    existing_obstacles: list[DynamicObstacle] | None = None,
) -> DynamicObstacle:
    """Construct a pedestrian-like obstacle crossing transversely across the path at t_hit.

    Automatically checks crossing orientation so the pre/post-intercept path:
    1) stays well clear of the robot's startup zone (t in [0, 2.5] s), and
    2) avoids unphysical zero-gap pinches where two independent obstacles overlap each other
       right on top of the robot's trajectory at the same instant.
    """
    pt = traj.sample(t_hit)
    tx, ty = float(np.cos(pt.theta)), float(np.sin(pt.theta))
    nx, ny = -ty, tx
    p_start = traj.sample(0.0).pose[:2]
    existing = existing_obstacles or []
    t_check_grid = np.linspace(0.0, 24.0, 49)

    best_obs = None
    best_score = -1e9
    for sgn in (side_sign, -side_sign):
        for v_mult in (1.0, 1.2, 0.85):
            vx = sgn * (cross_speed * v_mult) * nx + along_speed * tx
            vy = sgn * (cross_speed * v_mult) * ny + along_speed * ty
            cand = _intercept_obstacle(
                traj,
                t_hit=t_hit,
                vx=vx,
                vy=vy,
                radius=radius,
                lateral_shift=lateral_shift,
                osc_amp_y=osc_amp_y,
                osc_omega=osc_omega,
            )
            min_d_start = min(
                float(np.linalg.norm(cand.state_at(t)[0] - p_start))
                for t in np.linspace(0.0, min(2.5, max(0.5, t_hit - 1.2)), 10)
            )
            # Check pairwise obstacle clearance over the 24s episode (avoid simultaneous obstacle pinches)
            min_d_obs = 10.0
            for prev in existing:
                for t in t_check_grid:
                    p_c = cand.state_at(float(t))[0]
                    p_p = prev.state_at(float(t))[0]
                    d_pair = float(np.linalg.norm(p_c - p_p)) - (cand.radius + prev.radius)
                    if d_pair < min_d_obs:
                        min_d_obs = d_pair
            if min_d_start > 1.0 and min_d_obs > 0.55:
                return cand
            score = min(min_d_start, 1.2) + 2.0 * min(min_d_obs, 0.7)
            if score > best_score:
                best_score = score
                best_obs = cand
    assert best_obs is not None
    return best_obs


def build_scenario(scenario_id: str, seed: int = 0, randomize: bool = True) -> BenchmarkScenario:
    """Build one of the 4 standardized Phase 2 benchmark scenarios.

    Parameters
    ----------
    scenario_id : {'S1_disturbed_tracking', 'S2_slip_corridor', 'S3_dynamic_crossing', 'S4_extreme_stress'}
    seed        : Random seed for reproducible Monte Carlo perturbations across all controllers.
    randomize   : If False, builds the canonical deterministic scenario for plots & demos.
    """
    rng = np.random.default_rng(seed)
    traj = FigureEightTrajectory(amp_x=2.0, amp_y=1.2, period=24.0)

    def jitter(lo: float, hi: float, nominal: float) -> float:
        return float(rng.uniform(lo, hi)) if randomize else float(nominal)

    if scenario_id == "S1_disturbed_tracking":
        init_off = np.array([
            jitter(-0.18, 0.18, 0.0),
            jitter(-0.32, 0.32, -0.28),
            jitter(-0.28, 0.28, 0.22),
        ])
        disturbances = [
            DisturbanceEvent(
                t_start=jitter(3.5, 5.0, 4.0),
                t_end=jitter(10.5, 12.5, 11.5),
                d_v=jitter(-1.35, -0.75, -1.05),
                sin_freq=jitter(0.0, 0.8, 0.4),
            ),
            DisturbanceEvent(
                t_start=jitter(8.0, 9.5, 8.5),
                t_end=jitter(15.0, 17.0, 16.0),
                d_y=jitter(0.18, 0.28, 0.24) * (1.0 if (not randomize or rng.random() > 0.5) else -1.0),
            ),
            DisturbanceEvent(
                t_start=jitter(15.5, 17.5, 16.5),
                t_end=jitter(20.5, 22.5, 21.5),
                d_omega=jitter(0.9, 1.5, 1.2) * (1.0 if (not randomize or rng.random() > 0.5) else -1.0),
                d_v=jitter(-0.8, -0.4, -0.6),
            ),
        ]
        noise = np.array([0.004, 0.004, 0.005, 0.012, 0.015], dtype=float)
        return BenchmarkScenario(
            name=scenario_id,
            trajectory=traj,
            duration=24.0,
            init_offset=init_off,
            obstacles=[],
            disturbances=disturbances,
            noise_std=noise,
            seed=seed,
        )

    if scenario_id == "S2_slip_corridor":
        init_off = np.array([
            jitter(-0.10, 0.10, 0.0),
            jitter(-0.20, 0.20, -0.18),
            jitter(-0.18, 0.18, 0.14),
        ])
        # Two tight static obstacle gates along the figure-8 plus an inline static obstacle
        obstacles: list[DynamicObstacle] = []
        # Gate 1 around t=5.0s: narrow corridor clearance (~0.86m center-to-center -> ~0.50m free gap for 0.32m robot)
        t_gate1 = jitter(4.6, 5.4, 5.0)
        gap1 = jitter(0.47, 0.53, 0.49)
        obstacles.append(_intercept_obstacle(traj, t_gate1, 0.0, 0.0, radius=0.19, lateral_shift=gap1))
        obstacles.append(_intercept_obstacle(traj, t_gate1, 0.0, 0.0, radius=0.19, lateral_shift=-gap1))
        # Direct inline obstacle around t=10.5s forcing smooth lateral detour while slipping
        t_mid = jitter(9.8, 11.2, 10.5)
        obstacles.append(_intercept_obstacle(traj, t_mid, 0.0, 0.0, radius=0.22, lateral_shift=jitter(-0.08, 0.08, 0.03)))
        # Gate 2 around t=16.5s
        t_gate2 = jitter(15.8, 17.2, 16.5)
        gap2 = jitter(0.47, 0.53, 0.49)
        obstacles.append(_intercept_obstacle(traj, t_gate2, 0.0, 0.0, radius=0.19, lateral_shift=gap2))
        obstacles.append(_intercept_obstacle(traj, t_gate2, 0.0, 0.0, radius=0.19, lateral_shift=-gap2))

        disturbances = [
            # Strong lateral slip right through Gate 1 and inline obstacle!
            DisturbanceEvent(t_start=3.5, t_end=12.5, d_v=jitter(-0.9, -0.5, -0.7), d_y=jitter(0.16, 0.24, 0.21)),
            # Reverse slip + yaw disturbance around Gate 2
            DisturbanceEvent(t_start=14.0, t_end=21.0, d_omega=jitter(0.8, 1.3, 1.0), d_y=jitter(-0.24, -0.15, -0.20)),
        ]
        noise = np.array([0.004, 0.004, 0.005, 0.012, 0.015], dtype=float)
        return BenchmarkScenario(
            name=scenario_id,
            trajectory=traj,
            duration=24.0,
            init_offset=init_off,
            obstacles=obstacles,
            disturbances=disturbances,
            noise_std=noise,
            seed=seed,
        )

    if scenario_id == "S3_dynamic_crossing":
        init_off = np.array([
            jitter(-0.10, 0.10, 0.0),
            jitter(-0.20, 0.20, -0.15),
            jitter(-0.15, 0.15, 0.10),
        ])
        # 4 moving obstacles crossing transversely across the Figure-8 at staggered times
        obstacles: list[DynamicObstacle] = []
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(4.3, 5.1, 4.7),
                cross_speed=jitter(0.24, 0.38, 0.30),
                side_sign=1.0,
                along_speed=jitter(-0.10, 0.06, -0.04),
                radius=jitter(0.18, 0.21, 0.20),
                lateral_shift=jitter(-0.08, 0.08, 0.02),
                existing_obstacles=obstacles,
            )
        )
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(9.4, 10.6, 10.0),
                cross_speed=jitter(0.24, 0.38, 0.30),
                side_sign=-1.0,
                along_speed=jitter(-0.08, 0.08, 0.0),
                radius=jitter(0.18, 0.21, 0.20),
                lateral_shift=jitter(-0.08, 0.08, -0.03),
                existing_obstacles=obstacles,
            )
        )
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(14.8, 16.0, 15.4),
                cross_speed=jitter(0.24, 0.38, 0.32),
                side_sign=1.0,
                along_speed=jitter(-0.10, 0.06, -0.03),
                radius=jitter(0.18, 0.21, 0.20),
                lateral_shift=jitter(-0.08, 0.08, 0.03),
                existing_obstacles=obstacles,
            )
        )
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(19.4, 20.6, 20.0),
                cross_speed=jitter(0.24, 0.38, 0.30),
                side_sign=-1.0,
                along_speed=jitter(-0.08, 0.08, 0.02),
                radius=jitter(0.18, 0.21, 0.20),
                lateral_shift=jitter(-0.08, 0.08, -0.02),
                existing_obstacles=obstacles,
            )
        )
        disturbances = [
            DisturbanceEvent(t_start=3.0, t_end=11.0, d_v=jitter(-1.1, -0.6, -0.85), d_y=jitter(0.14, 0.22, 0.18)),
            DisturbanceEvent(t_start=12.5, t_end=21.5, d_v=jitter(-0.9, -0.4, -0.65), d_omega=jitter(0.7, 1.2, 0.95), d_y=jitter(-0.22, -0.14, -0.18)),
        ]
        noise = np.array([0.005, 0.005, 0.006, 0.015, 0.018], dtype=float)
        return BenchmarkScenario(
            name=scenario_id,
            trajectory=traj,
            duration=24.0,
            init_offset=init_off,
            obstacles=obstacles,
            disturbances=disturbances,
            noise_std=noise,
            seed=seed,
        )

    if scenario_id == "S4_extreme_stress":
        init_off = np.array([
            jitter(-0.12, 0.12, 0.0),
            jitter(-0.22, 0.22, -0.18),
            jitter(-0.18, 0.18, 0.15),
        ])
        # High-density stress: 2 static gate obstacles + 4 fast transverse dynamic crossers + strong impulse push
        t_g = jitter(6.6, 7.4, 7.0)
        obstacles = [
            # Static narrow gate
            _intercept_obstacle(traj, t_g, 0.0, 0.0, radius=0.18, lateral_shift=0.50),
            _intercept_obstacle(traj, t_g, 0.0, 0.0, radius=0.18, lateral_shift=-0.50),
        ]
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(3.9, 4.5, 4.2),
                cross_speed=jitter(0.30, 0.44, 0.36),
                side_sign=1.0,
                along_speed=jitter(-0.10, 0.05, -0.05),
                radius=0.20,
                lateral_shift=jitter(-0.07, 0.07, 0.02),
                existing_obstacles=obstacles,
            )
        )
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(10.6, 11.6, 11.1),
                cross_speed=jitter(0.30, 0.44, 0.36),
                side_sign=-1.0,
                along_speed=jitter(-0.08, 0.08, 0.0),
                radius=0.20,
                lateral_shift=jitter(-0.07, 0.07, -0.02),
                osc_amp_y=0.05,
                osc_omega=1.1,
                existing_obstacles=obstacles,
            )
        )
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(15.2, 16.3, 15.8),
                cross_speed=jitter(0.30, 0.44, 0.38),
                side_sign=1.0,
                along_speed=jitter(-0.10, 0.05, -0.04),
                radius=0.20,
                lateral_shift=jitter(-0.07, 0.07, 0.03),
                existing_obstacles=obstacles,
            )
        )
        obstacles.append(
            _cross_tangent_obstacle(
                traj,
                t_hit=jitter(19.5, 20.6, 20.1),
                cross_speed=jitter(0.30, 0.44, 0.36),
                side_sign=-1.0,
                along_speed=jitter(-0.08, 0.08, 0.02),
                radius=0.20,
                lateral_shift=jitter(-0.07, 0.07, -0.03),
                existing_obstacles=obstacles,
            )
        )
        disturbances = [
            # Heavy drag + lateral slip + sudden yaw kick while navigating obstacles
            DisturbanceEvent(t_start=2.5, t_end=10.5, d_v=jitter(-1.3, -0.8, -1.05), d_y=jitter(0.18, 0.26, 0.22)),
            DisturbanceEvent(t_start=11.0, t_end=13.5, d_v=jitter(-1.4, -0.9, -1.15), d_omega=jitter(1.1, 1.7, 1.4), d_y=jitter(-0.28, -0.20, -0.24)),
            DisturbanceEvent(t_start=15.0, t_end=22.0, d_v=jitter(-1.1, -0.6, -0.85), d_omega=jitter(-1.3, -0.8, -1.0), d_y=jitter(0.16, 0.25, 0.20)),
        ]
        noise = np.array([0.006, 0.006, 0.008, 0.018, 0.022], dtype=float)
        return BenchmarkScenario(
            name=scenario_id,
            trajectory=traj,
            duration=24.0,
            init_offset=init_off,
            obstacles=obstacles,
            disturbances=disturbances,
            noise_std=noise,
            seed=seed,
        )

    raise ValueError(f"Unknown scenario_id: {scenario_id}")


ALL_SCENARIO_IDS = (
    "S1_disturbed_tracking",
    "S2_slip_corridor",
    "S3_dynamic_crossing",
    "S4_extreme_stress",
)
