"""Pure-Python Phase 3 ROS 2 core test suite (zero rclpy/cv2/pyyaml runtime dependency).

Validates perception geometry, multi-sensor EKF fusion, dynamic obstacle tracking,
hardware-grade safety supervision, dual-rate frozen OSQP closed-loop Sim2Real stress
under simultaneous dirty-data faults, and ROS 2 package integrity / zero math duplication.
"""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController
from sim_core.robot_model import RobotParams, rk4_step_perturbed, wrap_angle
from sim_core.scenarios import build_scenario

from eso_cbf_nmpc_ros2.core import (
    ArucoCameraConfig,
    ArucoMarkerDetection,
    ControllerRuntime,
    ControllerRuntimeConfig,
    DiffDriveEKF,
    DynamicObstacleTracker,
    EKFConfig,
    ObstacleTrackerConfig,
    OverheadArucoMapper,
    SafetySupervisor,
    WatchdogConfig,
    compute_planar_homography,
    project_pixels_to_world,
)


def _build_tilted_overhead_homography() -> tuple[np.ndarray, np.ndarray]:
    """Construct a realistic perspective-tilted overhead USB camera homography.

    Returns
    -------
    H_w2px : (3, 3) ground world (x, y) -> pixel (u, v) homography
    H_px2w : (3, 3) pixel (u, v) -> ground world (x, y) homography normalized by H[2, 2]
    """
    K = np.array(
        [
            [820.0, 0.0, 640.0],
            [0.0, 820.0, 360.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    def _rx(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)

    def _ry(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)

    def _rz(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    # Overhead camera looking down (-z_world -> +z_cam) with realistic roll/pitch/yaw tilt
    R_base = np.diag([1.0, -1.0, -1.0])
    R_tilt = _rz(np.deg2rad(11.0)) @ _ry(np.deg2rad(-8.5)) @ _rx(np.deg2rad(6.5))
    R_w2c = R_tilt @ R_base
    cam_pos_world = np.array([0.22, -0.18, 2.85], dtype=float)
    t_w2c = -R_w2c @ cam_pos_world

    H_w2px = K @ np.column_stack([R_w2c[:, 0], R_w2c[:, 1], t_w2c])
    H_px2w = np.linalg.inv(H_w2px)
    H_px2w = H_px2w / H_px2w[2, 2]
    return H_w2px, H_px2w


def _project_world_to_pixels(H_w2px: np.ndarray, world_pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(world_pts, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=float)])
    mapped = (H_w2px @ pts_h.T).T
    px = mapped[:, :2] / mapped[:, 2:3]
    return px[0] if single else px


def _make_marker_world_corners(
    x: float,
    y: float,
    theta: float,
    length_fwd: float,
    width_lat: float | None = None,
) -> np.ndarray:
    """Generate [TL, TR, BR, BL] ground-plane corners matching OpenCV cv2.aruco convention."""
    w_lat = length_fwd if width_lat is None else width_lat
    center = np.array([x, y], dtype=float)
    fwd = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    left = np.array([-np.sin(theta), np.cos(theta)], dtype=float)
    hf = 0.5 * length_fwd
    hl = 0.5 * w_lat
    return np.array(
        [
            center + hf * fwd + hl * left,  # TL
            center + hf * fwd - hl * left,  # TR
            center - hf * fwd - hl * left,  # BR
            center - hf * fwd + hl * left,  # BL
        ],
        dtype=float,
    )


def _shoelace_area(corners: np.ndarray) -> float:
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def test_aruco_homography_and_marker_projection_and_rejection() -> None:
    """Validate perspective DLT homography recovery, marker pose extraction, and bad-detection rejection."""
    rng = np.random.default_rng(101)
    H_w2px, H_true = _build_tilted_overhead_homography()

    # Confirm non-trivial projective perspective terms exist
    assert np.hypot(H_true[2, 0], H_true[2, 1]) > 1e-6

    # 9 floor calibration points spanning a 3.6 m x 2.4 m arena
    world_cal = np.array(
        [
            [-1.8, -1.2],
            [0.0, -1.2],
            [1.8, -1.2],
            [-1.8, 0.0],
            [0.0, 0.0],
            [1.8, 0.0],
            [-1.8, 1.2],
            [0.0, 1.2],
            [1.8, 1.2],
        ],
        dtype=float,
    )
    pixel_cal = _project_world_to_pixels(H_w2px, world_cal)

    H_est, rms_err_m = compute_planar_homography(pixel_cal, world_cal)
    assert rms_err_m < 1e-6, f"Homography calibration RMS too high: {rms_err_m:.3e} m"
    assert np.allclose(H_est, H_true, atol=1e-6)

    # Check reprojection accuracy on held-out off-grid world points
    held_out_w = np.array([[-1.15, 0.77], [0.92, -0.83], [1.41, 0.96], [-0.44, -0.31]], dtype=float)
    held_out_px = _project_world_to_pixels(H_w2px, held_out_w)
    reproj_w = project_pixels_to_world(H_est, held_out_px)
    assert float(np.max(np.linalg.norm(reproj_w - held_out_w, axis=1))) < 1e-6

    # Build mapper with realistic bounds and validate split_detections under slight pixel noise
    cam_cfg = ArucoCameraConfig(
        robot_marker_id=0,
        obstacle_marker_ids=(1, 2, 3),
        world_bounds=(-4.0, 4.0, -4.0, 4.0),
    )
    mapper = OverheadArucoMapper(H_est, cam_cfg)

    def _noisy_det(marker_id: int, x: float, y: float, th: float, size: float = 0.16, t: float = 1.0) -> ArucoMarkerDetection:
        c_w = _make_marker_world_corners(x, y, th, size)
        c_px = _project_world_to_pixels(H_w2px, c_w) + rng.normal(0.0, 0.35, size=(4, 2))
        return ArucoMarkerDetection(marker_id=marker_id, corners_px=c_px, timestamp=t)

    # Nominal frame with robot, 2 obstacles, and 1 unconfigured ID (ignored)
    detections = [
        _noisy_det(0, 0.85, -0.42, 0.63, size=0.16, t=1.25),
        _noisy_det(1, -0.95, 0.72, -1.25, size=0.18, t=1.25),
        _noisy_det(2, 1.35, 0.58, 2.35, size=0.15, t=1.25),
        _noisy_det(99, 0.10, 0.10, 0.0, size=0.16, t=1.25),
    ]
    robot_pose, obs_poses = mapper.split_detections(detections)
    assert robot_pose is not None
    assert robot_pose.marker_id == 0
    assert np.hypot(robot_pose.x - 0.85, robot_pose.y - (-0.42)) < 0.015
    assert abs(float(wrap_angle(robot_pose.theta - 0.63))) < 0.03
    assert abs(robot_pose.marker_size_m - 0.16) < 0.015

    assert len(obs_poses) == 2
    obs_by_id = {p.marker_id: p for p in obs_poses}
    assert set(obs_by_id.keys()) == {1, 2}
    assert np.hypot(obs_by_id[1].x - (-0.95), obs_by_id[1].y - 0.72) < 0.015
    assert abs(float(wrap_angle(obs_by_id[1].theta - (-1.25)))) < 0.03
    assert np.hypot(obs_by_id[2].x - 1.35, obs_by_id[2].y - 0.58) < 0.015
    assert abs(float(wrap_angle(obs_by_id[2].theta - 2.35))) < 0.03

    # Angle wrap verification right near +pi and -pi
    for near_pi in (np.pi - 0.025, -np.pi + 0.025, np.pi - 0.002):
        rp, ops = mapper.split_detections([_noisy_det(0, -0.55, 0.30, near_pi, size=0.16, t=2.0)])
        assert rp is not None and len(ops) == 0
        assert -np.pi <= rp.theta < np.pi
        assert abs(float(wrap_angle(rp.theta - near_pi))) < 0.035

    # Bad detection 1: tiny pixel area (< min_marker_area_px = 100)
    tiny_px = np.array([[640.0, 360.0], [644.0, 360.0], [644.0, 364.0], [640.0, 364.0]], dtype=float)
    assert _shoelace_area(tiny_px) < cam_cfg.min_marker_area_px
    det_tiny = ArucoMarkerDetection(marker_id=0, corners_px=tiny_px, timestamp=3.0)
    assert mapper.project_marker(det_tiny) is None

    # Bad detection 2: severely skewed aspect ratio (> max_aspect_ratio = 2.2), valid area & edge lengths
    skew_w = _make_marker_world_corners(0.2, 0.1, 0.3, length_fwd=0.075, width_lat=0.30)
    skew_px = _project_world_to_pixels(H_w2px, skew_w)
    assert _shoelace_area(skew_px) > cam_cfg.min_marker_area_px
    det_skew = ArucoMarkerDetection(marker_id=1, corners_px=skew_px, timestamp=3.0)
    assert mapper.project_marker(det_skew) is None

    # Bad detection 3: out-of-bounds world coordinates (outside [-4, 4] x [-4, 4]) with valid area & edges
    oob_w = _make_marker_world_corners(4.75, 0.20, 0.0, length_fwd=0.18, width_lat=0.18)
    oob_px = _project_world_to_pixels(H_w2px, oob_w)
    assert _shoelace_area(oob_px) > cam_cfg.min_marker_area_px
    det_oob = ArucoMarkerDetection(marker_id=2, corners_px=oob_px, timestamp=3.0)
    assert mapper.project_marker(det_oob) is None

    # Bad detection 4: non-finite corner value
    nan_px = tiny_px.copy()
    nan_px[0, 0] = np.nan
    det_nan = ArucoMarkerDetection(marker_id=3, corners_px=nan_px, timestamp=3.0)
    assert mapper.project_marker(det_nan) is None

    # Mixed frame: bad detections must all be rejected while valid robot passes
    rp_mix, obs_mix = mapper.split_detections(
        [det_tiny, det_skew, det_oob, det_nan, _noisy_det(0, 0.0, 0.0, 0.0, t=3.0)]
    )
    assert rp_mix is not None and len(obs_mix) == 0

    # Degenerate / collinear calibration points must raise ValueError
    collinear_w = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=float)
    collinear_px = _project_world_to_pixels(H_w2px, collinear_w)
    with pytest.raises(ValueError):
        compute_planar_homography(collinear_px, collinear_w)

    # Fewer than 4 correspondences must raise ValueError
    with pytest.raises(ValueError):
        compute_planar_homography(pixel_cal[:3], world_cal[:3])


def test_ekf_fusion_rejects_glitches_and_survives_camera_blackout() -> None:
    """Verify 5-state EKF rejects position/yaw glitches, keeps SPD P through 0.5 s blackout, and supports relock."""
    rng = np.random.default_rng(202)
    params = RobotParams()
    ekf = DiffDriveEKF(EKFConfig())

    dt_sim = 0.01  # 100 Hz truth
    duration = 10.0
    n_steps = int(round(duration / dt_sim))

    z_true = np.array([0.0, 0.0, 0.25, 0.0, 0.0], dtype=float)
    next_aruco_t = 0.0
    blackout_start, blackout_end = 5.5, 6.0  # 0.5 s continuous camera blackout

    # Scheduled glitch triggers: (trigger_time, pos_jump_xy, yaw_offset_rad)
    glitch_schedule = [
        (2.0, np.array([2.0, 0.35]), 0.0),          # pure 2.0 m position jump
        (3.3, np.array([0.0, 0.0]), np.pi),         # pure 180-deg yaw reflection
        (4.4, np.array([-1.6, 1.25]), np.pi),       # combined 2.0 m jump + 180-deg flip
    ]
    glitch_idx = 0
    glitches_injected = 0

    pos_errors = np.zeros(n_steps, dtype=float)
    post_blackout_errors: list[float] = []
    max_aruco_age_blackout = 0.0

    for k in range(n_steps):
        t = k * dt_sim
        u_cmd = np.array(
            [
                0.55 + 0.15 * np.sin(0.75 * t),
                0.45 * np.cos(0.55 * t),
            ],
            dtype=float,
        )

        # 50 Hz /odom with 20% wheel slip + noise
        if k % 2 == 0:
            v_odom = 1.20 * z_true[3] + rng.normal(0.0, 0.015)
            w_odom = z_true[4] + rng.normal(0.0, 0.020)
            ekf.update_odom(v_odom, w_odom, t, u_cmd=u_cmd)

            # 50 Hz /imu with +0.04 rad/s uncompensated gyro bias + noise
            w_imu = z_true[4] + 0.04 + rng.normal(0.0, 0.012)
            ekf.update_imu(w_imu, t, u_cmd=u_cmd)

        # 30 Hz ArUco pose with glitches and a 0.5 s continuous blackout
        if t >= next_aruco_t - 1e-9:
            next_aruco_t += 1.0 / 30.0
            in_blackout = blackout_start <= t <= blackout_end
            if not in_blackout:
                if glitch_idx < len(glitch_schedule) and t >= glitch_schedule[glitch_idx][0]:
                    _, dp_g, dyaw_g = glitch_schedule[glitch_idx]
                    glitch_idx += 1
                    glitches_injected += 1
                    res_g = ekf.update_aruco(
                        float(z_true[0] + dp_g[0]),
                        float(z_true[1] + dp_g[1]),
                        float(wrap_angle(z_true[2] + dyaw_g)),
                        t,
                        u_cmd=u_cmd,
                    )
                    assert res_g.accepted is False, f"Glitch #{glitches_injected} was mistakenly accepted!"
                    assert res_g.reinitialized is False
                else:
                    x_m = float(z_true[0] + rng.normal(0.0, 0.012))
                    y_m = float(z_true[1] + rng.normal(0.0, 0.012))
                    th_m = float(wrap_angle(z_true[2] + rng.normal(0.0, 0.020)))
                    ekf.update_aruco(x_m, y_m, th_m, t, u_cmd=u_cmd)

        ekf.predict_to(t, u_cmd=u_cmd)
        est = ekf.estimate(now=t)

        # Covariance must remain strictly symmetric positive-definite at every step
        P = est.covariance
        assert np.allclose(P, P.T, atol=1e-12), "EKF covariance lost symmetry!"
        eigvals = np.linalg.eigvalsh(P)
        assert float(np.min(eigvals)) > 0.0, f"EKF covariance not SPD: min eig={np.min(eigvals):.3e}"

        err = float(np.linalg.norm(est.state[:2] - z_true[:2]))
        pos_errors[k] = err
        if blackout_start <= t <= blackout_end:
            max_aruco_age_blackout = max(max_aruco_age_blackout, est.aruco_age_s)
        if t >= blackout_end + 0.35:
            post_blackout_errors.append(err)

        z_true = rk4_step_perturbed(z_true, u_cmd, dt_sim, params)

    final_est = ekf.estimate(now=duration)
    assert glitches_injected == len(glitch_schedule)
    assert final_est.rejected_aruco_count >= glitches_injected
    assert max_aruco_age_blackout >= 0.45, f"Blackout window did not span ~0.5 s: {max_aruco_age_blackout:.3f} s"
    assert float(np.max(pos_errors)) < 0.12, (
        f"EKF position error exceeded 0.12 m bound: max={np.max(pos_errors):.4f} m"
    )
    assert float(np.max(post_blackout_errors)) < 0.05, (
        f"EKF failed to re-lock below 0.05 m after blackout: max={np.max(post_blackout_errors):.4f} m"
    )

    # Intentional manual robot relocation: N consecutive tight poses at a new distant pose -> reinitialized == True
    reloc_pose = np.array([2.60, -1.85, -0.95], dtype=float)
    n_req = ekf.cfg.allow_reinit_after_rejects
    t_reloc = duration + 0.1
    reinit_result = None
    for i in range(n_req):
        t_reloc += 1.0 / 30.0
        jitter = rng.normal(0.0, 0.008, size=2)
        res = ekf.update_aruco(
            float(reloc_pose[0] + jitter[0]),
            float(reloc_pose[1] + jitter[1]),
            float(wrap_angle(reloc_pose[2] + rng.normal(0.0, 0.01))),
            t_reloc,
        )
        if i < n_req - 1:
            assert res.accepted is False and res.reinitialized is False
        else:
            reinit_result = res

    assert reinit_result is not None
    assert reinit_result.accepted is True
    assert reinit_result.reinitialized is True
    assert reinit_result.reason == "consistent_relock"

    reloc_est = ekf.estimate(now=t_reloc)
    assert float(np.linalg.norm(reloc_est.state[:2] - reloc_pose[:2])) < 0.03
    assert abs(float(wrap_angle(reloc_est.state[2] - reloc_pose[2]))) < 0.05
    assert float(np.min(np.linalg.eigvalsh(reloc_est.covariance))) > 0.0


def test_dynamic_obstacle_tracker_velocity_extrapolation_and_expiry() -> None:
    """Validate tagged & anonymous obstacle velocity EMA convergence, latency extrapolation, sorting, and expiry."""
    rng = np.random.default_rng(303)
    cfg = ObstacleTrackerConfig(
        vel_ema_alpha=0.35,
        max_speed_mps=2.5,
        track_timeout_s=0.60,
        max_extrapolate_s=0.20,
        max_obstacles=4,
    )

    # --- Part A: ID-tagged obstacles with noisy positions ---
    tracker = DynamicObstacleTracker(cfg)
    p1_0, v1_true, r1 = np.array([-1.2, 0.6]), np.array([0.42, -0.24]), 0.22
    p2_0, v2_true, r2 = np.array([1.4, -0.7]), np.array([-0.28, 0.36]), 0.18

    dt_cam = 1.0 / 30.0
    n_frames = 45  # 1.5 s
    t_last = 0.0
    for i in range(n_frames):
        t_last = i * dt_cam
        p1_meas = p1_0 + v1_true * t_last + rng.normal(0.0, 0.005, size=2)
        p2_meas = p2_0 + v2_true * t_last + rng.normal(0.0, 0.005, size=2)
        tracker.update_tagged_obstacles(
            [
                (1, p1_meas, r1, None),
                (2, p2_meas, r2, None),
            ],
            timestamp=t_last,
        )

    snaps_now = tracker.get_snapshots(now=t_last)
    assert len(snaps_now) == 2
    by_r_now = {round(s.radius, 2): s for s in snaps_now}
    assert float(np.linalg.norm(by_r_now[0.22].vel - v1_true)) < 0.10
    assert float(np.linalg.norm(by_r_now[0.18].vel - v2_true)) < 0.10

    # Latency extrapolation within max_extrapolate_s (0.12 s <= 0.20 s)
    dt_lat = 0.12
    snaps_fut = tracker.get_snapshots(now=t_last + dt_lat)
    by_r_fut = {round(s.radius, 2): s for s in snaps_fut}
    assert np.allclose(by_r_fut[0.22].pos, by_r_now[0.22].pos + dt_lat * by_r_now[0.22].vel, atol=1e-9)
    assert np.allclose(by_r_fut[0.18].pos, by_r_now[0.18].pos + dt_lat * by_r_now[0.18].vel, atol=1e-9)
    p1_true_fut = p1_0 + v1_true * (t_last + dt_lat)
    p2_true_fut = p2_0 + v2_true * (t_last + dt_lat)
    assert float(np.linalg.norm(by_r_fut[0.22].pos - p1_true_fut)) < 0.03
    assert float(np.linalg.norm(by_r_fut[0.18].pos - p2_true_fut)) < 0.03

    # Extrapolation cap beyond max_extrapolate_s (0.35 s > 0.20 s, still < track_timeout_s = 0.60 s)
    snaps_cap = tracker.get_snapshots(now=t_last + 0.35)
    by_r_cap = {round(s.radius, 2): s for s in snaps_cap}
    assert np.allclose(
        by_r_cap[0.22].pos,
        by_r_now[0.22].pos + cfg.max_extrapolate_s * by_r_now[0.22].vel,
        atol=1e-9,
    )

    # Closest-first sorting (surface clearance = dist - radius) and max_obstacles truncation
    t_sort = t_last + 0.05
    tracker.reset()
    tracker.update_tagged_obstacles(
        [
            (10, np.array([3.0, 0.0]), 0.20, np.zeros(2)),   # clearance 2.80
            (11, np.array([0.8, 0.0]), 0.15, np.zeros(2)),   # clearance 0.65
            (12, np.array([0.85, 0.0]), 0.35, np.zeros(2)),  # clearance 0.50 (closest surface!)
            (13, np.array([1.5, 0.0]), 0.20, np.zeros(2)),   # clearance 1.30
            (14, np.array([2.2, 0.0]), 0.20, np.zeros(2)),   # clearance 2.00
        ],
        timestamp=t_sort,
    )
    robot_xy = np.array([0.0, 0.0])
    sorted_snaps = tracker.get_snapshots(now=t_sort, robot_xy=robot_xy)
    assert len(sorted_snaps) == cfg.max_obstacles
    clearances = [float(np.linalg.norm(s.pos - robot_xy)) - s.radius for s in sorted_snaps]
    assert clearances == sorted(clearances)
    assert np.isclose(clearances[0], 0.50, atol=1e-9)
    assert np.isclose(clearances[-1], 2.00, atol=1e-9)

    # Stale obstacle expiry after track_timeout_s
    t_exp = t_sort + cfg.track_timeout_s + 0.05
    assert tracker.get_snapshots(now=t_exp) == []

    # --- Part B: Anonymous obstacles with shuffled order + measurement noise ---
    anon_tracker = DynamicObstacleTracker(cfg)
    a1_0, va1, ra1 = np.array([-1.5, -0.5]), np.array([0.35, 0.22]), 0.25
    a2_0, va2, ra2 = np.array([1.6, 0.9]), np.array([-0.32, -0.18]), 0.17

    t_anon_last = 0.0
    for i in range(n_frames):
        t_anon_last = i * dt_cam
        obs_list = [
            (a1_0 + va1 * t_anon_last + rng.normal(0.0, 0.005, size=2), ra1),
            (a2_0 + va2 * t_anon_last + rng.normal(0.0, 0.005, size=2), ra2),
        ]
        # Alternate/shuffle anonymous detection order to verify nearest-neighbor track continuity
        if i % 2 == 1:
            obs_list.reverse()
        anon_tracker.update_anonymous_obstacles(obs_list, timestamp=t_anon_last)

    anon_snaps = anon_tracker.get_snapshots(now=t_anon_last)
    assert len(anon_snaps) == 2
    anon_by_r = {round(s.radius, 2): s for s in anon_snaps}
    assert float(np.linalg.norm(anon_by_r[0.25].vel - va1)) < 0.10
    assert float(np.linalg.norm(anon_by_r[0.17].vel - va2)) < 0.10

    anon_fut = anon_tracker.get_snapshots(now=t_anon_last + 0.10)
    anon_fut_by_r = {round(s.radius, 2): s for s in anon_fut}
    assert np.allclose(
        anon_fut_by_r[0.25].pos,
        anon_by_r[0.25].pos + 0.10 * anon_by_r[0.25].vel,
        atol=1e-9,
    )
    assert anon_tracker.get_snapshots(now=t_anon_last + cfg.track_timeout_s + 0.05) == []


def test_safety_supervisor_watchdog_estop_clamp_and_deadzone() -> None:
    """Validate pose watchdog, E-stop latching, NaN/Inf blocking, saturation/slew clamping, and deadzone lift."""
    cfg = WatchdogConfig(
        pose_timeout_s=0.25,
        v_max=1.0,
        v_min=-0.5,
        omega_max=2.0,
        a_max=1.5,
        alpha_max=3.5,
        deadzone_v=0.0,
        deadzone_omega=0.0,
    )
    sup = SafetySupervisor(cfg)
    dt = 0.02

    # 1) Slew-rate clamping and velocity saturation (positive & negative directions)
    prev_u = np.zeros(2, dtype=float)
    t = 0.0
    for step in range(60):
        t += dt
        res = sup.filter_command(np.array([5.0, 10.0]), now=t, pose_timestamp=t, dt_step=dt)
        assert not res.watchdog_tripped and not res.estop_active and res.reason == "ok"
        if step == 0:
            assert np.allclose(res.u_cmd, [cfg.a_max * dt, cfg.alpha_max * dt], atol=1e-12)
        assert abs(res.u_cmd[0] - prev_u[0]) <= cfg.a_max * dt + 1e-12
        assert abs(res.u_cmd[1] - prev_u[1]) <= cfg.alpha_max * dt + 1e-12
        assert cfg.v_min - 1e-12 <= res.u_cmd[0] <= cfg.v_max + 1e-12
        assert -cfg.omega_max - 1e-12 <= res.u_cmd[1] <= cfg.omega_max + 1e-12
        prev_u = res.u_cmd.copy()
    assert np.allclose(prev_u, [cfg.v_max, cfg.omega_max], atol=1e-12)

    for _ in range(100):
        t += dt
        res = sup.filter_command(np.array([-5.0, -10.0]), now=t, pose_timestamp=t, dt_step=dt)
        assert not res.watchdog_tripped
        assert abs(res.u_cmd[0] - prev_u[0]) <= cfg.a_max * dt + 1e-12
        assert abs(res.u_cmd[1] - prev_u[1]) <= cfg.alpha_max * dt + 1e-12
        prev_u = res.u_cmd.copy()
    assert np.allclose(prev_u, [cfg.v_min, -cfg.omega_max], atol=1e-12)

    # 2) Pose staleness watchdog immediately cuts to exact [0, 0] (bypassing slew limit)
    stale_pose_t = t - (cfg.pose_timeout_s + 0.05)
    res_stale = sup.filter_command(np.array([0.4, 0.5]), now=t, pose_timestamp=stale_pose_t, dt_step=dt)
    assert res_stale.watchdog_tripped is True
    assert res_stale.estop_active is False
    assert res_stale.reason == "pose_timeout"
    assert np.array_equal(res_stale.u_cmd, np.zeros(2, dtype=float))

    # Missing pose_timestamp or missing raw_u also trips watchdog to [0, 0]
    res_no_pose = sup.filter_command(np.array([0.3, 0.2]), now=t, pose_timestamp=None, dt_step=dt)
    assert res_no_pose.watchdog_tripped is True and np.array_equal(res_no_pose.u_cmd, np.zeros(2))
    res_no_cmd = sup.filter_command(None, now=t, pose_timestamp=t, dt_step=dt)
    assert res_no_cmd.watchdog_tripped is True and np.array_equal(res_no_cmd.u_cmd, np.zeros(2))

    # 3) E-stop latching until explicit clear_estop
    for _ in range(20):
        t += dt
        sup.filter_command(np.array([0.6, 0.8]), now=t, pose_timestamp=t, dt_step=dt)

    sup.trigger_estop("emergency_button")
    assert sup.estop_active is True
    for _ in range(5):
        t += dt
        res_estop = sup.filter_command(np.array([0.6, 0.8]), now=t, pose_timestamp=t, dt_step=dt)
        assert res_estop.estop_active is True
        assert res_estop.watchdog_tripped is False
        assert res_estop.reason == "emergency_button"
        assert np.array_equal(res_estop.u_cmd, np.zeros(2, dtype=float))

    sup.clear_estop()
    assert sup.estop_active is False
    t += dt
    res_resume = sup.filter_command(np.array([0.6, 0.8]), now=t, pose_timestamp=t, dt_step=dt)
    assert not res_resume.estop_active and not res_resume.watchdog_tripped
    assert np.allclose(res_resume.u_cmd, [cfg.a_max * dt, cfg.alpha_max * dt], atol=1e-12)

    # 4) NaN / Inf raw commands blocked immediately to exact [0, 0]
    for bad_u in (
        np.array([np.nan, 0.1]),
        np.array([0.2, np.inf]),
        np.array([-np.inf, 0.0]),
    ):
        t += dt
        res_bad = sup.filter_command(bad_u, now=t, pose_timestamp=t, dt_step=dt)
        assert res_bad.watchdog_tripped is True
        assert res_bad.reason == "non_finite_cmd"
        assert np.array_equal(res_bad.u_cmd, np.zeros(2, dtype=float))

    # 5) Optional motor deadzone lift
    dz_cfg = WatchdogConfig(
        pose_timeout_s=0.25,
        v_max=1.0,
        v_min=-0.5,
        omega_max=2.0,
        a_max=1.5,
        alpha_max=3.5,
        deadzone_v=0.08,
        deadzone_omega=0.12,
        deadzone_eps=1e-3,
    )
    dz_sup = SafetySupervisor(dz_cfg)
    res_zero = dz_sup.filter_command(np.array([0.0, 0.0]), now=1.0, pose_timestamp=1.0, dt_step=dt)
    assert np.array_equal(res_zero.u_cmd, np.zeros(2, dtype=float))

    res_tiny = dz_sup.filter_command(np.array([5e-4, -5e-4]), now=1.02, pose_timestamp=1.02, dt_step=dt)
    assert np.allclose(res_tiny.u_cmd, [5e-4, -5e-4], atol=1e-12)

    dz_sup.reset()
    res_lift = dz_sup.filter_command(np.array([0.02, -0.04]), now=2.0, pose_timestamp=2.0, dt_step=dt)
    assert np.allclose(res_lift.u_cmd, [0.02 + 0.08, -(0.04 + 0.12)], atol=1e-12)

    # Deadzone lift must still respect hard velocity saturation
    t_dz = 2.0
    for _ in range(80):
        t_dz += dt
        res_sat = dz_sup.filter_command(np.array([1.0, 2.0]), now=t_dz, pose_timestamp=t_dz, dt_step=dt)
    assert np.allclose(res_sat.u_cmd, [dz_cfg.v_max, dz_cfg.omega_max], atol=1e-12)


def test_dual_rate_runtime_dirty_data_closed_loop_sim2real_stress() -> None:
    """Flagship Sim2Real closed-loop stress test on S3_dynamic_crossing (seed=0) with all dirty faults active."""
    rng = np.random.default_rng(505)
    scen = build_scenario("S3_dynamic_crossing", seed=0, randomize=True)

    # Match ControllerRuntime trajectory to S3_dynamic_crossing while keeping frozen Phase 2 MPC defaults
    rt_cfg = ControllerRuntimeConfig(
        traj_amp_x=scen.trajectory.amp_x,
        traj_amp_y=scen.trajectory.amp_y,
        traj_period=scen.trajectory.period,
    )
    runtime = ControllerRuntime(rt_cfg)
    ekf = DiffDriveEKF(EKFConfig())
    tracker = DynamicObstacleTracker(ObstacleTrackerConfig())

    # 30% plant velocity-loop mismatch relative to nominal controller model (tau = 0.08 s)
    plant_params = RobotParams(
        tau_v=1.30 * 0.08,
        tau_omega=1.30 * 0.08,
    )

    p0 = scen.trajectory.sample(0.0)
    z_true = np.array(
        [
            p0.x + scen.init_offset[0],
            p0.y + scen.init_offset[1],
            float(wrap_angle(p0.theta + scen.init_offset[2])),
            0.0,
            0.0,
        ],
        dtype=float,
    )

    dt_sim = 0.01  # 100 Hz true plant physics
    sim_duration = 15.0
    n_steps = int(round(sim_duration / dt_sim))

    # 40 ms actuator / Wi-Fi command delay queue (4 steps at 100 Hz)
    cmd_delay_queue: deque[np.ndarray] = deque([np.zeros(2, dtype=float) for _ in range(4)])
    u_pub = np.zeros(2, dtype=float)

    next_aruco_t = 0.0
    blackout_window = (6.2, 6.6)  # 0.4 s forced continuous ArUco blackout
    glitch_times = [2.0, 4.5, 8.0, 10.5, 13.0]
    glitch_idx = 0
    injected_glitches = 0
    imu_static_bias = 0.04

    min_true_clearance = float("inf")
    solve_times_ms: list[float] = []
    feasible_flags: list[bool] = []
    latest_est = ekf.estimate(now=0.0)

    for k in range(n_steps):
        t = k * dt_sim
        true_snaps = scen.obstacle_snapshots(t)

        # Evaluate true robot-obstacle physical clearance at 100 Hz
        for obs in true_snaps:
            clr = float(np.linalg.norm(z_true[:2] - obs.pos)) - (plant_params.body_radius + obs.radius)
            if clr < min_true_clearance:
                min_true_clearance = clr

        # 50 Hz /odom (18% wheel slip + noise) and 50 Hz /imu (static bias + noise)
        if k % 2 == 0:
            v_odom = 0.82 * z_true[3] + rng.normal(0.0, 0.020)
            w_odom = z_true[4] + rng.normal(0.0, 0.025)
            ekf.update_odom(v_odom, w_odom, t, u_cmd=u_pub)

            w_imu = z_true[4] + imu_static_bias + rng.normal(0.0, 0.015)
            ekf.update_imu(w_imu, t, u_cmd=u_pub)

        # 30 Hz overhead ArUco: 12% random drops, 0.4 s blackout, 1.2 cm Gaussian noise, 1.8 m / 180-deg glitches
        if t >= next_aruco_t - 1e-9:
            next_aruco_t += 1.0 / 30.0
            in_blackout = blackout_window[0] <= t <= blackout_window[1]
            if not in_blackout:
                if glitch_idx < len(glitch_times) and t >= glitch_times[glitch_idx]:
                    glitch_idx += 1
                    injected_glitches += 1
                    res_g = ekf.update_aruco(
                        float(z_true[0] + 1.80),
                        float(z_true[1] - 0.55),
                        float(wrap_angle(z_true[2] + np.pi)),
                        t,
                        u_cmd=u_pub,
                    )
                    assert res_g.accepted is False, f"Injected reflection glitch at t={t:.2f} s was not rejected!"
                elif k == 0 or rng.random() >= 0.12:
                    x_m = float(z_true[0] + rng.normal(0.0, 0.012))
                    y_m = float(z_true[1] + rng.normal(0.0, 0.012))
                    th_m = float(wrap_angle(z_true[2] + rng.normal(0.0, 0.020)))
                    ekf.update_aruco(x_m, y_m, th_m, t, u_cmd=u_pub)

                    # Update dynamic obstacle tracker from noisy ArUco obstacle centroids
                    tagged_obs = [
                        (
                            obs_idx + 1,
                            obs.pos + rng.normal(0.0, 0.012, size=2),
                            obs.radius,
                            None,
                        )
                        for obs_idx, obs in enumerate(true_snaps)
                    ]
                    tracker.update_tagged_obstacles(tagged_obs, timestamp=t)

        # 20 Hz frozen OSQP MPC solve
        if k % 5 == 0:
            ekf.predict_to(t, u_cmd=u_pub)
            latest_est = ekf.estimate(now=t)
            obs_est = tracker.get_snapshots(now=t, robot_xy=latest_est.state[:2])
            tick = runtime.step_mpc(
                now=t,
                state_5d=latest_est.state,
                state_timestamp=latest_est.timestamp,
                obstacles=obs_est,
            )
            assert tick is not None, f"MPC tick returned None unexpectedly at t={t:.2f} s"
            solve_times_ms.append(tick.solve_time_ms)
            feasible_flags.append(tick.feasible)

        # 50 Hz watchdog & /cmd_vel publish
        if k % 2 == 0:
            latest_est = ekf.estimate(now=t)
            pub_res = runtime.step_publish(now=t, state_timestamp=latest_est.timestamp, dt_step=0.02)
            assert not pub_res.watchdog_tripped, f"Unexpected watchdog trip at t={t:.2f} s: {pub_res.reason}"
            u_pub = pub_res.u_cmd.copy()

        # 100 Hz true plant evolution through 40 ms actuator/Wi-Fi delay queue
        cmd_delay_queue.append(u_pub.copy())
        u_applied = cmd_delay_queue.popleft()
        d_true = scen.disturbance_at(t)
        z_true = rk4_step_perturbed(z_true, u_applied, dt_sim, plant_params, d=d_true)

    median_ms = float(np.median(solve_times_ms))
    p99_ms = float(np.percentile(solve_times_ms, 99))

    assert min_true_clearance > 0.0, f"Sim2Real stress collision! min_true_clearance={min_true_clearance:.4f} m"
    assert len(feasible_flags) == int(round(sim_duration * rt_cfg.mpc_rate_hz))
    assert all(feasible_flags), "Detected MPC infeasibility during Sim2Real dirty-data stress test!"
    assert injected_glitches == len(glitch_times)
    assert ekf.estimate(now=sim_duration).rejected_aruco_count >= injected_glitches
    assert median_ms < 5.0, f"Median OSQP solve time exceeded 5.0 ms: {median_ms:.2f} ms"
    assert p99_ms < 10.0, f"P99 OSQP solve time exceeded 10.0 ms: {p99_ms:.2f} ms"

    # End-of-run watchdog verification: freeze pose timestamp > pose_timeout_s -> immediate exact [0.0, 0.0]
    stale_now = latest_est.timestamp + rt_cfg.pose_timeout_s + 0.05
    cut_res = runtime.step_publish(now=stale_now, state_timestamp=latest_est.timestamp, dt_step=0.02)
    assert cut_res.watchdog_tripped is True
    assert cut_res.reason == "pose_timeout"
    assert np.array_equal(cut_res.u_cmd, np.zeros(2, dtype=float))
    assert runtime.step_mpc(
        now=stale_now,
        state_5d=latest_est.state,
        state_timestamp=latest_est.timestamp,
        obstacles=[],
    ) is None


def test_ros2_package_syntax_and_zero_math_duplication() -> None:
    """Verify ROS 2 XML/Python syntax health and zero duplicated Phase 2 control math inside ros2_ws/."""
    repo_root = Path(__file__).resolve().parent.parent
    ros2_ws = repo_root / "ros2_ws"
    pkg_root = ros2_ws / "src" / "eso_cbf_nmpc_ros2"

    # 1) Well-formed XML check for package.xml and CycloneDDS profile
    xml_targets = [
        pkg_root / "package.xml",
        ros2_ws / "cyclonedds_jazzy_t3.xml",
    ]
    for xml_path in xml_targets:
        assert xml_path.is_file(), f"Missing required XML file: {xml_path}"
        tree = ET.parse(xml_path)
        assert tree.getroot() is not None

    # 2) Every .py file under ros2_ws/src/eso_cbf_nmpc_ros2/ parses cleanly with ast.parse
    pkg_py_files = sorted(pkg_root.rglob("*.py"))
    assert len(pkg_py_files) > 0, f"No Python files found under {pkg_root}"
    for py_file in pkg_py_files:
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))

    # 3) ControllerRuntime.controller is an exact instance of the frozen Phase 2 OSQP controller
    runtime = ControllerRuntime()
    assert type(runtime.controller) is ESOCBFLTVMPCController
    assert isinstance(runtime.controller, ESOCBFLTVMPCController)
    assert runtime.controller.__class__.__module__ == "controllers.eso_cbf_ltv_mpc_osqp"

    # 4) No file anywhere in ros2_ws/ defines a duplicate ESOCBFLTVMPCController or DiscreteLESO class
    forbidden_classes = {"ESOCBFLTVMPCController", "DiscreteLESO"}
    for py_file in sorted(ros2_ws.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert node.name not in forbidden_classes, (
                    f"Forbidden duplicated control class `{node.name}` found in {py_file}"
                )
