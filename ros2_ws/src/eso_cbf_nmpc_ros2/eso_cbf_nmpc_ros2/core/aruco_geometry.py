"""Pure-NumPy planar homography & overhead ArUco marker pose extraction.

Zero OpenCV runtime dependency: OpenCV `cv2.aruco` in the ROS 2 node only detects
2D pixel corners `(TL, TR, BR, BL)` and hands them directly to `OverheadArucoMapper`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config_models import ArucoCameraConfig
from .repo_bridge import load_frozen_modules

_FROZEN = load_frozen_modules()
wrap_angle = _FROZEN.wrap_angle


@dataclass(frozen=True)
class ArucoMarkerDetection:
    """Raw 2D pixel detection of a single square ArUco marker.

    Corner convention matches OpenCV `cv2.aruco`:
    `corners_px` has shape (4, 2) ordered [top-left, top-right, bottom-right, bottom-left],
    where the marker top edge (+y in marker coordinates) points toward the robot nose (+x_body).
    """

    marker_id: int
    corners_px: np.ndarray  # shape (4, 2), float
    timestamp: float


@dataclass(frozen=True)
class WorldMarkerPose:
    """Ground-plane world pose (z = 0) projected from an overhead ArUco marker."""

    marker_id: int
    x: float
    y: float
    theta: float
    marker_size_m: float
    timestamp: float


def _hartley_normalize_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Translate centroid to origin and scale mean distance to sqrt(2) for numerical stability."""
    pts = np.asarray(pts, dtype=float)
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    if mean_dist < 1e-12:
        raise ValueError("Degenerate point set: all points coincide.")
    scale = np.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=float)])
    pts_norm = (T @ pts_h.T).T[:, :2]
    return pts_norm, T


def compute_planar_homography(
    pixel_pts: np.ndarray,
    world_pts: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute 3x3 ground-plane homography H mapping pixel (u, v) -> world (x, y) via normalized DLT.

    Parameters
    ----------
    pixel_pts : array of shape (K, 2), K >= 4
        Image pixel coordinates of floor calibration targets.
    world_pts : array of shape (K, 2), K >= 4
        Corresponding physical ground coordinates in meters.

    Returns
    -------
    H : np.ndarray of shape (3, 3)
        Normalized homography with H[2, 2] == 1.0 (or unit Fro norm if H[2, 2] ~ 0).
    rms_error_m : float
        RMS reprojection error on the calibration points [m].
    """
    p_px = np.asarray(pixel_pts, dtype=float)
    p_w = np.asarray(world_pts, dtype=float)
    if p_px.ndim != 2 or p_px.shape[1] != 2 or p_w.shape != p_px.shape:
        raise ValueError("pixel_pts and world_pts must both have shape (K, 2).")
    if len(p_px) < 4:
        raise ValueError("At least 4 non-collinear correspondences are required for homography.")

    p_px_n, T_px = _hartley_normalize_2d(p_px)
    p_w_n, T_w = _hartley_normalize_2d(p_w)

    K = len(p_px)
    A = np.zeros((2 * K, 9), dtype=float)
    for i in range(K):
        u, v = p_px_n[i]
        x, y = p_w_n[i]
        A[2 * i] = [-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y]

    _, s, vh = np.linalg.svd(A)
    if len(s) < 8 or s[7] < 1e-10:
        raise ValueError("Calibration points are degenerate/collinear; cannot solve homography.")

    H_norm = vh[-1].reshape(3, 3)
    H = np.linalg.inv(T_w) @ H_norm @ T_px
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        H = H / max(float(np.linalg.norm(H)), 1e-12)

    proj = project_pixels_to_world(H, p_px)
    rms_error_m = float(np.sqrt(np.mean(np.sum((proj - p_w) ** 2, axis=1))))
    return H, rms_error_m


def project_pixels_to_world(H: np.ndarray, pixel_pts: np.ndarray) -> np.ndarray:
    """Project (K, 2) pixel coordinates onto world ground plane (K, 2) via homography H."""
    pts = np.asarray(pixel_pts, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=float)])
    mapped = (H @ pts_h.T).T
    w = mapped[:, 2:3]
    if np.any(np.abs(w) < 1e-9):
        raise ValueError("Homography projection hit point at infinity (w ~ 0).")
    world = mapped[:, :2] / w
    return world[0] if single else world


def _polygon_area_2d(corners: np.ndarray) -> float:
    """Absolute area of a 2D polygon via the shoelace formula."""
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class OverheadArucoMapper:
    """Maps raw overhead ArUco 4-corner pixel detections into validated ground-plane poses."""

    def __init__(
        self,
        homography: np.ndarray,
        config: ArucoCameraConfig | None = None,
    ) -> None:
        H = np.asarray(homography, dtype=float)
        if H.shape != (3, 3) or not np.all(np.isfinite(H)):
            raise ValueError("homography must be a finite 3x3 matrix.")
        self.H = H.copy()
        self.config = config or ArucoCameraConfig()

    def project_marker(self, det: ArucoMarkerDetection) -> WorldMarkerPose | None:
        """Validate pixel/world geometry of one marker and return its world pose (or None if rejected)."""
        corners_px = np.asarray(det.corners_px, dtype=float)
        if corners_px.shape != (4, 2) or not np.all(np.isfinite(corners_px)):
            return None

        area_px = _polygon_area_2d(corners_px)
        if area_px < self.config.min_marker_area_px:
            return None

        try:
            corners_w = project_pixels_to_world(self.H, corners_px)
        except ValueError:
            return None

        if not np.all(np.isfinite(corners_w)):
            return None

        # Validate quadrilateral edge lengths and aspect ratio in world meters
        edges = np.array(
            [
                np.linalg.norm(corners_w[1] - corners_w[0]),
                np.linalg.norm(corners_w[2] - corners_w[1]),
                np.linalg.norm(corners_w[3] - corners_w[2]),
                np.linalg.norm(corners_w[0] - corners_w[3]),
            ],
            dtype=float,
        )
        min_edge = float(np.min(edges))
        max_edge = float(np.max(edges))
        if min_edge < self.config.min_world_edge_m or max_edge > self.config.max_world_edge_m:
            return None
        if max_edge / max(min_edge, 1e-9) > self.config.max_aspect_ratio:
            return None

        center = np.mean(corners_w, axis=0)
        xmin, xmax, ymin, ymax = self.config.world_bounds
        if not (xmin <= center[0] <= xmax and ymin <= center[1] <= ymax):
            return None

        # Forward axis: midpoint(BL, BR) -> midpoint(TL, TR)
        top_mid = 0.5 * (corners_w[0] + corners_w[1])
        bot_mid = 0.5 * (corners_w[2] + corners_w[3])
        fwd = top_mid - bot_mid
        if float(np.hypot(fwd[0], fwd[1])) < 1e-6:
            return None

        theta = float(wrap_angle(np.arctan2(fwd[1], fwd[0]) + self.config.camera_yaw_offset_rad))
        return WorldMarkerPose(
            marker_id=int(det.marker_id),
            x=float(center[0]),
            y=float(center[1]),
            theta=theta,
            marker_size_m=float(np.mean(edges)),
            timestamp=float(det.timestamp),
        )

    def split_detections(
        self,
        detections: list[ArucoMarkerDetection],
    ) -> tuple[WorldMarkerPose | None, list[WorldMarkerPose]]:
        """Project a frame of raw ArUco detections into (robot_pose, obstacle_poses)."""
        robot_pose: WorldMarkerPose | None = None
        obstacle_poses: list[WorldMarkerPose] = []
        obs_id_set = set(self.config.obstacle_marker_ids)

        for det in detections:
            pose = self.project_marker(det)
            if pose is None:
                continue
            if pose.marker_id == self.config.robot_marker_id:
                robot_pose = pose
            elif pose.marker_id in obs_id_set:
                obstacle_poses.append(pose)

        return robot_pose, obstacle_poses
