"""Pure-Python core modules (zero rclpy/cv2 runtime dependency) for Phase 3 ROS 2 nodes."""

from .repo_bridge import ensure_repo_on_path, load_frozen_modules
from .config_models import (
    ArucoCameraConfig,
    ControllerRuntimeConfig,
    EKFConfig,
    ObstacleTrackerConfig,
    WatchdogConfig,
)
from .aruco_geometry import (
    ArucoMarkerDetection,
    OverheadArucoMapper,
    WorldMarkerPose,
    compute_planar_homography,
    project_pixels_to_world,
)
from .ekf_fusion import ArucoUpdateResult, DiffDriveEKF, EKFState
from .obstacle_tracker import DynamicObstacleTracker
from .safety_supervisor import SafeCommandResult, SafetySupervisor
from .controller_runtime import ControllerRuntime, RuntimeTickResult

__all__ = [
    "ensure_repo_on_path",
    "load_frozen_modules",
    "ArucoCameraConfig",
    "ControllerRuntimeConfig",
    "EKFConfig",
    "ObstacleTrackerConfig",
    "WatchdogConfig",
    "ArucoMarkerDetection",
    "OverheadArucoMapper",
    "WorldMarkerPose",
    "compute_planar_homography",
    "project_pixels_to_world",
    "ArucoUpdateResult",
    "DiffDriveEKF",
    "EKFState",
    "DynamicObstacleTracker",
    "SafeCommandResult",
    "SafetySupervisor",
    "ControllerRuntime",
    "RuntimeTickResult",
]
