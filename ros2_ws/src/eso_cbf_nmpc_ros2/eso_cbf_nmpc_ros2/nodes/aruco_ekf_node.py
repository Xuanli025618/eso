"""ROS 2 Jazzy node: Overhead ArUco + /odom + /imu EKF fusion & dynamic obstacle tracking.

Thin ROS 2 communication glue delegating all geometry, EKF math, outlier rejection, and
obstacle velocity tracking to `eso_cbf_nmpc_ros2.core`.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseArray, PoseStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster

from eso_cbf_nmpc_ros2.core.aruco_geometry import (
    ArucoMarkerDetection,
    OverheadArucoMapper,
)
from eso_cbf_nmpc_ros2.core.config_models import (
    ArucoCameraConfig,
    EKFConfig,
    ObstacleTrackerConfig,
    default_homography_matrix,
)
from eso_cbf_nmpc_ros2.core.ekf_fusion import DiffDriveEKF
from eso_cbf_nmpc_ros2.core.obstacle_tracker import DynamicObstacleTracker


def _yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(math.atan2(siny_cosp, cosy_cosp))


def _quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _load_homography_yaml(yaml_path: str) -> np.ndarray:
    if not yaml_path:
        return default_homography_matrix()
    path = Path(yaml_path)
    if not path.is_file():
        return default_homography_matrix()
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "homography" in data:
            H = np.asarray(data["homography"], dtype=float).reshape(3, 3)
            if np.all(np.isfinite(H)):
                return H
    except Exception:
        pass
    return default_homography_matrix()


class ArucoEKFNode(Node):
    """Fuses wheel odometry, IMU gyro, and overhead ArUco poses into 50 Hz 5D robot state."""

    def __init__(self) -> None:
        super().__init__("aruco_ekf_node")

        # Declare ROS 2 parameters
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("use_camera_aruco", False)
        self.declare_parameter("aruco_dict", "DICT_4X4_50")
        self.declare_parameter("robot_marker_id", 0)
        self.declare_parameter("obstacle_marker_ids", [1, 2, 3, 4, 5, 6])
        self.declare_parameter("default_obstacle_radius", 0.20)
        self.declare_parameter("homography_yaml", "")
        self.declare_parameter("camera_yaw_offset_rad", 0.0)
        self.declare_parameter("tau_v", 0.08)
        self.declare_parameter("tau_omega", 0.08)
        self.declare_parameter("proc_std_xy", 0.08)
        self.declare_parameter("proc_std_theta", 0.06)
        self.declare_parameter("proc_std_v", 0.45)
        self.declare_parameter("proc_std_omega", 0.75)
        self.declare_parameter("odom_std_v", 0.06)
        self.declare_parameter("odom_std_omega", 0.10)
        self.declare_parameter("imu_std_omega", 0.04)
        self.declare_parameter("aruco_std_xy", 0.015)
        self.declare_parameter("aruco_std_theta", 0.03)
        self.declare_parameter("imu_gyro_bias_z", 0.0)
        self.declare_parameter("aruco_chi2_pos_thresh", 13.82)
        self.declare_parameter("aruco_yaw_gate_rad", 0.65)
        self.declare_parameter("track_timeout_s", 0.60)
        self.declare_parameter("vel_ema_alpha", 0.45)

        self._odom_frame = str(self.get_parameter("odom_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        self._use_camera = bool(self.get_parameter("use_camera_aruco").value)

        ekf_cfg = EKFConfig(
            tau_v=float(self.get_parameter("tau_v").value),
            tau_omega=float(self.get_parameter("tau_omega").value),
            proc_std_xy=float(self.get_parameter("proc_std_xy").value),
            proc_std_theta=float(self.get_parameter("proc_std_theta").value),
            proc_std_v=float(self.get_parameter("proc_std_v").value),
            proc_std_omega=float(self.get_parameter("proc_std_omega").value),
            odom_std_v=float(self.get_parameter("odom_std_v").value),
            odom_std_omega=float(self.get_parameter("odom_std_omega").value),
            imu_std_omega=float(self.get_parameter("imu_std_omega").value),
            aruco_std_xy=float(self.get_parameter("aruco_std_xy").value),
            aruco_std_theta=float(self.get_parameter("aruco_std_theta").value),
            imu_gyro_bias_z=float(self.get_parameter("imu_gyro_bias_z").value),
            aruco_chi2_pos_thresh=float(self.get_parameter("aruco_chi2_pos_thresh").value),
            aruco_yaw_gate_rad=float(self.get_parameter("aruco_yaw_gate_rad").value),
        )
        cam_cfg = ArucoCameraConfig(
            robot_marker_id=int(self.get_parameter("robot_marker_id").value),
            obstacle_marker_ids=tuple(int(i) for i in self.get_parameter("obstacle_marker_ids").value),
            default_obstacle_radius=float(self.get_parameter("default_obstacle_radius").value),
            camera_yaw_offset_rad=float(self.get_parameter("camera_yaw_offset_rad").value),
        )
        trk_cfg = ObstacleTrackerConfig(
            vel_ema_alpha=float(self.get_parameter("vel_ema_alpha").value),
            track_timeout_s=float(self.get_parameter("track_timeout_s").value),
            default_radius_m=float(self.get_parameter("default_obstacle_radius").value),
        )

        self._ekf = DiffDriveEKF(ekf_cfg)
        self._tracker = DynamicObstacleTracker(trk_cfg)
        self._cam_cfg = cam_cfg
        H = _load_homography_yaml(str(self.get_parameter("homography_yaml").value))
        self._mapper = OverheadArucoMapper(H, cam_cfg)
        self._last_cmd: np.ndarray | None = None

        # Optional lazy OpenCV ArUco detector for real USB overhead camera
        self._cv2 = None
        self._cv_bridge = None
        self._aruco_detector = None
        if self._use_camera:
            self._init_opencv_aruco(str(self.get_parameter("aruco_dict").value))

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Odometry, "/odom", self._on_odom, sensor_qos)
        self.create_subscription(Imu, "/imu", self._on_imu, sensor_qos)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(PoseStamped, "/sim/aruco_robot_pose", self._on_sim_aruco_pose, 10)
        self.create_subscription(PoseArray, "/sim/obstacle_poses", self._on_sim_obstacles, 10)
        if self._use_camera:
            self.create_subscription(Image, "/camera/image_raw", self._on_camera_image, sensor_qos)

        self._pub_odom = self.create_publisher(Odometry, "/eso_cbf/odom_fused", 10)
        self._pub_obstacles = self.create_publisher(Float64MultiArray, "/eso_cbf/obstacles", 10)
        self._tf_broadcaster = TransformBroadcaster(self)

        rate_hz = max(1.0, float(self.get_parameter("publish_rate_hz").value))
        self._pub_dt = 1.0 / rate_hz
        self._last_pub_t: float = -1e9
        self.create_timer(self._pub_dt, self._on_publish_timer)
        self.get_logger().info(
            f"ArucoEKFNode ready (pub={rate_hz:.1f} Hz event-synced, use_camera_aruco={self._use_camera})"
        )

    def _init_opencv_aruco(self, dict_name: str) -> None:
        try:
            import cv2  # type: ignore
            from cv_bridge import CvBridge  # type: ignore

            dict_id = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_4X4_50)
            aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
            params = cv2.aruco.DetectorParameters()
            self._cv2 = cv2
            self._cv_bridge = CvBridge()
            self._aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        except Exception as exc:
            self.get_logger().error(
                f"Failed to initialize OpenCV ArUco detector ({exc}); falling back to /sim/aruco_robot_pose."
            )
            self._use_camera = False

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._last_cmd = np.array([msg.linear.x, msg.angular.z], dtype=float)

    def _on_odom(self, msg: Odometry) -> None:
        t = self._now_sec()
        self._ekf.update_odom(
            v_meas=float(msg.twist.twist.linear.x),
            omega_meas=float(msg.twist.twist.angular.z),
            timestamp=t,
            u_cmd=self._last_cmd,
        )

    def _on_imu(self, msg: Imu) -> None:
        t = self._now_sec()
        self._ekf.update_imu(
            omega_imu=float(msg.angular_velocity.z),
            timestamp=t,
            u_cmd=self._last_cmd,
        )
        # Publish immediately after /imu (which follows /odom) so both twist & gyro are fused.
        if self._ekf.initialized and (t - self._last_pub_t) >= 0.5 * self._pub_dt:
            self._publish_fused_state(t)

    def _on_sim_aruco_pose(self, msg: PoseStamped) -> None:
        t = self._now_sec()
        q = msg.pose.orientation
        yaw = _yaw_from_quat(q.x, q.y, q.z, q.w)
        res = self._ekf.update_aruco(
            x_meas=float(msg.pose.position.x),
            y_meas=float(msg.pose.position.y),
            theta_meas=yaw,
            timestamp=t,
            u_cmd=self._last_cmd,
        )
        if not res.accepted:
            self.get_logger().warn(
                f"Rejected ArUco pose ({res.reason}, maha2={res.maha_pos_sq:.2f}, dyaw={res.yaw_innov_rad:.2f})",
                throttle_duration_sec=1.0,
            )

    def _on_sim_obstacles(self, msg: PoseArray) -> None:
        t = self._now_sec()
        obs_list = []
        for pose in msg.poses:
            rad = float(pose.position.z) if pose.position.z > 0.01 else self._cam_cfg.default_obstacle_radius
            obs_list.append((np.array([pose.position.x, pose.position.y], dtype=float), rad))
        self._tracker.update_anonymous_obstacles(obs_list, timestamp=t)

    def _on_camera_image(self, msg: Image) -> None:
        if self._aruco_detector is None or self._cv_bridge is None:
            return
        t = self._now_sec()
        gray = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        corners_list, ids, _ = self._aruco_detector.detectMarkers(gray)
        if ids is None:
            return

        detections = [
            ArucoMarkerDetection(
                marker_id=int(mid),
                corners_px=np.asarray(corners, dtype=float).reshape(4, 2),
                timestamp=t,
            )
            for corners, mid in zip(corners_list, ids.ravel())
        ]
        robot_pose, obs_poses = self._mapper.split_detections(detections)

        if robot_pose is not None:
            self._ekf.update_aruco(
                robot_pose.x,
                robot_pose.y,
                robot_pose.theta,
                timestamp=t,
                u_cmd=self._last_cmd,
            )
        if obs_poses:
            tagged = [
                (
                    p.marker_id,
                    np.array([p.x, p.y], dtype=float),
                    self._cam_cfg.radius_for_marker(p.marker_id),
                    None,
                )
                for p in obs_poses
            ]
            self._tracker.update_tagged_obstacles(tagged, timestamp=t)

    def _on_publish_timer(self) -> None:
        t = self._now_sec()
        if not self._ekf.initialized:
            return
        # Fallback keepalive if /odom is absent or slower than publish_rate_hz
        if (t - self._last_pub_t) < 0.85 * self._pub_dt:
            return
        self._publish_fused_state(t)

    def _publish_fused_state(self, t: float) -> None:
        self._last_pub_t = t
        self._ekf.predict_to(t, u_cmd=self._last_cmd)
        est = self._ekf.estimate(now=t)
        px, py, th, v, w = est.state
        qx, qy, qz, qw = _quat_from_yaw(th)
        stamp = self.get_clock().now().to_msg()

        odom_msg = Odometry()
        odom_msg.header.stamp = stamp
        odom_msg.header.frame_id = self._odom_frame
        odom_msg.child_frame_id = self._base_frame
        odom_msg.pose.pose.position.x = float(px)
        odom_msg.pose.pose.position.y = float(py)
        odom_msg.pose.pose.orientation.x = qx
        odom_msg.pose.pose.orientation.y = qy
        odom_msg.pose.pose.orientation.z = qz
        odom_msg.pose.pose.orientation.w = qw
        odom_msg.twist.twist.linear.x = float(v)
        odom_msg.twist.twist.angular.z = float(w)
        self._pub_odom.publish(odom_msg)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = self._odom_frame
        tf_msg.child_frame_id = self._base_frame
        tf_msg.transform.translation.x = float(px)
        tf_msg.transform.translation.y = float(py)
        tf_msg.transform.rotation.x = qx
        tf_msg.transform.rotation.y = qy
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform(tf_msg)

        snaps = self._tracker.get_snapshots(now=t, robot_xy=est.state[:2])
        obs_msg = Float64MultiArray()
        flat: list[float] = []
        for s in snaps:
            flat.extend([float(s.pos[0]), float(s.pos[1]), float(s.vel[0]), float(s.vel[1]), float(s.radius)])
        obs_msg.data = flat
        self._pub_obstacles.publish(obs_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArucoEKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
