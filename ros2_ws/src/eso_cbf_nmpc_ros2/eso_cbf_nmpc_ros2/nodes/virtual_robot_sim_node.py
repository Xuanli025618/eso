"""ROS 2 Jazzy node: Virtual T3 diff-drive robot + dynamic obstacle plant for Ubuntu RViz2 testing.

Reuses frozen `sim_core.robot_model.rk4_step_perturbed` and `sim_core.scenarios.build_scenario`.
Supports both clean simulation (`noisy_mode=false`) and Sim2Real stress mode (`noisy_mode=true`:
wheel encoder slip, IMU gyro bias, ArUco frame drops/blackouts/reflection glitches, command delay,
and velocity-loop time-constant mismatch).
"""

from __future__ import annotations

from collections import deque
import math
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

from eso_cbf_nmpc_ros2.core.repo_bridge import load_frozen_modules

_FROZEN = load_frozen_modules()
RobotParams = _FROZEN.RobotParams
rk4_step_perturbed = _FROZEN.rk4_step_perturbed
wrap_angle = _FROZEN.wrap_angle

from sim_core.scenarios import build_scenario


def _quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return (0.0, 0.0, math.sin(half), math.cos(half))


class VirtualRobotSimNode(Node):
    """Lightweight plant simulator publishing /odom, /imu, /sim/aruco_robot_pose, /sim/obstacle_poses."""

    def __init__(self) -> None:
        super().__init__("virtual_robot_sim_node")

        self.declare_parameter("scenario_id", "S3_dynamic_crossing")
        self.declare_parameter("seed", 0)
        self.declare_parameter("randomize", False)
        self.declare_parameter("noisy_mode", True)
        self.declare_parameter("sim_rate_hz", 100.0)
        self.declare_parameter("odom_rate_hz", 50.0)
        self.declare_parameter("camera_rate_hz", 30.0)
        self.declare_parameter("cmd_delay_ms", 40.0)
        self.declare_parameter("plant_tau_scale", 1.35)
        self.declare_parameter("aruco_drop_prob", 0.12)
        self.declare_parameter("aruco_glitch_prob", 0.02)
        self.declare_parameter("odom_slip_scale", 0.18)
        self.declare_parameter("imu_bias_z", 0.03)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")

        self._scenario_id = str(self.get_parameter("scenario_id").value)
        self._seed = int(self.get_parameter("seed").value)
        self._randomize = bool(self.get_parameter("randomize").value)
        self._noisy = bool(self.get_parameter("noisy_mode").value)
        self._sim_dt = 1.0 / max(10.0, float(self.get_parameter("sim_rate_hz").value))
        self._odom_dt = 1.0 / max(1.0, float(self.get_parameter("odom_rate_hz").value))
        self._cam_dt = 1.0 / max(1.0, float(self.get_parameter("camera_rate_hz").value))
        self._cmd_delay_s = max(0.0, float(self.get_parameter("cmd_delay_ms").value) * 1e-3) if self._noisy else 0.0
        self._drop_prob = float(self.get_parameter("aruco_drop_prob").value) if self._noisy else 0.0
        self._glitch_prob = float(self.get_parameter("aruco_glitch_prob").value) if self._noisy else 0.0
        self._odom_slip = float(self.get_parameter("odom_slip_scale").value) if self._noisy else 0.0
        self._imu_bias = float(self.get_parameter("imu_bias_z").value) if self._noisy else 0.0
        self._odom_frame = str(self.get_parameter("odom_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)

        tau_scale = float(self.get_parameter("plant_tau_scale").value) if self._noisy else 1.0
        base_p = RobotParams()
        self._plant_params = RobotParams(
            track_width=base_p.track_width,
            wheel_radius=base_p.wheel_radius,
            body_radius=base_p.body_radius,
            mass=base_p.mass,
            v_max=base_p.v_max,
            v_min=base_p.v_min,
            omega_max=base_p.omega_max,
            a_max=base_p.a_max,
            alpha_max=base_p.alpha_max,
            tau_v=base_p.tau_v * tau_scale,
            tau_omega=base_p.tau_omega * tau_scale,
        )

        self._scenario = build_scenario(self._scenario_id, seed=self._seed, randomize=self._randomize)
        p0 = self._scenario.trajectory.sample(0.0)
        self._z = np.array(
            [
                p0.x + self._scenario.init_offset[0],
                p0.y + self._scenario.init_offset[1],
                wrap_angle(p0.theta + self._scenario.init_offset[2]),
                0.0,
                0.0,
            ],
            dtype=float,
        )
        self._sim_t = 0.0
        self._last_wall_t: float | None = None
        self._rng = np.random.default_rng(self._seed + 2026)
        self._cmd_queue: deque[tuple[float, np.ndarray]] = deque()
        self._active_u = np.zeros(2, dtype=float)

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self._pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self._pub_imu = self.create_publisher(Imu, "/imu", 10)
        self._pub_aruco = self.create_publisher(PoseStamped, "/sim/aruco_robot_pose", 10)
        self._pub_obs = self.create_publisher(PoseArray, "/sim/obstacle_poses", 10)

        self.create_timer(self._sim_dt, self._on_sim_step)
        self.create_timer(self._odom_dt, self._on_odom_imu_pub)
        self.create_timer(self._cam_dt, self._on_camera_pub)
        self.get_logger().info(
            f"VirtualRobotSimNode ready (scenario={self._scenario_id}, noisy_mode={self._noisy}, "
            f"tau_v={self._plant_params.tau_v:.3f}s, delay={self._cmd_delay_s*1e3:.0f}ms)"
        )

    def _on_cmd_vel(self, msg: Twist) -> None:
        u = np.array([msg.linear.x, msg.angular.z], dtype=float)
        deliver_t = self._sim_t + self._cmd_delay_s
        self._cmd_queue.append((deliver_t, u))

    def _on_sim_step(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._last_wall_t is None:
            self._last_wall_t = now
            dt_total = self._sim_dt
        else:
            dt_total = min(max(now - self._last_wall_t, 0.0), 0.05)
            self._last_wall_t = now
            if dt_total <= 1e-6:
                return

        n_sub = max(1, int(math.ceil(dt_total / self._sim_dt)))
        dt_sub = dt_total / n_sub
        dur = max(self._scenario.duration, 1.0)
        for _ in range(n_sub):
            while self._cmd_queue and self._cmd_queue[0][0] <= self._sim_t + 1e-9:
                _, self._active_u = self._cmd_queue.popleft()
            t_mod = self._sim_t % dur
            d_true = self._scenario.disturbance_at(t_mod)
            self._z = rk4_step_perturbed(self._z, self._active_u, dt_sub, self._plant_params, d=d_true)
            self._sim_t += dt_sub

    def _on_odom_imu_pub(self) -> None:
        stamp = self.get_clock().now().to_msg()
        v_true, w_true = float(self._z[3]), float(self._z[4])
        if self._noisy:
            v_meas = v_true * (1.0 + self._odom_slip) + float(self._rng.normal(0.0, 0.025))
            w_meas = w_true + float(self._rng.normal(0.0, 0.04))
            w_imu = w_true + self._imu_bias + float(self._rng.normal(0.0, 0.02))
        else:
            v_meas, w_meas, w_imu = v_true, w_true, w_true

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._base_frame
        odom.twist.twist.linear.x = v_meas
        odom.twist.twist.angular.z = w_meas
        self._pub_odom.publish(odom)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self._base_frame
        imu.angular_velocity.z = w_imu
        self._pub_imu.publish(imu)

    def _on_camera_pub(self) -> None:
        stamp = self.get_clock().now().to_msg()
        t_mod = self._sim_t % max(self._scenario.duration, 1.0)

        # Simulate periodic 0.4 s overhead occlusion in noisy mode (every 10 s)
        in_blackout = self._noisy and (5.0 <= (t_mod % 10.0) <= 5.4)
        dropped = in_blackout or (self._rng.random() < self._drop_prob)

        if not dropped:
            px, py, th = float(self._z[0]), float(self._z[1]), float(self._z[2])
            if self._noisy:
                px += float(self._rng.normal(0.0, 0.012))
                py += float(self._rng.normal(0.0, 0.012))
                th = float(wrap_angle(th + float(self._rng.normal(0.0, 0.02))))
                if self._rng.random() < self._glitch_prob:
                    # Overhead glare reflection glitch: wild jump or 180-deg flip
                    px += float(self._rng.choice([-1.5, 1.5]))
                    th = float(wrap_angle(th + math.pi))

            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = self._odom_frame
            ps.pose.position.x = px
            ps.pose.position.y = py
            qx, qy, qz, qw = _quat_from_yaw(th)
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            self._pub_aruco.publish(ps)

        snaps = self._scenario.obstacle_snapshots(t_mod)
        pa = PoseArray()
        pa.header.stamp = stamp
        pa.header.frame_id = self._odom_frame
        for obs in snaps:
            p = Pose()
            ox, oy = float(obs.pos[0]), float(obs.pos[1])
            if self._noisy:
                ox += float(self._rng.normal(0.0, 0.015))
                oy += float(self._rng.normal(0.0, 0.015))
            p.position.x = ox
            p.position.y = oy
            p.position.z = float(obs.radius)
            p.orientation.w = 1.0
            pa.poses.append(p)
        self._pub_obs.publish(pa)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VirtualRobotSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
