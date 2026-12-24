"""ROS 2 Jazzy node: Dual-rate frozen ESO-CBF-LTV-MPC (OSQP) controller + RViz2 visualizer.

Directly reuses the frozen Phase 2 `ESOCBFLTVMPCController` via `ControllerRuntime`:
- 20 Hz (`dt = 0.05 s`) OSQP solve loop preserving exact Phase 2 calibration (`N=16 -> 0.8 s`).
- 50 Hz (`dt = 0.02 s`) safety watchdog & `/cmd_vel` output gate.
- Live RViz2 visualization of reference path, predicted horizon, driven trail, safety circle,
  dynamic obstacles + velocity arrows, and real-time solve/ESO HUD telemetry.
"""

from __future__ import annotations

import math
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from eso_cbf_nmpc_ros2.core.config_models import ControllerRuntimeConfig
from eso_cbf_nmpc_ros2.core.controller_runtime import ControllerRuntime
from eso_cbf_nmpc_ros2.core.repo_bridge import load_frozen_modules

_FROZEN = load_frozen_modules()
ObstacleSnapshot = _FROZEN.ObstacleSnapshot


def _yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    return float(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))


def _pose_stamped(x: float, y: float, yaw: float, frame_id: str, stamp) -> PoseStamped:
    ps = PoseStamped()
    ps.header.frame_id = frame_id
    ps.header.stamp = stamp
    ps.pose.position.x = float(x)
    ps.pose.position.y = float(y)
    half = 0.5 * float(yaw)
    ps.pose.orientation.z = math.sin(half)
    ps.pose.orientation.w = math.cos(half)
    return ps


class MPCControllerNode(Node):
    """Thin ROS 2 node running frozen OSQP ESO-CBF-MPC with 50 Hz watchdog & RViz2 overlays."""

    def __init__(self) -> None:
        super().__init__("mpc_controller_node")

        self.declare_parameter("mpc_rate_hz", 20.0)
        self.declare_parameter("pub_rate_hz", 50.0)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("horizon", 16)
        self.declare_parameter("cbf_horizon", 12)
        self.declare_parameter("max_obstacles", 6)
        self.declare_parameter("omega_o", 16.0)
        self.declare_parameter("cbf_gamma", 0.22)
        self.declare_parameter("safety_margin", 0.08)
        self.declare_parameter("margin_max", 0.14)
        self.declare_parameter("use_eso", True)
        self.declare_parameter("use_safety_filter", True)
        self.declare_parameter("sqp_iters_near_obs", 2)
        self.declare_parameter("trajectory_type", "figure8")
        self.declare_parameter("traj_amp_x", 2.0)
        self.declare_parameter("traj_amp_y", 1.2)
        self.declare_parameter("traj_period", 24.0)
        self.declare_parameter("circle_radius", 1.5)
        self.declare_parameter("circle_speed", 0.6)
        self.declare_parameter("body_radius", 0.16)
        self.declare_parameter("v_max", 1.0)
        self.declare_parameter("v_min", -0.5)
        self.declare_parameter("omega_max", 2.0)
        self.declare_parameter("a_max", 1.5)
        self.declare_parameter("alpha_max", 3.5)
        self.declare_parameter("tau_v", 0.08)
        self.declare_parameter("tau_omega", 0.08)
        self.declare_parameter("pose_timeout_s", 0.25)
        self.declare_parameter("deadzone_v", 0.0)
        self.declare_parameter("deadzone_omega", 0.0)
        self.declare_parameter("cmd_latency_comp_s", 0.0)

        self._odom_frame = str(self.get_parameter("odom_frame").value)
        cfg = ControllerRuntimeConfig(
            mpc_rate_hz=float(self.get_parameter("mpc_rate_hz").value),
            pub_rate_hz=float(self.get_parameter("pub_rate_hz").value),
            horizon=int(self.get_parameter("horizon").value),
            cbf_horizon=int(self.get_parameter("cbf_horizon").value),
            max_obstacles=int(self.get_parameter("max_obstacles").value),
            omega_o=float(self.get_parameter("omega_o").value),
            cbf_gamma=float(self.get_parameter("cbf_gamma").value),
            safety_margin=float(self.get_parameter("safety_margin").value),
            margin_max=float(self.get_parameter("margin_max").value),
            use_eso=bool(self.get_parameter("use_eso").value),
            use_safety_filter=bool(self.get_parameter("use_safety_filter").value),
            sqp_iters_near_obs=int(self.get_parameter("sqp_iters_near_obs").value),
            trajectory_type=str(self.get_parameter("trajectory_type").value),
            traj_amp_x=float(self.get_parameter("traj_amp_x").value),
            traj_amp_y=float(self.get_parameter("traj_amp_y").value),
            traj_period=float(self.get_parameter("traj_period").value),
            circle_radius=float(self.get_parameter("circle_radius").value),
            circle_speed=float(self.get_parameter("circle_speed").value),
            body_radius=float(self.get_parameter("body_radius").value),
            v_max=float(self.get_parameter("v_max").value),
            v_min=float(self.get_parameter("v_min").value),
            omega_max=float(self.get_parameter("omega_max").value),
            a_max=float(self.get_parameter("a_max").value),
            alpha_max=float(self.get_parameter("alpha_max").value),
            tau_v=float(self.get_parameter("tau_v").value),
            tau_omega=float(self.get_parameter("tau_omega").value),
            pose_timeout_s=float(self.get_parameter("pose_timeout_s").value),
            deadzone_v=float(self.get_parameter("deadzone_v").value),
            deadzone_omega=float(self.get_parameter("deadzone_omega").value),
            cmd_latency_comp_s=float(self.get_parameter("cmd_latency_comp_s").value),
        )
        self._runtime = ControllerRuntime(cfg)
        self._ref_full = self._runtime.sample_full_reference_path(140)

        self._latest_state: np.ndarray | None = None
        self._latest_state_t: float | None = None
        self._latest_obstacles: list = []
        self._actual_trail: list[PoseStamped] = []
        self._trail_ema_xy: np.ndarray | None = None

        self.create_subscription(Odometry, "/eso_cbf/odom_fused", self._on_odom_fused, 10)
        self.create_subscription(Float64MultiArray, "/eso_cbf/obstacles", self._on_obstacles, 10)
        self.create_subscription(Bool, "/eso_cbf/estop", self._on_estop, 10)

        self._pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self._pub_ref_path = self.create_publisher(Path, "/eso_cbf/ref_path", 10)
        self._pub_pred_path = self.create_publisher(Path, "/eso_cbf/pred_path", 10)
        self._pub_actual_path = self.create_publisher(Path, "/eso_cbf/actual_path", 10)
        self._pub_markers = self.create_publisher(MarkerArray, "/eso_cbf/markers", 10)
        self._pub_diag = self.create_publisher(Float64MultiArray, "/eso_cbf/diagnostics", 10)

        self._next_mpc_t: float | None = None
        self._next_pub_t: float | None = None
        self._mpc_dt = cfg.mpc_dt
        self._pub_dt = cfg.pub_dt
        # Fixed-phase 200 Hz poll runs exact 20 Hz MPC right before exact 50 Hz /cmd_vel
        # publish (and before RViz2 marker serialization) with zero period drift.
        self.create_timer(0.005, self._on_master_timer)
        self.get_logger().info(
            f"MPCControllerNode ready (MPC={cfg.mpc_rate_hz:.1f} Hz, watchdog/pub={cfg.pub_rate_hz:.1f} Hz, "
            f"traj={cfg.trajectory_type}, N={cfg.horizon}, latency_comp={cfg.cmd_latency_comp_s*1e3:.0f} ms)"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom_fused(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = _yaw_from_quat(q.x, q.y, q.z, q.w)
        self._latest_state = np.array(
            [
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                yaw,
                msg.twist.twist.linear.x,
                msg.twist.twist.angular.z,
            ],
            dtype=float,
        )
        self._latest_state_t = self._now_sec()

    def _on_obstacles(self, msg: Float64MultiArray) -> None:
        arr = np.asarray(msg.data, dtype=float)
        n_obs = len(arr) // 5
        snaps = []
        for i in range(n_obs):
            base = 5 * i
            snaps.append(
                ObstacleSnapshot(
                    pos=np.array([arr[base], arr[base + 1]], dtype=float),
                    vel=np.array([arr[base + 2], arr[base + 3]], dtype=float),
                    radius=float(arr[base + 4]),
                )
            )
        self._latest_obstacles = snaps

    def _on_estop(self, msg: Bool) -> None:
        if msg.data:
            self._runtime.supervisor.trigger_estop("ros_estop_topic")
            self.get_logger().warn("E-STOP latched via /eso_cbf/estop!")
        else:
            self._runtime.supervisor.clear_estop()
            self.get_logger().info("E-STOP cleared via /eso_cbf/estop.")

    def _on_master_timer(self) -> None:
        t = self._now_sec()
        tick = None
        if self._latest_state is not None:
            if self._next_mpc_t is None:
                self._next_mpc_t = t
            if t >= self._next_mpc_t - 0.001:
                self._next_mpc_t += self._mpc_dt
                if t - self._next_mpc_t > self._mpc_dt:
                    self._next_mpc_t = t + self._mpc_dt
                tick = self._runtime.step_mpc(
                    now=t,
                    state_5d=self._latest_state,
                    state_timestamp=self._latest_state_t,
                    obstacles=self._latest_obstacles,
                )

        if self._next_pub_t is None:
            self._next_pub_t = t
        if t >= self._next_pub_t - 0.001:
            self._next_pub_t += self._pub_dt
            if t - self._next_pub_t > self._pub_dt:
                self._next_pub_t = t + self._pub_dt
            self._publish_cmd_and_diag(t)

        if tick is not None:
            self._publish_rviz(tick)

    def _publish_cmd_and_diag(self, t: float) -> None:
        res = self._runtime.step_publish(now=t, state_timestamp=self._latest_state_t)

        cmd = Twist()
        cmd.linear.x = float(res.u_cmd[0])
        cmd.angular.z = float(res.u_cmd[1])
        self._pub_cmd.publish(cmd)

        if res.watchdog_tripped and self._latest_state is not None:
            self.get_logger().warn(
                f"Watchdog active ({res.reason}, pose_age={res.pose_age_s:.3f} s) -> /cmd_vel=0",
                throttle_duration_sec=1.0,
            )

        tick = self._runtime.last_tick
        diag = Float64MultiArray()
        if tick is not None:
            diag.data = [
                tick.solve_time_ms,
                1.0 if tick.feasible else 0.0,
                -1.0 if tick.min_cbf_h is None else float(tick.min_cbf_h),
                tick.max_slack,
                float(tick.d_hat[0]),
                float(tick.d_hat[1]),
                float(tick.d_hat[2]),
                float(res.pose_age_s if math.isfinite(res.pose_age_s) else -1.0),
                1.0 if (res.watchdog_tripped or res.estop_active) else 0.0,
            ]
        else:
            diag.data = [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0]
        self._pub_diag.publish(diag)

    def _publish_rviz(self, tick) -> None:
        stamp = self.get_clock().now().to_msg()
        frame = self._odom_frame

        # 1) Full reference path
        ref_msg = Path()
        ref_msg.header.stamp = stamp
        ref_msg.header.frame_id = frame
        ref_msg.poses = [_pose_stamped(p[0], p[1], p[2], frame, stamp) for p in self._ref_full]
        self._pub_ref_path.publish(ref_msg)

        # 2) Predicted MPC horizon path
        pred_msg = Path()
        pred_msg.header.stamp = stamp
        pred_msg.header.frame_id = frame
        pred_msg.poses = [_pose_stamped(p[0], p[1], p[2], frame, stamp) for p in tick.pred_traj]
        self._pub_pred_path.publish(pred_msg)

        # 3) Actual robot trail (display-only light EMA smoothing so RViz2 line stays crisp
        #    under noisy ArUco without adding any phase lag to the control loop; capped ~21 s)
        if self._latest_state is not None:
            raw_xy = np.array([self._latest_state[0], self._latest_state[1]], dtype=float)
            if self._trail_ema_xy is None or float(np.linalg.norm(raw_xy - self._trail_ema_xy)) > 0.5:
                self._trail_ema_xy = raw_xy
            else:
                self._trail_ema_xy = 0.55 * raw_xy + 0.45 * self._trail_ema_xy
            self._actual_trail.append(
                _pose_stamped(
                    float(self._trail_ema_xy[0]),
                    float(self._trail_ema_xy[1]),
                    self._latest_state[2],
                    frame,
                    stamp,
                )
            )
            if len(self._actual_trail) > 420:
                self._actual_trail.pop(0)
            act_msg = Path()
            act_msg.header.stamp = stamp
            act_msg.header.frame_id = frame
            act_msg.poses = list(self._actual_trail)
            self._pub_actual_path.publish(act_msg)

        # 4) MarkerArray: robot footprint + safety ring + dynamic obstacles + velocity arrows + HUD
        ma = MarkerArray()
        clear_m = Marker()
        clear_m.header.frame_id = frame
        clear_m.header.stamp = stamp
        clear_m.action = Marker.DELETEALL
        ma.markers.append(clear_m)

        if self._latest_state is not None:
            rx, ry, rth = (
                float(self._latest_state[0]),
                float(self._latest_state[1]),
                float(self._latest_state[2]),
            )
            body_m = Marker()
            body_m.header.frame_id = frame
            body_m.header.stamp = stamp
            body_m.ns = "robot"
            body_m.id = 0
            body_m.type = Marker.CYLINDER
            body_m.action = Marker.ADD
            body_m.pose.position.x = rx
            body_m.pose.position.y = ry
            body_m.pose.position.z = 0.06
            body_m.scale.x = 2.0 * self._runtime.params.body_radius
            body_m.scale.y = 2.0 * self._runtime.params.body_radius
            body_m.scale.z = 0.12
            body_m.color.r, body_m.color.g, body_m.color.b, body_m.color.a = (0.12, 0.56, 0.95, 0.85)
            ma.markers.append(body_m)

            # Robot heading indicator arrow
            head_m = Marker()
            head_m.header.frame_id = frame
            head_m.header.stamp = stamp
            head_m.ns = "robot"
            head_m.id = 2
            head_m.type = Marker.ARROW
            head_m.action = Marker.ADD
            head_m.points = [
                Point(x=rx, y=ry, z=0.14),
                Point(x=rx + 0.24 * math.cos(rth), y=ry + 0.24 * math.sin(rth), z=0.14),
            ]
            head_m.scale.x = 0.03
            head_m.scale.y = 0.06
            head_m.scale.z = 0.06
            head_m.color.r, head_m.color.g, head_m.color.b, head_m.color.a = (1.0, 1.0, 1.0, 0.95)
            ma.markers.append(head_m)

            # Adaptive safety margin halo
            halo_r = self._runtime.params.body_radius + self._runtime.cfg.safety_margin
            halo_m = Marker()
            halo_m.header.frame_id = frame
            halo_m.header.stamp = stamp
            halo_m.ns = "robot"
            halo_m.id = 1
            halo_m.type = Marker.LINE_STRIP
            halo_m.action = Marker.ADD
            halo_m.scale.x = 0.015
            halo_m.color.r, halo_m.color.g, halo_m.color.b, halo_m.color.a = (0.1, 0.85, 0.55, 0.75)
            for k in range(37):
                ang = 2.0 * math.pi * k / 36.0
                halo_m.points.append(Point(x=rx + halo_r * math.cos(ang), y=ry + halo_r * math.sin(ang), z=0.02))
            ma.markers.append(halo_m)

            # HUD telemetry text
            hud = Marker()
            hud.header.frame_id = frame
            hud.header.stamp = stamp
            hud.ns = "hud"
            hud.id = 0
            hud.type = Marker.TEXT_VIEW_FACING
            hud.action = Marker.ADD
            hud.pose.position.x = rx
            hud.pose.position.y = ry
            hud.pose.position.z = 0.46
            hud.scale.z = 0.14
            hud.color.r, hud.color.g, hud.color.b, hud.color.a = (1.0, 1.0, 1.0, 0.98)
            clr_txt = "inf" if tick.min_cbf_h is None else f"{tick.min_cbf_h*100:.1f}cm"
            hud.text = (
                f"OSQP {tick.solve_time_ms:.2f}ms | clr={clr_txt}\n"
                f"d_hat=[{tick.d_hat[0]:+.2f}, {tick.d_hat[1]:+.2f}, dy={tick.d_hat[2]:+.2f}]"
            )
            ma.markers.append(hud)

        for idx, obs in enumerate(self._latest_obstacles):
            om = Marker()
            om.header.frame_id = frame
            om.header.stamp = stamp
            om.ns = "obstacles"
            om.id = idx
            om.type = Marker.CYLINDER
            om.action = Marker.ADD
            om.pose.position.x = float(obs.pos[0])
            om.pose.position.y = float(obs.pos[1])
            om.pose.position.z = 0.15
            om.scale.x = 2.0 * float(obs.radius)
            om.scale.y = 2.0 * float(obs.radius)
            om.scale.z = 0.30
            om.color.r, om.color.g, om.color.b, om.color.a = (0.92, 0.22, 0.22, 0.85)
            ma.markers.append(om)

            speed = float(np.linalg.norm(obs.vel))
            if speed > 0.03:
                arr_m = Marker()
                arr_m.header.frame_id = frame
                arr_m.header.stamp = stamp
                arr_m.ns = "obstacle_vel"
                arr_m.id = idx
                arr_m.type = Marker.ARROW
                arr_m.action = Marker.ADD
                arr_m.points = [
                    Point(x=float(obs.pos[0]), y=float(obs.pos[1]), z=0.22),
                    Point(
                        x=float(obs.pos[0] + 0.8 * obs.vel[0]),
                        y=float(obs.pos[1] + 0.8 * obs.vel[1]),
                        z=0.22,
                    ),
                ]
                arr_m.scale.x = 0.03
                arr_m.scale.y = 0.06
                arr_m.scale.z = 0.08
                arr_m.color.r, arr_m.color.g, arr_m.color.b, arr_m.color.a = (1.0, 0.68, 0.1, 0.9)
                ma.markers.append(arr_m)

        self._pub_markers.publish(ma)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MPCControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
