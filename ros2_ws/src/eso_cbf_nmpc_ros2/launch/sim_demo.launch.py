"""ROS 2 Jazzy launch file for full virtual-robot + EKF + frozen OSQP MPC + RViz2 demo."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("eso_cbf_nmpc_ros2")
    sim_params_file = os.path.join(pkg_share, "config", "sim_params.yaml")
    rviz_config_file = os.path.join(pkg_share, "config", "eso_cbf_nmpc.rviz")

    noisy_mode_arg = DeclareLaunchArgument(
        "noisy_mode",
        default_value="true",
        description="Enable Sim2Real stress noise (slip, IMU bias, ArUco drop/glitch, 40 ms delay).",
    )
    scenario_id_arg = DeclareLaunchArgument(
        "scenario_id",
        default_value="S3_dynamic_crossing",
        description=(
            "Frozen Phase 2 scenario ID: S1_disturbed_tracking, S2_slip_corridor, "
            "S3_dynamic_crossing, or S4_extreme_stress."
        ),
    )
    use_rviz_arg = DeclareLaunchArgument(
        "use_rviz",
        default_value="true",
        description="Launch RViz2 preloaded with eso_cbf_nmpc.rviz.",
    )

    virtual_sim_node = Node(
        package="eso_cbf_nmpc_ros2",
        executable="virtual_robot_sim_node",
        name="virtual_robot_sim_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            sim_params_file,
            {
                "noisy_mode": ParameterValue(
                    LaunchConfiguration("noisy_mode"), value_type=bool
                ),
                "scenario_id": ParameterValue(
                    LaunchConfiguration("scenario_id"), value_type=str
                ),
            },
        ],
    )

    aruco_ekf_node = Node(
        package="eso_cbf_nmpc_ros2",
        executable="aruco_ekf_node",
        name="aruco_ekf_node",
        output="screen",
        emulate_tty=True,
        parameters=[sim_params_file],
    )

    mpc_controller_node = Node(
        package="eso_cbf_nmpc_ros2",
        executable="mpc_controller_node",
        name="mpc_controller_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            sim_params_file,
            {
                "cmd_latency_comp_s": ParameterValue(
                    PythonExpression(
                        ["0.045 if '", LaunchConfiguration("noisy_mode"), "'.lower() == 'true' else 0.015"]
                    ),
                    value_type=float,
                ),
                "safety_margin": ParameterValue(
                    PythonExpression(
                        ["0.10 if '", LaunchConfiguration("noisy_mode"), "'.lower() == 'true' else 0.085"]
                    ),
                    value_type=float,
                ),
            },
        ],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config_file],
        output="screen",
        condition=IfCondition(LaunchConfiguration("use_rviz")),
    )

    return LaunchDescription(
        [
            noisy_mode_arg,
            scenario_id_arg,
            use_rviz_arg,
            virtual_sim_node,
            aruco_ekf_node,
            mpc_controller_node,
            rviz_node,
        ]
    )
