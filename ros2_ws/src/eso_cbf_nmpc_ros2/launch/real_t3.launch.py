"""ROS 2 Jazzy launch file for physical T3 robot + overhead USB ArUco camera commissioning."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("eso_cbf_nmpc_ros2")
    default_params_file = os.path.join(pkg_share, "config", "t3_real_params.yaml")
    default_homography_file = os.path.join(
        pkg_share, "config", "camera_homography_sample.yaml"
    )
    rviz_config_file = os.path.join(pkg_share, "config", "eso_cbf_nmpc.rviz")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params_file,
        description="Path to real-robot ROS 2 parameter YAML (default: t3_real_params.yaml).",
    )
    homography_yaml_arg = DeclareLaunchArgument(
        "homography_yaml",
        default_value=default_homography_file,
        description="Path to calibrated 4-point floor homography YAML.",
    )
    use_rviz_arg = DeclareLaunchArgument(
        "use_rviz",
        default_value="true",
        description="Launch RViz2 preloaded with eso_cbf_nmpc.rviz.",
    )

    aruco_ekf_node = Node(
        package="eso_cbf_nmpc_ros2",
        executable="aruco_ekf_node",
        name="aruco_ekf_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "homography_yaml": ParameterValue(
                    LaunchConfiguration("homography_yaml"), value_type=str
                ),
            },
        ],
    )

    mpc_controller_node = Node(
        package="eso_cbf_nmpc_ros2",
        executable="mpc_controller_node",
        name="mpc_controller_node",
        output="screen",
        emulate_tty=True,
        parameters=[LaunchConfiguration("params_file")],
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
            params_file_arg,
            homography_yaml_arg,
            use_rviz_arg,
            aruco_ekf_node,
            mpc_controller_node,
            rviz_node,
        ]
    )
