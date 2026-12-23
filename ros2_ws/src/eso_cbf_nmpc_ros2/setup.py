from glob import glob
import os
from setuptools import find_packages, setup

package_name = "eso_cbf_nmpc_ros2"

setup(
    name=package_name,
    version="0.3.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ESO-CBF-NMPC Maintainer",
    maintainer_email="user@example.com",
    description="ROS 2 Jazzy real-time wrapper for frozen ESO + Robust Soft D-CBF LTV-MPC (OSQP).",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "aruco_ekf_node = eso_cbf_nmpc_ros2.nodes.aruco_ekf_node:main",
            "mpc_controller_node = eso_cbf_nmpc_ros2.nodes.mpc_controller_node:main",
            "virtual_robot_sim_node = eso_cbf_nmpc_ros2.nodes.virtual_robot_sim_node:main",
        ],
    },
)
