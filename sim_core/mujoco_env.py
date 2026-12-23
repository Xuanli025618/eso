"""MuJoCo high-fidelity physics wrapper for the T3 differential-drive robot.

Supports dynamic runtime injection of:
- External world-frame pushing forces and yaw torques (simulating lateral kick / drag)
- Runtime floor friction reduction (simulating wet tile / plastic mat wheel slip)
- Runtime added payload mass on the chassis
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import mujoco

from sim_core.robot_model import RobotParams, clip_control, wrap_angle


class MuJoCoDiffDriveEnv:
    """Physics-based differential-drive simulator built on MuJoCo."""

    def __init__(self, dt: float = 0.05, params: RobotParams | None = None) -> None:
        self.dt = float(dt)
        self.params = params or RobotParams()

        xml_path = Path(__file__).parent / "assets" / "diff_drive_robot.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))
        self.chassis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.left_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_wheel_vel")
        self.right_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_wheel_vel")

        self._nominal_mass = float(self.model.body_mass[self.chassis_id])
        self._nominal_floor_friction = self.model.geom_friction[self.floor_geom_id].copy()

    def reset(self, x0: float = 0.0, y0: float = 0.0, theta0: float = 0.0) -> np.ndarray:
        """Reset robot pose and velocities cleanly on the floor."""
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.chassis_id] = self._nominal_mass
        self.model.geom_friction[self.floor_geom_id] = self._nominal_floor_friction

        # Freejoint qpos: [x, y, z, qw, qx, qy, qz]
        self.data.qpos[0] = float(x0)
        self.data.qpos[1] = float(y0)
        self.data.qpos[2] = 0.055
        self.data.qpos[3] = float(np.cos(0.5 * theta0))
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = float(np.sin(0.5 * theta0))
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """Return true 5-state vector [px, py, theta, v_body, omega_body]."""
        px = float(self.data.qpos[0])
        py = float(self.data.qpos[1])
        qw, qx, qy, qz = self.data.qpos[3:7]
        theta = float(wrap_angle(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))))

        vx_world = float(self.data.qvel[0])
        vy_world = float(self.data.qvel[1])
        omega_z = float(self.data.qvel[5])
        v_body = vx_world * np.cos(theta) + vy_world * np.sin(theta)
        return np.array([px, py, theta, v_body, omega_z], dtype=float)

    def get_lateral_slip_velocity(self) -> float:
        """Return actual body-frame lateral slip velocity v_y [m/s] (0 under ideal no-slip)."""
        theta = self.get_state()[2]
        vx_world = float(self.data.qvel[0])
        vy_world = float(self.data.qvel[1])
        return float(-vx_world * np.sin(theta) + vy_world * np.cos(theta))

    def step(
        self,
        u_cmd: np.ndarray,
        ext_force_world: np.ndarray | None = None,
        ext_torque_z: float = 0.0,
        floor_friction: float | None = None,
        added_payload_kg: float = 0.0,
    ) -> np.ndarray:
        """Advance physics by one control period dt under [v_cmd, omega_cmd]."""
        v_cmd, omega_cmd = clip_control(np.asarray(u_cmd, dtype=float), self.params)
        half_l = 0.5 * self.params.track_width
        r = self.params.wheel_radius

        w_left = (v_cmd - omega_cmd * half_l) / r
        w_right = (v_cmd + omega_cmd * half_l) / r

        self.data.ctrl[self.left_act_id] = w_left
        self.data.ctrl[self.right_act_id] = w_right

        # Apply runtime physical parameter changes (payload & floor friction)
        self.model.body_mass[self.chassis_id] = self._nominal_mass + float(added_payload_kg)
        if floor_friction is not None:
            self.model.geom_friction[self.floor_geom_id, 0] = float(floor_friction)
        else:
            self.model.geom_friction[self.floor_geom_id] = self._nominal_floor_friction

        # Apply optional external 6D wrench [fx, fy, fz, tx, ty, tz] in world frame
        self.data.xfrc_applied[self.chassis_id] = 0.0
        if ext_force_world is not None:
            self.data.xfrc_applied[self.chassis_id, 0] = float(ext_force_world[0])
            self.data.xfrc_applied[self.chassis_id, 1] = float(ext_force_world[1])
        self.data.xfrc_applied[self.chassis_id, 5] = float(ext_torque_z)

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        return self.get_state()
