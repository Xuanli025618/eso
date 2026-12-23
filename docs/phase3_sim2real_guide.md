# Phase 3 工程手册：ROS 2 Jazzy 部署与 T3 实车 Sim2Real 联调指南

本手册面向 Ubuntu 24.04 + ROS 2 Jazzy 环境，覆盖从零编译、一键 RViz2 脏数据压测、俯视 USB 相机四点单应标定，到 T3 实车 + STM32 底盘的 4 步极简安全联调流程。

---

## 1. 架构总览：零代码分叉 + 双速率控制看门狗

Phase 3 严格遵守“**算法逻辑零复制**”原则：`ros2_ws/src/eso_cbf_nmpc_ros2/` 仅负责 ROS 2 通信、传感器融合与硬件安全门控，所有控制与观测数学均通过 `core/repo_bridge.py` 直接导入 Phase 2 冻结的 `controllers/eso_cbf_ltv_mpc_osqp.py`（`ESOCBFLTVMPCController`）与 `controllers/eso_observer.py`（`DiscreteLESO`）。

### 1.1 双速率时钟解耦设计

| 回路 | 频率 / 周期 | 执行模块 | 工程目的 |
|---|---|---|---|
| **EKF 融合与发布** | **50 Hz** (`20 ms`) | `aruco_ekf_node` | 融合 `/odom`、`/imu` 与易掉帧的 30 Hz 俯视 ArUco 位姿（含卡方门限 + 偏航翻转拒止），持续外推平滑 5D 状态与动态障碍速度 |
| **冻结 OSQP-MPC 求解** | **20 Hz** (`50 ms`) | `mpc_controller_node` | 严格保持 Phase 2 冻结标定（`dt=0.05 s`, `N=16` 即 `0.80 s` 预测视野，`cbf_gamma=0.22`，P99 耗时 `< 5 ms`），避免因采样周期漂移导致参数失效 |
| **安全看门狗与 `/cmd_vel` 下发** | **50 Hz** (`20 ms`) | `SafetySupervisor` | 紧贴 `/cmd_vel` 上游执行：20 ms 级急停响应、定位超时（`> 0.25 s`）自动归零、NaN 拦截、速度/加速度限幅与实车死区补偿 |

### 1.2 核心节点与话题拓扑

| 节点 | 订阅话题 | 发布话题 | 作用 |
|---|---|---|---|
| `virtual_robot_sim_node` *(仅仿真)* | `/cmd_vel` | `/odom`, `/imu`, `/sim/aruco_robot_pose`, `/sim/obstacle_poses` | 复用冻结 `rk4_step_perturbed` 与 `S1`–`S4` 场景，可注入打滑、IMU 零偏、掉帧/反光跳变、40 ms 通信延迟与 `tau` 失配 |
| `aruco_ekf_node` | `/odom`, `/imu`, `/cmd_vel`, `/camera/image_raw` *(实车)* 或 `/sim/*` *(仿真)* | `/eso_cbf/odom_fused`, `/eso_cbf/obstacles`, `/tf` (`odom -> base_link`) | 5D 状态 EKF 融合 + 多障碍物恒速 Alpha-Beta 滤波速度跟踪 |
| `mpc_controller_node` | `/eso_cbf/odom_fused`, `/eso_cbf/obstacles`, `/eso_cbf/estop` | `/cmd_vel`, `/eso_cbf/ref_path`, `/eso_cbf/pred_path`, `/eso_cbf/actual_path`, `/eso_cbf/markers`, `/eso_cbf/diagnostics` | 20 Hz 冻结 OSQP 求解 + 50 Hz 安全门控 + RViz2 实时叠加 |

> **`/eso_cbf/diagnostics` (`Float64MultiArray`) 字段顺序（共 9 项）**：  
> `[0] solve_time_ms`、`[1] feasible (1/0)`、`[2] min_cbf_h (m, 无障为 -1)`、`[3] max_slack`、`[4..6] d_hat [d_v, d_omega, d_y]`、`[7] pose_age_s`、`[8] safety_stop_active (1/0)`。

---

## 2. Ubuntu 24.04 + ROS 2 Jazzy 安装与编译

### 2.1 系统依赖安装

假设已按官方教程安装 `ros-jazzy-desktop`，补齐通信中间件、视觉桥接与数值求解依赖：

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-rmw-cyclonedds-cpp \
  ros-jazzy-cv-bridge \
  ros-jazzy-usb-cam \
  ros-jazzy-rviz2 \
  python3-colcon-common-extensions \
  python3-numpy python3-scipy python3-yaml python3-opencv
```

安装 OSQP 求解器（Ubuntu 24.04 系统 Python 需允许 `--break-system-packages`，或使用与 ROS 2 同版本 Python 3.12 的虚拟环境）：

```bash
python3 -m pip install --user --break-system-packages "osqp>=0.6.5"
```

### 2.2 桥接仓库根目录并编译 `ros2_ws`

**方式 A（推荐，可编辑安装冻结核心包）**：

```bash
cd ~/eso-cbf-nmpc-robot
python3 -m pip install --user --break-system-packages -e . --no-build-isolation --no-deps
```

**方式 B（环境变量指定，无需 pip 安装）**：

```bash
export ESO_CBF_REPO_ROOT=~/eso-cbf-nmpc-robot
```

> 使用 `colcon build --symlink-install` 时，`repo_bridge.py` 也会自动向上探测仓库根目录；显式配置方式 A 或方式 B 可避免从任意目录启动时路径失效。

编译 ROS 2 工作空间：

```bash
source /opt/ros/jazzy/setup.bash
cd ~/eso-cbf-nmpc-robot/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

---

## 3. 一键 RViz2 仿真演示与故障注入测试

### 3.1 干净仿真模式（验证基础闭环与 RViz2 显示）

```bash
source /opt/ros/jazzy/setup.bash
source ~/eso-cbf-nmpc-robot/ros2_ws/install/setup.bash
ros2 launch eso_cbf_nmpc_ros2 sim_demo.launch.py noisy_mode:=false scenario_id:=S3_dynamic_crossing
```

RViz2 启动后应看到 `TopDownOrtho` 俯视画面：绿色参考 8 字路径（`/eso_cbf/ref_path`）、青色 0.8 s MPC 预测轨迹带（`/eso_cbf/pred_path`）、蓝色实际轨迹（`/eso_cbf/actual_path`）、机器人本体及绿色安全裕度环、红色动态障碍物与橙色速度箭头，以及悬浮白色 HUD（OSQP 耗时、最紧净距与 LESO 干扰估计 `d_hat`）。

### 3.2 Sim2Real 脏数据压力模式（默认开启）

```bash
ros2 launch eso_cbf_nmpc_ros2 sim_demo.launch.py noisy_mode:=true scenario_id:=S3_dynamic_crossing
```

`noisy_mode:=true` 会同时开启：18% 轮速打滑、`0.03 rad/s` IMU 零偏、12% ArUco 随机丢帧 + 每 10 秒 `0.4 s` 遮挡黑屏、2% 180° 反光跳变、`40 ms` 指令延迟以及 `1.35×` 速度环时间常数失配。可切换场景验证不同工况：
- `scenario_id:=S1_disturbed_tracking`（无障强干扰跟踪）
- `scenario_id:=S2_slip_corridor`（强侧滑狭窄静态走廊）
- `scenario_id:=S3_dynamic_crossing`（多动障横穿）
- `scenario_id:=S4_extreme_stress`（极端复合压力）

### 3.3 实时诊断与 E-Stop 急停测试

另开终端查看 50 Hz 诊断数组与 `/cmd_vel`：

```bash
ros2 topic echo /eso_cbf/diagnostics --once
ros2 topic hz /cmd_vel
```

测试软急停锁存与恢复（下发 `true` 后 `/cmd_vel` 必须在 20 ms 内归零，且 `diagnostics[8]` 变为 `1.0`）：

```bash
# 触发急停锁存
ros2 topic pub --once /eso_cbf/estop std_msgs/msg/Bool "{data: true}"

# 验证 /cmd_vel 已归零
ros2 topic echo /cmd_vel --once

# 确认安全后解除急停
ros2 topic pub --once /eso_cbf/estop std_msgs/msg/Bool "{data: false}"
```

---

## 4. 俯视 USB 相机四点单应性标定

### 4.1 场地与坐标约定
1. 俯视相机刚性固定在测试场地上方（建议 `1280×720 @ 30 fps`，关闭自动对焦与自动曝光以减少运动模糊）。
2. 在地面量出矩形 4 个角点（例如 `4.0 m × 2.4 m`，以场地中心为 `odom` 原点 `(0, 0)`，右手系 `+x` 向右、`+y` 向上）。
3. 截取一张静态画面，按 **[左上, 右上, 右下, 左下]** 顺序读取 4 个角点的像素坐标 `[u, v]`。
4. 打印 `DICT_4X4_50` 标签：机器人顶面贴 **ID 0**（标签顶边朝向车头 `+x_body`；若旋转安装，记录角度差写入 `camera_yaw_offset_rad`），移动障碍物顶面贴 **ID 1–6**。

### 4.2 运行单应标定脚本

调用包内纯 NumPy 归一化 DLT 函数 `compute_planar_homography` 计算单应矩阵并导出 YAML：

```bash
python3 - <<'EOF'
from pathlib import Path
import numpy as np
import yaml
from eso_cbf_nmpc_ros2.core.aruco_geometry import compute_planar_homography

# 替换为实测 4 个地面标定点的像素坐标 [u, v] 与物理世界坐标 [x, y] (单位: m)
pixel_pts = np.array([
    [142.0,  64.0],   # Top-Left
    [1136.0, 58.0],   # Top-Right
    [1144.0, 662.0],  # Bottom-Right
    [138.0,  658.0],  # Bottom-Left
], dtype=float)

world_pts = np.array([
    [-2.0,  1.2],
    [ 2.0,  1.2],
    [ 2.0, -1.2],
    [-2.0, -1.2],
], dtype=float)

H, rms_err = compute_planar_homography(pixel_pts, world_pts)
print(f"Homography RMS error = {rms_err * 1000:.2f} mm")
assert rms_err < 0.015, "RMS 误差超过 15 mm，请检查点序或镜头畸变！"

out = {
    "camera_resolution": [1280, 720],
    "pixel_points": pixel_pts.tolist(),
    "world_points_m": world_pts.tolist(),
    "homography": H.tolist(),
    "rms_error_m": float(rms_err),
}
out_path = Path.home() / "t3_camera_homography.yaml"
out_path.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
print(f"Saved calibrated homography to {out_path}")
EOF
```

**合格标准**：`rms_error_m < 0.015 m`（15 mm），且用第 5 个场地中心检验点投影验证偏差 `< 2 cm`。实车启动时通过 `homography_yaml:=$HOME/t3_camera_homography.yaml` 传入即可。

---

## 5. T3 实车 & STM32 极简 4 步联调清单

首次上电严禁直接落地跑 8 字轨迹，必须按以下 4 步逐项签收（每步异常即刻按遥控急停或发 `/eso_cbf/estop true`）：

### Step 1：架空轮子极性校验与急停/看门狗验证
1. 将 T3 底盘**架空悬空**，仅启动 T3 底层串口/STM32 节点（发布 `/odom`、`/imu`，订阅 `/cmd_vel`）。
2. 手动下发极小正线速度与正角速度，确认方向与 ROS 2 REP-103 右手系一致：
   ```bash
   # 正线速度 -> 双轮向前转，/odom.twist.twist.linear.x > 0
   ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.15}}"
   # 正角速度 -> 左轮后/右轮前（俯视逆时针 CCW），/odom 与 /imu angular.z 均为正
   ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.4}}"
   ```
3. 启动控制栈（`use_rviz:=true`），遮挡机器人顶面 ArUco 并断开 `/odom` 或触发 `/eso_cbf/estop true`，确认超过 `pose_timeout_s`（`0.25 s`）或急停触发后，架空车轮在 **20 ms 内彻底停转**且 STM32 底层自身也有串口超时保护（建议 `< 0.5 s`）。

### Step 2：阶跃响应辨识 `tau_v` / `tau_omega` 与电机死区标定
1. **死区标定（落地空旷区）**：以 `0.01 m/s` 步进增大 `/cmd_vel.linear.x`，记录车辆刚克服静摩擦平稳起步的最小指令值，填入 `t3_real_params.yaml` 的 `deadzone_v`（典型值 `0.02~0.05 m/s`）；同理以 `0.02 rad/s` 步进测定原地启转最小角速度，填入 `deadzone_omega`（典型值 `0.04~0.08 rad/s`）。
2. **一阶时间常数辨识**：地面直线下发 `0.4 m/s` 阶跃指令，录制 `/odom` 线速度曲线，读取响应到达稳态 `63.2%` 所需时间作为 `tau_v`；同理下发 `1.0 rad/s` 原地阶跃测得 `tau_omega`（典型值 `0.06~0.14 s`）。
3. 将测得的 `tau_v`、`tau_omega` **同时同步**写入 `t3_real_params.yaml` 中的 `aruco_ekf_node` 与 `mpc_controller_node` 两段。

### Step 3：IMU 静态零偏标定与 CycloneDDS 单播跨机配置
1. 车辆静止放置 10 秒，统计 `/imu` Z 轴角速度均值并写入 `aruco_ekf_node.imu_gyro_bias_z`：
   ```bash
   python3 -c '
   import rclpy
   from sensor_msgs.msg import Imu
   rclpy.init()
   n = rclpy.create_node("imu_bias_calib")
   vals = []
   n.create_subscription(Imu, "/imu", lambda m: vals.append(m.angular_velocity.z), 10)
   while len(vals) < 300:
       rclpy.spin_once(n, timeout_sec=0.05)
   print(f"imu_gyro_bias_z = {sum(vals)/len(vals):.6f} rad/s (N={len(vals)})")
   n.destroy_node(); rclpy.shutdown()
   '
   ```
2. 修改 `ros2_ws/cyclonedds_jazzy_t3.xml` 中的 `<Peer address="..."/>` 为宿主机 PC 与 T3 实际局域网 IP（必要时将 `<NetworkInterfaceAddress>` 从 `auto` 改为 `wlan0`）。
3. 在 **PC 和 T3 两端**均导出一致环境变量后，用 `ros2 topic hz /odom` 验证跨机频率稳定在 50 Hz 且无断流：
   ```bash
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   export CYCLONEDDS_URI=file://$HOME/eso-cbf-nmpc-robot/ros2_ws/cyclonedds_jazzy_t3.xml
   export ROS_DOMAIN_ID=42
   ```

### Step 4：低速落地渐进联调（圆 -> 8 字 -> 动态避障）
使用保守配置启动实车控制栈（另一终端随时待命 `ros2 topic pub --once /eso_cbf/estop std_msgs/msg/Bool "{data: true}"`）：

```bash
ros2 launch eso_cbf_nmpc_ros2 real_t3.launch.py \
  homography_yaml:=$HOME/t3_camera_homography.yaml \
  use_rviz:=true
```

按以下 3 个子阶段逐步放开工况：
1. **低速圆轨迹（默认 `circle`, `R=1.0 m`, `v=0.35 m/s`）**：确认 RViz2 中实车位姿与实际地板位置重合（误差 `< 2 cm`）、OSQP `solve_time_ms < 5 ms`、轮子无高频抖振，且人为短暂遮挡 ArUco 0.3 s 时 EKF 平滑接管不急跳。
2. **8 字轨迹（修改 `trajectory_type: "figure8"`，`traj_amp_x: 1.5`, `traj_amp_y: 0.9`, `traj_period: 30.0`）**：验证高速换向与曲率极值处 LESO 扰动估计 `d_hat` 收敛；若地面偏滑，观察 `d_hat[2]`（`d_y` 侧滑分量）是否稳定跟踪并自动蟹行纠偏。
3. **动态障碍避障**：先放 1 个贴有 ArUco ID 1 的静态箱子验证绕行净距（`diagnostics[2] > 0.08 m`），再以 `0.2~0.3 m/s` 慢速拖行障碍物横穿轨迹，确认预测轨迹带平滑绕行且全程零碰；确认安全后再逐步将 `v_max` 由 `0.65 m/s` 恢复至 `0.85~1.0 m/s`。
