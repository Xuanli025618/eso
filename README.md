# Real-Time ESO + Robust Soft D-CBF LTV-MPC for Differential-Drive Mobile Robots

*复杂干扰下移动机器人轨迹跟踪与动态避障的实时预测控制设计与实现*

本仓库实现了一套面向室内差速移动机器人的**离散扩张状态观测器（LESO）+ 鲁棒软离散控制障碍函数（Soft D-CBF）+ 零重建稀疏 OSQP 实时线性时变模型预测控制（LTV-MPC）**闭环控制系统，并完成 1,200 次蒙特卡洛消融、MuJoCo 3D 湿滑物理引擎验证与 **Ubuntu 24.04 + ROS 2 Jazzy** 多节点实时闭环部署。

---

## 核心技术主线

| 实际工程问题 | 采用方案 | 核心代码 |
|---|---|---|
| 底层速度环滞后与外力/负载扰动 | 精确 ZOH 模型辅助当前步滤波离散 LESO（全带宽特征值 $\{a\beta,\beta\}\subset(0,1)$） | `controllers/eso_observer.py` |
| 非完整约束下的非匹配横向侧滑 $d_y$ | 2D 中点法向投影解耦 + 直角三角形蟹行平衡角 Offset-Free 目标修正 | `controllers/eso_observer.py` |
| 硬避障约束遇突发干扰递归不可行 | 初始精确非线性锚定全局 Cauchy-Schwarz 软 D-CBF（独立 $L_1/L_2$ 松弛）+ 自适应裕度 | `controllers/eso_cbf_ltv_mpc_osqp.py` |
| 通用非线性求解器（IPOPT）尾延迟过高 | 恒定 Hessian + 固定 CSC 拓扑零重建原地更新 + 双热启动稀疏 OSQP（`189` 变量 / `293` 约束） | `controllers/eso_cbf_ltv_mpc_osqp.py` |
| 线性化曲率残差诱发高速斜穿擦碰 | 亚毫秒级 12 步 / 30 动作向量化精确非线性 CBF 安全滤波器 | `controllers/eso_cbf_ltv_mpc_osqp.py` |
| ROS 2 多节点异步延迟诱发高带宽振荡 | 零代码分叉双速率架构（20 Hz 冻结 MPC / 50 Hz EKF+看门狗）+ 时间对齐 Smith 预测补偿 | `ros2_ws/src/eso_cbf_nmpc_ros2/` |

---

## 仓库结构

```text
eso-cbf-nmpc-robot/
├── sim_core/                 # 3D/5D 差速动力学、轨迹、公平场景生成器（S1–S4）、MuJoCo 3D 场景
├── controllers/              # 基线（Kanayama PID+APF / LTV-LQR / Pure-NMPC）与核心（LESO / CasADi / OSQP）
├── benchmarks/               # 1,200 次消融、求解器剖析、MuJoCo 验证、S3 恢复/状态审计与 IEEE 出图脚本
├── tests/                    # 24 项自动化 pytest（运动学、LESO、50 种子安全、状态诚实性、ROS 2 脏数据压测）
├── ros2_ws/                  # ROS 2 Jazzy 功能包（纯 Python core/ + 3 个薄节点 + RViz2/launch/CycloneDDS）
├── docs/                     # 数学推导笔记（Phase 1/2）、ROS 2 实车联调手册、工程数值排雷日志（Cases 01–10）
└── outputs/
    ├── phase1_baselines/     # Phase 1 基线对比图
    ├── phase2_frozen/        # 冻结消融 CSV/JSON、求解状态明细、ESO 对照、S3 恢复表与 fig01–fig11（300 DPI）
    ├── phase3_ros2_ubuntu/   # Ubuntu 24.04 + ROS 2 Jazzy 8 组实时闭环汇总 CSV 与 4 张诊断/对比图
    └── video/                # 8 段 Ubuntu 24.04 RViz2 动态避障实况录屏（S1–S4 × clean/noisy MP4）
```

---

## 核心实测结果（全部可由仓库脚本独立复现）

### 1. 同求解器受控 ESO 消融（S1 复合干扰，同一 OSQP 控制器，50 种子）
数据来源：`outputs/phase2_frozen/tables/eso_same_solver_ablation.csv`

| 配置 | 稳态 RMSE（cm） | 控制指令总变差 `TV(u)` | 胜出种子数 |
|---|---|---|---|
| `OSQP LTV-MPC (use_eso=False)` | `17.95 ± 3.33` | `0.01838` | `0 / 50` |
| **`OSQP LTV-MPC (use_eso=True)`** | **`3.48 ± 0.73`（↓ 80.6%）** | `0.04453`（+142.2%） | **`50 / 50`** |

### 2. 6 算法 × 4 工况 × 50 种子蒙特卡洛消融与细粒度求解状态审计
数据来源：`outputs/phase2_frozen/tables/ablation_summary.csv`、`solver_status_breakdown.csv`、`s3_recovery_metrics.csv`

- **安全性与细粒度 OSQP 收敛（4 工况 × 50 种子 = 96,000 次控制求解）**：
  - `S1`：严格收敛 **`100.00%`**（exact `24,000`），`max_iter` 可接受近似解 `0.00%`，应急兜底 **`0` 次**；
  - `S2`：严格收敛 **`99.78%`**，`max_iter` 近似解 `0.22%`，应急兜底 **`0` 次**，碰撞 **`0/50`**（最紧净距 `+7.56 cm`）；
  - `S3`：严格收敛 **`99.47%`**，`max_iter` 近似解 `0.53%`，应急兜底 **`0` 次**，碰撞 **`0/50`**（最紧净距 `+0.57 cm`）；
  - `S4`：严格收敛 **`99.44%`**，`max_iter` 近似解 `0.56%`，应急兜底 **`0` 次**，碰撞 **`0/50`**（最紧净距 `+2.68 cm`）。
- **避障后轨迹恢复深度分析（S3，50 种子，详见 `fig11_s3_recovery_and_audit.png`）**：
  - 时间索引 RMSE 均值 `87.7 cm`（`12/50` 超过 `1 m`，极端案例 `Seed 17` 达 `3.24 m`），但**空间跨轨误差（CTE）中位数仅 `22.9 cm`（均值 `29.8 cm`，仅 `Seed 17` 1 组超过 `1 m`）**；
  - `44/50` 试验在避障峰值后重新收敛至 `< 25 cm` 空间路径误差（恢复时间中位数 **`0.93 s`**）；对 `Seed 17` 的单帧剖析揭示了短视野局部 CBF 的**障碍物挟持（Obstacle Herding）现象**（详见 `docs/debugging_journal.md` Case 10），摆脱挟持后最终恢复至 `2.7 cm` CTE。

### 3. 求解耗时（严格按测试工况分列）
- **2,000 步独立单核连续压测**（`solver_profile_summary.csv`，`N=16, M=6`）：OSQP 均值 **`1.80 ms`**、中位 `1.73 ms`、P95 `3.71 ms`、P99 **`4.68 ms`**（**`213.7 Hz`**，相对 `Pure-NMPC` 均值加速 **`8.76×`**、P99 加速 **`11.16×`**）；
- **蒙特卡洛 50 种子场景 P99**：`S1` `0.98 ms`、`S2` `4.27 ms`、`S3` `5.00 ms`、`S4` `8.23 ms`；
- **Ubuntu 24.04 + ROS 2 Jazzy 多节点实时闭环**（`ros2_8scenarios_summary.csv`，`S1–S4 × Clean/Noisy`）：`/cmd_vel` 稳定 **`50.1–50.3 Hz`**，OSQP 均值 `1.5–5.3 ms`、P99 `2.9–13.9 ms`；7/8 组保持严格正净距（`+3.7` 至 `+11.0 cm`），`S3 Noisy` 在 `0.4 s` 相机遮挡与 `15 mm` 观测噪点叠加下出现 `-1.9 cm` 估计净距边界微侵（对应 8 段录屏见 `outputs/video/`）。

### 4. MuJoCo 3D 湿滑物理引擎跨模型闭环（`phase2_mujoco_results.json`）
湿滑地面 $\mu=0.24$ + `4.5 N` 侧推 + `+1.5 kg` 负载 + 双动态障碍物：
- **Circle**：`LTV-LQR` 与 `Pure-NMPC` 均碰撞；`ESO-CBF-LTV-MPC (OSQP)` 零碰撞（净距 `+7.72 cm`、侧滑窗 RMSE **`0.13 cm`**、P99 `3.89 ms`、侧滑估计相关性 **`r = 0.9815`**）；
- **Figure-8**：`LTV-LQR` 碰撞；`ESO-CBF-LTV-MPC (OSQP)` 零碰撞（净距 `+11.07 cm`、侧滑窗 RMSE **`0.66 cm`**、P99 **`2.94 ms`**、`r = 0.9579`），全面优于 `Pure-NMPC`（`+3.98 cm`, P99 `38.72 ms`）。

---

## 快速复现

### Windows / Linux Python 离线基准与单元测试
```bash
# 1. 安装依赖（Python 3.11+）
pip install -e .

# 2. 运行全部 24 项自动化测试（零 Warning）
pytest -v

# 3. 复现 Phase 2 消融、实时性压测、MuJoCo 闭环与补充审计（状态明细 / ESO 对照 / S3 恢复）
python benchmarks/profile_solver.py
python benchmarks/run_phase2_mujoco.py
python benchmarks/run_ablation.py --trials 50 --workers 4
python benchmarks/run_phase2_audit_extras.py --trials 50
python benchmarks/plot_ieee_figures.py --skip-gif
```

### Ubuntu 24.04 + ROS 2 Jazzy 多节点实时仿真
详细依赖安装、四点单应标定与 T3 实车联调清单见 [docs/phase3_sim2real_guide.md](docs/phase3_sim2real_guide.md)：
```bash
export ESO_CBF_REPO_ROOT=~/eso-cbf-nmpc-robot
source /opt/ros/jazzy/setup.bash
cd ~/eso-cbf-nmpc-robot/ros2_ws
colcon build --symlink-install
source install/setup.bash

# 启动带噪声/打滑/遮挡/40 ms 延迟的 RViz2 动态避障仿真
ros2 launch eso_cbf_nmpc_ros2 sim_demo.launch.py noisy_mode:=true scenario_id:=S3_dynamic_crossing
```

---

## 当前局限与后续方向
1. **实车硬件验证**：目前软件全链路与 MuJoCo 3D 物理引擎、Ubuntu ROS 2 多节点闭环均已完成，实体 T3 差速小车与俯视 USB 相机场地实验待硬件具备后按 `docs/phase3_sim2real_guide.md` 开展。
2. **局部避障挟持问题**：短视野（`0.8 s`）局部 D-CBF 在障碍速度与退让方向共线时可能引发临时挟持（如 `S3 Seed 17`），后续可结合上层拓扑/同伦绕行规划器或非对称速度场破局。
3. **感知与环境泛化**：当前实车方案面向俯视 ArUco 标定场地，后续可扩展至机载 2D 激光雷达 SLAM + 局部遮挡感知 CBF。
