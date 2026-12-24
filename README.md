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
| 非匹配侧滑 $d_y$ 诱发短视野 CBF 障碍物挟持 | ESO 地速方位停滞检测 + 事件触发 1.6 s 8 拓扑扰动感知主动脱困与安全优先退让层 | `controllers/active_escape.py` |
| ROS 2 多节点异步延迟诱发高带宽振荡 | 零代码分叉双速率架构（20 Hz 冻结 MPC / 50 Hz EKF+看门狗）+ 时间对齐 Smith 预测补偿 | `ros2_ws/src/eso_cbf_nmpc_ros2/` |

---

## 仓库结构

```text
eso-cbf-nmpc-robot/
├── sim_core/                 # 3D/5D 差速动力学、轨迹、公平场景生成器（S1–S4）、MuJoCo 3D 场景
├── controllers/              # 基线（Kanayama PID+APF / LTV-LQR / Pure-NMPC）与核心（LESO / CasADi / OSQP / Active Escape）
├── benchmarks/               # 1,200 次消融、求解器剖析、MuJoCo 验证、审计与主动脱困 50 种子消融出图脚本
├── tests/                    # 29 项自动化 pytest（运动学、LESO、50 种子安全、状态诚实性、主动脱困、ROS 2 脏数据压测）
├── ros2_ws/                  # ROS 2 Jazzy 功能包（纯 Python core/ + 3 个薄节点 + RViz2/launch/CycloneDDS）
├── docs/                     # 数学推导笔记（Phase 1/2）、ROS 2 实车联调手册、工程数值排雷日志（Cases 01–11）
└── outputs/
    ├── phase1_baselines/     # Phase 1 基线对比图
    ├── phase2_frozen/        # 冻结消融 CSV/JSON、求解状态明细、ESO/脱困消融表与 fig01–fig12（300 DPI）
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

- **安全性与细粒度 OSQP 收敛（4 工况 × 50 种子 = 96,000 次控制步，按每控制步最终执行的 SQP 步统计）**：
  - `S1`：常规精度精确收敛（`status=1`）**`100.00%`**（`24,000/24,000`），含放宽容差（`status=1+2`）`100.00%`，`max_iter` 可接受近似解 `0.00%`，应急兜底 **`0` 次**；
  - `S2`：常规精度 **`98.70%`**（`23,689`），含放宽容差 **`99.78%`**（`inacc=258`），`max_iter` 近似解 `0.22%`（`53`），应急兜底 **`0` 次**，碰撞 **`0/50`**（最紧净距 `+7.56 cm`）；
  - `S3`：常规精度 **`96.64%`**（`23,193`），含放宽容差 **`99.47%`**（`inacc=679`），`max_iter` 近似解 `0.53%`（`128`，注：因近障自适应跑 2 步 SQP，按全部内层 QP 调用统计比例约 ~1%），应急兜底 **`0` 次**，碰撞 **`0/50`**（最紧净距 `+0.57 cm`）；
  - `S4`：常规精度 **`96.73%`**（`23,216`），含放宽容差 **`99.44%`**（`inacc=649`），`max_iter` 近似解 `0.56%`（`135`），应急兜底 **`0` 次**，碰撞 **`0/50`**（最紧净距 `+2.68 cm`）。
- **避障后轨迹恢复深度分析（S3 基线，50 种子，详见 `fig11_s3_recovery_and_audit.png`）**：
  - 时间索引 RMSE 均值 `87.7 cm`（`12/50` 超过 `1 m`，极端案例 `Seed 17` 达 `3.24 m`），但**空间跨轨误差（CTE）中位数仅 `22.9 cm`（均值 `29.8 cm`，仅 `Seed 17` 1 组超过 `1 m`）**；按严格顺序通过 8 字 4 个叶瓣顶点的完整循迹率（`WP4/4`）为 `26/50 (52.0%)`；
  - 在避障峰值后重新收敛至 `< 25 cm` 空间路径误差的 **`44/50`** 试验中，恢复时间中位数为 **`0.93 s`**（其余 6 组峰值出现在最后 `< 1 s`）；对 `Seed 17` 的单帧剖析揭示了短视野（`0.8 s` MPC / `0.6 s` D-CBF）下的**非匹配横向侧滑共振挟持**机理（详见 `docs/debugging_journal.md` Case 10）。

### 3. ESO 引导事件触发主动脱困与多拓扑选择（破除侧滑共振挟持）
针对上述 `S3` 侧滑共振挟持问题，在冻结 OSQP 控制栈上新增可选上层模块 `controllers/active_escape.py`（默认 `escape_mode="none"` 与冻结 Phase 2 基线位级一致；底层全部软 D-CBF 与 30 动作非线性安全滤波器 100% 保持开启，并内置 `< 5.5 cm` 安全优先退让与多障夹击守卫）。数据来源：`outputs/phase2_frozen/tables/escape_ablation_s3.csv`、`escape_cross_scenario_50seeds.csv` 与 `fig12_eso_active_escape_ablation.png`：

| S3 50 种子消融组 | 碰撞率 | 时间 RMSE（cm） | 空间 CTE 均值（cm） | 平均挟持时长 / `≥2 s` 局数 | 顺序 4 航点完成率 | 精确收敛（`status=1`）/ 兜底 | 独立单核 Mean / P99（ms） |
|---|---|---|---|---|---|---|---|
| `A: Baseline (none)` | `0/50` | `87.7` | `29.8` | `2.02 s` / `18` | `26/50 (52%)` | `96.64%` / `0` | `2.10` / `4.62` |
| `B: Fixed Tangent` | `0/50` | `81.4` | `27.6` | `1.64 s` / `18` | `29/50 (58%)` | `95.93%` / `0` | `2.16` / `4.89` |
| `C: ESO Adaptive` | `0/50` | `79.8` | `27.4` | `1.58 s` / `15` | `23/50 (46%)` | `96.62%` / `0` | `2.14` / `4.73` |
| **`D: ESO Multi-Topo`** | **`0/50`** | **`78.8`（↓ 10.2%）** | **`26.5`（↓ 11.1%）** | **`1.50 s`（↓ 25.7%）/ `13`（↓ 28%）** | **`29/50 (58%)`** | **`96.62%` / `0`** | **`2.10` / `4.87`** |

- **典型挟持算例 `S3 Seed 17`**：挟持时长由 `10.4 s` 压降至 **`1.7 s`**，时间 RMSE 由 `323.6 cm` 降至 **`90.8 cm`（↓ 72%）**，顺序航点完成从 `1/4` 恢复至 **`4/4`**（最紧净距 `+11.7 cm`，零碰撞）；
- **全工况跨场景回归（`S1–S4 × 50 种子 = 200 局`，`A vs D`）**：全部 **`0/200` 碰撞、0 兜底**；`S1` 与静态窄廊 `S2` 触发率严格为 **`0.0%`（零回归）**；`S4` 在保持最紧净距 `+2.68 cm` 不变的同时，挟持时长降 `16.6%`（`1.63 → 1.36 s`）、空间 CTE 改善（`26.2 → 25.8 cm`）、顺序 4 航点完成率提升 **`+10 pp`（`16/50 → 21/50`）**（注：主动大绕行带来少量相位滞后，使 `S4` 时间索引 RMSE 从 `90.4` 微升至 `95.9 cm`）。

### 4. 求解耗时（严格按测试工况分列）
- **2,000 步独立单核连续压测**（`solver_profile_summary.csv`，`N=16, M=6`）：OSQP 基线均值 **`1.80 ms`**、中位 `1.73 ms`、P95 `3.71 ms`、P99 **`4.68 ms`**（**`213.7 Hz`**，相对 `Pure-NMPC` 均值加速 **`8.76×`**、P99 加速 **`11.16×`**）；开启 `D: ESO Multi-Topo` 在 S3 独立单核 2,000 步压测下均值 `2.10 ms` / P99 **`4.87 ms`**（相对同条件下基线 `2.10 / 4.62 ms` 仅增 `+0.25 ms`）；
- **蒙特卡洛 50 种子场景 P99**：`S1` `0.98 ms`、`S2` `4.27 ms`、`S3` `5.00 ms`、`S4` `8.23 ms`；
- **Ubuntu 24.04 + ROS 2 Jazzy 多节点实时闭环**（`ros2_8scenarios_summary.csv`，`S1–S4 × Clean/Noisy`）：`/cmd_vel` 稳定 **`50.1–50.3 Hz`**，OSQP 均值 `1.5–5.3 ms`、P99 `2.9–13.9 ms`；**6 组含障碍场景中 5 组保持严格正净距（`+3.7` 至 `+11.0 cm`；S1 无障碍）**，仅 `S3 Noisy` 在 `0.4 s` 相机遮挡与 `15 mm` 观测噪点叠加下出现 `-1.9 cm` 估计净距边界微侵（对应 8 段录屏见 `outputs/video/`）。

### 5. MuJoCo 3D 湿滑物理引擎跨模型闭环（`phase2_mujoco_results.json`）
湿滑地面 $\mu=0.24$ + `4.5 N` 侧推 + `+1.5 kg` 负载 + 双动态障碍物：
- **Circle**：`LTV-LQR` 与 `Pure-NMPC` 均碰撞；`ESO-CBF-LTV-MPC (OSQP)` 零碰撞（净距 `+7.72 cm`、侧滑窗 RMSE **`0.13 cm`**、P99 `3.89 ms`、侧滑估计相关性 **`r = 0.9815`**）；
- **Figure-8**：`LTV-LQR` 碰撞；`ESO-CBF-LTV-MPC (OSQP)` 零碰撞（净距 `+11.07 cm`、侧滑窗 RMSE **`0.66 cm`**、P99 **`2.94 ms`**、`r = 0.9579`），全面优于 `Pure-NMPC`（`+3.98 cm`, P99 `38.72 ms`）。

---

## 快速复现

### Windows / Linux Python 离线基准与单元测试
```bash
# 1. 安装依赖（Python 3.11+）
pip install -e .

# 2. 运行全部 29 项自动化测试（零 Warning）
pytest -v

# 3. 复现 Phase 2 消融、实时性压测、MuJoCo 闭环、补充审计与主动脱困 50 种子消融
python benchmarks/profile_solver.py
python benchmarks/run_phase2_mujoco.py
python benchmarks/run_ablation.py --trials 50 --workers 4
python benchmarks/run_phase2_audit_extras.py --trials 50
python benchmarks/run_escape_ablation.py --trials 50 --workers 4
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
2. **多障汇聚强压力下的相位时间误差与局部规划协同**：`controllers/active_escape.py` 已显著缓解单动障横向侧滑共振挟持，但在 `S4` 四动障高压汇聚下仍会优先让渡相位精度换取零碰撞与完整循迹，后续可进一步结合全局时间重参数化（Time-Scaling / Path-Following MPC）协同优化。
3. **感知与环境泛化**：当前实车方案面向俯视 ArUco 标定场地，后续可扩展至机载 2D 激光雷达 SLAM + 局部遮挡感知 CBF。
