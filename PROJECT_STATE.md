# PROJECT_STATE — 项目状态与跨对话交接本

> **最后更新**：2026-12-24（Phase 1–4 全面收官：含 Ubuntu 24.04 + ROS 2 Jazzy 8 组实机录屏、Case 09 排雷及全套复试/毕设资料同步）  
> **目标**：《复杂干扰下移动机器人轨迹跟踪与动态避障的实时预测控制设计与实现》（2028 控制工程考研复试 STAR 核心项目 + 本科毕业设计）  
> **硬件路线**：T3 集成开源 ROS 2 差速小车（2200–3200 元）+ 俯视 USB 相机 ArUco 真值追踪；实车阶段切 Ubuntu 24.04 双系统 + ROS 2 Jazzy + `rmw_cyclonedds_cpp`。

---

## 1. 阶段总览与 Git 里程碑

| 阶段 | 状态 | Git 锚点 | 核心交付 |
|---|---|---|---|
| **Phase 1** | 已完成 | `a57f8db` | 差速 3D/5D 模型、8 字/圆轨迹、MuJoCo 3D 场景、PID/LTV-LQR/Pure-NMPC 基线、`docs/phase1_math_notes.md` |
| **Phase 2** | **已冻结** | `v0.2-phase2-frozen` | 离散 LESO（匹配+非匹配侧滑）+ 初始锚定软 D-CBF + 稀疏 OSQP 实时求解（P99 < 5 ms）+ 双层非线性安全滤波 + 1200 次蒙特卡洛消融 + 2000 步压测 + MuJoCo 3D 闭环 + 10 张 IEEE 图 + 已核查 `docs/phase2_math_notes.md` |
| **Phase 3** | **Ubuntu 24.04 + ROS 2 Jazzy 实机验证与录屏完成**（待 T3 实体小车实测） | `8de8845` | `ros2_ws/src/eso_cbf_nmpc_ros2/`（纯 Python `core/` + 3 个 ROS 2 Jazzy 薄节点 + Smith 延迟补偿 + RViz2/launch/YAML + CycloneDDS 配置 + `docs/phase3_sim2real_guide.md` + 6 项脏数据单测 + 8 组 RViz2 实况录屏 `outputs/video/`） |
| **Phase 4** | **已收官**（经只读代理核对通过） | `v0.4-phase4-complete` | `docs/star_interview_kit.md`、`docs/professor_qa_30.md`、`docs/thesis_outline.md`、`docs/debugging_journal.md` + 10 张本地矢量 PDF 论文图（`outputs/phase2_frozen/figures/fig01..fig10.pdf`） |

---

## 2. Phase 2 冻结架构与核心参数（禁止未经确认随意修改）

- **离散 LESO**（`controllers/eso_observer.py`）：
  - 精确 ZOH 速度通道 `a = exp(-dt/tau), b = 1 - a, g = tau*(1 - a)`；
  - 统一现时滤波增益 `l_1 = 1 - beta^2`, `l_2 = (1 - beta)*(1 - a*beta)/g`, `beta = exp(-omega_o*dt)`，默认带宽 `omega_o = 16.0 rad/s`（Pareto 拐点）；
  - 2D 中点法向投影提取非匹配侧滑 `d_y`，配合直角三角形蟹行平衡角 `dtheta_crab = -arcsin(clip(d_y/v_eff, -sin(0.55), sin(0.55)))`；
  - 快起慢落自适应安全裕度 `delta_margin(e_d) in [0.08, 0.14] m`（死区 `0.40`）。
- **实时稀疏 OSQP 控制器**（`controllers/eso_cbf_ltv_mpc_osqp.py`）：
  - 冻结尺寸：`N = 16`, `N_cbf = 12`, `M = 6`（`n_z = 189`, `n_con = 293`）；
  - 权重：`q_diag = (6.0, 6.0, 0.9, 0.15, 0.08)`, `q_term_scale = 2.2`, `r_diag = (0.06, 0.045)`, `r_delta_diag = (0.22, 0.15)`；
  - D-CBF 与松弛：`cbf_gamma = 0.22`, 独立松弛 `s_{j,k}` 配 `slack_w1 = 800.0`, `slack_w2 = 1500.0`；
  - 关键机制：初始非线性锚定全局 Cauchy-Schwarz D-CBF + 弯曲绕行初值展开 + 障碍邻近自适应 1/2 次 SQP + 第二层向量化精确非线性 12 步 / 30 动作 CBF 安全滤波器（`use_safety_filter = True`，滤波后回写 `_warm_u[0]`）。
- **公平场景库**（`sim_core/scenarios.py`）：
  - 4 个标准工况：`S1_disturbed_tracking`、`S2_slip_corridor`、`S3_dynamic_crossing`、`S4_extreme_stress`；
  - 确定性构造约束：开局 `[0, 2.5] s` 距机器人 `> 1.0 m`、障碍物两两间距 `> 0.55 m`；全部控制器共享 `seed = 0..49`，**0 个种子被事后剔除**。

---

## 3. 已验证冻结基准指标（数据来源：`outputs/phase2_frozen/tables/`）

### 3.1 自动化测试
- `.venv\Scripts\python.exe -m pytest -v`：**23/23 PASSED**，零 Warning（含 9 项 Phase 1 测试 + 5 项 ESO 测试 + 3 项 CBF/OSQP 与 50 种子 S3 零碰撞测试 + **6 项 Phase 3 ROS 2 核心逻辑与脏数据故障注入 Sim2Real 闭环压测**）。

### 3.2 蒙特卡洛 6 算法 × 4 工况 × 50 种子（1,200 次闭环，`ablation_summary.csv`）
- **S1 复合干扰跟踪**：`Pure-NMPC` SS-RMSE `18.95 cm` vs **`ESO-CBF-MPC (OSQP)` `3.48 ± 0.73 cm`（下降 81.6%）**，P99 `0.98 ms`。
- **S2 强滑移狭窄走廊**：`Pure-NMPC` 碰撞 `100%` / 可行率 `45.7%`；`ESO-NMPC` 碰撞 `24%` / 可行率 `84.4%`；`No Filter` 碰撞 `0%` / `59.17 cm`；**`OSQP` 碰撞 `0.0%` / `55.73 cm` / 可行率 `100%` / 最紧净距 `+7.6 cm`**。
- **S3 动态障碍横穿**：`Pure-NMPC` 碰撞 `66%` / 可行率 `78.2%`；`ESO-NMPC` 碰撞 `74%` / 可行率 `74.7%`；`No Filter` 碰撞 `20%`；**`OSQP` 碰撞 `0.0% (50/50)` / 可行率 `100%` / 均值净距 `+8.7 cm` / 最紧净距 `+0.6 cm`**。
- **S4 极端复合压力**：`Pure-NMPC` 碰撞 `98%` / 可行率 `54.7%`；`ESO-NMPC` 碰撞 `92%` / 可行率 `73.6%`；`No Filter` 碰撞 `2%`；**`OSQP` 碰撞 `0.0% (50/50)` / 可行率 `100%` / 均值净距 `+9.9 cm` / 最紧净距 `+2.7 cm`**。

### 3.3 2000 步单核连续求解耗时（`solver_profile_summary.csv`，`N=16, M=6`）
| 求解器 | Mean | Median | P95 | P99 | Max | 可行率 | 相对加速 |
|---|---|---|---|---|---|---|---|
| `Pure-NMPC (CasADi/IPOPT, hard)` | 15.78 ms | 4.98 ms | 47.71 ms | 52.23 ms | 62.94 ms | 68.7% | 1.0× |
| `ESO-CBF-NMPC (CasADi/IPOPT, soft)` | 9.54 ms | 9.58 ms | 12.46 ms | 14.40 ms | 31.70 ms | 100.0% | 1.66× |
| **`ESO-CBF-LTV-MPC (OSQP, soft)`** | **1.80 ms** | **1.73 ms** | **3.71 ms** | **4.68 ms** | **6.40 ms** | **100.0%** | **8.76× 均值 / 11.2× P99（213.7 Hz）** |

### 3.4 ESO 带宽 Pareto 拐点（`eso_bandwidth_pareto.csv`）
- `omega_o = 16.0 rad/s`：SS-RMSE `3.41 cm`，控制总变差 `TV(u) = 0.0458`；继续升到 `32.0` 时 RMSE 几乎不变（`3.35 cm`）但控制抖动暴涨至 `0.0762`。

### 3.5 MuJoCo 3D 物理闭环（`phase2_mujoco_results.json`，湿滑 `mu=0.24` + `4.5 N` 侧推 + `+1.5 kg` 负载 + 双动障）
- **Circle**：`OSQP` 侧滑窗 RMSE **`0.13 cm`**（10× 优于 `Pure-NMPC 1.31 cm` 与 `LTV-LQR 1.29 cm`），最紧净距 `+7.7 cm`（无碰、可行率 100%、P99 `3.89 ms`），LESO 侧滑估计相关系数 `r = 0.9815`；而 `Pure-NMPC` 与 `LTV-LQR` 均碰撞。
- **Figure-8**：`OSQP` SS-RMSE `52.59 cm`、侧滑窗 RMSE `0.66 cm`、最紧净距 `+11.1 cm`（无碰、可行率 100%、P99 `2.94 ms`、`r = 0.9579`），全面优于 `Pure-NMPC`（`60.45 cm`, `+4.0 cm`, 可行率 98.1%, P99 `38.72 ms`）与 `LTV-LQR`（碰撞）。

---

## 4. `outputs/` 标准化目录结构

```text
outputs/
├── phase1_baselines/
│   ├── figures/        # phase1_baseline_comparison.png
│   └── animations/     # phase1_tracking.gif (本地保留，Git 忽略)
└── phase2_frozen/
    ├── tables/         # ablation_summary.csv, ablation_trials.csv, eso_bandwidth_pareto.csv,
    │                   # solver_profile_summary.csv, phase2_mujoco_results.json
    ├── data/           # canonical_traces.npz, solver_profile.npz, phase2_mujoco_traces.npz (本地保留，Git 忽略)
    ├── figures/        # fig01..fig10.png (300 DPI；后期写论文时加 --export-pdf 生成矢量 PDF)
    └── animations/     # phase2_dynamic_avoidance.gif (本地保留，Git 忽略)
├── phase3_ros2_ubuntu/
│   ├── tables/         # ros2_8scenarios_summary.csv (Ubuntu 24.04 + ROS 2 Jazzy 8 组实时闭环实测汇总)
│   └── figures/        # all4_scenarios_comparison.png, ros2_delay_limit_cycle_{before,after}.png, rviz2_8scenarios_contact_sheet.png
└── video/              # Ubuntu 24.04 + ROS 2 Jazzy RViz2 实况录屏（S1–S4 × clean/noisy 共 8 个 H.264 MP4）
```

---

## 5. 已踩坑与废弃路线登记表（防新对话重踩旧坑）

1. **OSQP v1.1.3 四个数值坑**：
   - `solve()` 必须传 `raise_error=False`，`setup()` 用 `polishing=False, warm_starting=True`，否则每步爆 `PendingDeprecationWarning` 拖慢 +1 ms；
   - Ruiz 平衡缩放只在 `setup()` 执行一次，初始化非零模板不得用 `1e-9`，必须用真实量级 `O(0.01~0.7)`；
   - 等式行（`init`/`dyn`）初始下上界必须设 `0.0 == 0.0`，不能用 `[-inf, +inf]`，否则被误判为 `LOOSE` 破坏 `rho_vec`；
   - `adaptive_rho_interval=0` 依赖系统时钟导致跨次运行非确定性，已固定为 `25`；二次松弛权重 `w2` 过大会把 `cond(P)` 顶爆至 `>2e5` 引发迭代超限急停死循环，已改为 L1 主导 `w1=800` + 适中 `w2=1500`（条件数降低 6.3×）。
2. **两段式线性化 D-CBF 失效（已废弃）**：`tilde_h_{k+1} >= (1-gamma)*tilde_h_k` 在弯曲绕行时右侧会变负并级联允许零松弛穿障，已替换为**初始精确非线性锚定全局 Cauchy-Schwarz D-CBF**。
3. **共享松弛 `s_k` 与激进 90° 侧向法向（均已废弃）**：共享松弛会互相免费放水；90° 侧向伪法向会对迎面动障制造 `1.1 m` 假违约。已改为独立松弛 `s_{j,k}` + 精确径向法向与 `<=20°` 迎面破对称偏置。
4. **限速倒车 `allow_reverse_speed=0.08`（已废弃）**：虽略改善 S2 静态走廊，却破坏了 S3/S4 迎面动障倒车避险能力；已恢复全速倒车并在初值展开中优先正向 S 弯。
5. **MuJoCo 抓地物理上限**：`mu=0.18` 时最大静摩擦力 `mu*m*g = 7.94 N < 8.0 N`，任何控制器都会失控侧滑；可控湿滑强扰区已标定为 `mu=0.24` + `4.5 N` 侧推 + `+1.5 kg` 负载。
6. **Windows 多进程 OpenBLAS OOM**：并发 >4 进程未锁单线程 BLAS 会内存分配失败；已在 `run_ablation.py` 顶部强制 `OPENBLAS_NUM_THREADS=1` 且默认 `workers <= 4`。
7. **Phase 3 脏数据压测抓出的两个真实 Sim2Real 坑（已修复）**：
   - **障碍物一帧差分测速噪声放大 42×**：30 Hz ArUco 伴随 `1.2 cm` 噪声直接做 `(p_k - p_{k-1})/dt` 导致速度误差飙升至 `0.63 m/s`（真速的 2 倍），诱发 D-CBF 误判反向绕障碰撞；已改为恒速 **Alpha-Beta 滤波器**（`pos_alpha=0.30, vel_beta=0.04`, `max_extrapolate_s=0.45 s`），测速误差骤降 **8×**（均值 `0.031 m/s`）且跨 `0.4 s` 遮挡不断流。
   - **双速率 50 Hz 二次限斜率叠加 ~25 ms 滞后**：冻结 20 Hz MPC 已内置 `a_max * 0.05` 速率约束，若 50 Hz 看门狗再用同值 `a_max * 0.02` 截断，会把合法单步指令切成 3 拍阶梯波并叠加 40 ms 通信延迟引发碰撞；已在 `ControllerRuntimeConfig.to_watchdog_config()` 按 `mpc_dt / pub_dt` 放宽单拍保护天花板，既保持异常尖峰拦截又消除二次滞后（5 种子脏数据压测碰撞率由 `4/5` 降至 **`0/5`**）。
8. **Ubuntu 24.04 + ROS 2 Jazzy 实机多节点联调抓出的延迟极限环与可视化坑（已仅在 `ros2_ws/` 内修复，冻结核心零改动）**：
   - **ROS 2 异步链路 + 40 ms 指令延迟诱发 LESO 画龙极限环**：多节点独立定时器额外叠加 `20–35 ms` 通信等待，总延迟达 `60–75 ms`，高带宽冻结 LESO（`omega_o=16`）误将延迟当成反相扰动（`d_w` 飙至 `±5.2 rad/s²`）引发 0.5 Hz 剧烈摆尾脱轨；已在 `ros2_ws` 内新增时间对齐前向延迟补偿（Smith 预测器同步外推状态/障碍物/参考轨迹，`cmd_latency_comp_s`: Noisy `45 ms` / Clean `15 ms`），配合 `aruco_ekf_node` 在 `/imu` 后事件同步发布、`mpc_controller_node` 固定相位 20/50 Hz 调度（`/cmd_vel` 稳定 `50.1–50.3 Hz`）及 `odom_std_v=0.22`，彻底消除极限环并将 `S4 Noisy` 横偏压至 `13.7 cm`（净距 `+9.2 cm`）、`S3 Clean` 净距升至 `+6.6 cm`；
   - **障碍物速度硬死区阶跃抖动与静态柱假箭头**：改为连续线性软收缩死区（`vel_deadband_mps=0.03`）+ 3 帧缺检幽灵清理；RViz2 采用 `Billboards` 粗实带 + 仅显示层轻度 EMA 平滑 + 420 点防跨圈重影，不给控制回路引入额外滞后。

---

## 6. 后续落地待办（项目软件、Ubuntu RViz2 8 组录屏与复试/毕设资料已全部收官）

- **唯一后续现场动作 — T3 实车硬件标定与场地实测**：
  1. 已完成 Ubuntu 24.04 + ROS 2 Jazzy `colcon build --symlink-install` 全链路实测，并将 `S1–S4 × clean/noisy` 共 8 组 25 s 高清 RViz2 录屏归档至 `outputs/video/`（可直接嵌入毕设第 5 章与答辩 PPT）；
  2. T3 实车到位后按 `docs/phase3_sim2real_guide.md` 4 步清单完成架空测试 → `tau_v`/`tau_omega` 与死区辨识 → 四点 ArUco 单应标定与 CycloneDDS 单播 → 低速圆/8 字/动障场地实测，将实车曲线回填至 `docs/thesis_outline.md` 第 5.4 节预留槽位。
