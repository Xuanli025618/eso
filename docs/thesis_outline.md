# 本科毕业设计论文完整提纲（5 章正文 + 总结展望）与图表资产映射表

> **说明**：本提纲严格按标准工科控制工程本科毕业设计体量（约 **1.8–2.4 万字**）规划，所有核心公式、定量指标与图表均直接锚定仓库冻结数据（`v0.2-phase2-frozen` + Phase 3 ROS 2 Jazzy 包）。实车场地实验已明确预留 `[实车阶段回填槽位]`，绝不虚构硬件数据。

---

## 0. 论文基本信息与摘要骨架

- **中文题目**：复杂干扰下移动机器人轨迹跟踪与动态避障的实时预测控制设计与实现
- **英文题目**：Design and Implementation of Real-Time Predictive Control for Trajectory Tracking and Dynamic Obstacle Avoidance of Mobile Robots under Complex Disturbances
- **中文关键词**：差速移动机器人；线性扩张状态观测器；非匹配侧滑扰动；离散控制障碍函数；实时模型预测控制；OSQP；ROS 2
- **英文关键词**：Differential-Drive Mobile Robot; Linear Extended State Observer; Unmatched Lateral Slip; Discrete Control Barrier Function; Real-Time MPC; OSQP; ROS 2

### 摘要骨架（约 450 字）
1. **背景与痛点**：差速移动机器人在湿滑地面、变负载与多动态障碍物共存的室内复杂场景下，面临非完整约束导致非匹配侧滑难以直接抵消、硬避障非线性模型预测控制（NMPC）易出现递归不可行、以及内点法在线求解耗时高难以满足高频实时控制等三大难题。
2. **核心方法**：建立包含底层速度环一阶惯性与匹配/非匹配集总扰动的 5 维耦合动力学模型；设计基于精确零阶保持（ZOH）与统一带宽极点配置的离散模型辅助线性扩张状态观测器（LESO），通过 2D 中点法向投影解耦非匹配横向侧滑，并推导直角三角形蟹行平衡角实现无偏（Offset-Free）跟踪目标修正；将 ESO 估计新息能量映射为快攻慢放自适应安全裕度，提出初始精确非线性锚定的全局保守软离散控制障碍函数（D-CBF），结合固定稀疏度零重建 OSQP 线性时变预测控制与微秒级向量化非线性安全滤波器构成双层实时安全控制架构；最后基于 ROS 2 Jazzy 构建零代码分叉的双速率部署系统与 ArUco/EKF 多传感器融合链路。
3. **量化成果**：在 4 类标准工况、6 种对比算法共 **1,200 次**公平蒙特卡洛仿真消融中，无障复合干扰工况（S1）稳态跟踪 RMSE 由 `Pure-NMPC` 的 `18.95 cm` 降至 **`3.48 ± 0.73 cm`（降低 81.6%）**；强侧滑窄廊（S2）、多动障横穿（S3）与极端复合压力（S4）工况实现 **`0.0%` 碰撞率与 `100.0%` 求解可行率**；2,000 步单核连续压测 OSQP 均值耗时 **`1.80 ms`**、P99 耗时 **`4.68 ms`**（**`213.7 Hz`**，相对 `Pure-NMPC` 均值加速 **`8.76×`**、P99 加速 **`11.16×`**）；在 MuJoCo 3D 湿滑物理引擎（$\mu=0.24$ + `4.5 N` 侧推 + `+1.5 kg` 负载 + 双动障）下两类轨迹均零碰撞通过，侧滑估计相关系数达 **`0.9815` / `0.9579`**；ROS 2 脏数据故障注入闭环压测验证了多传感器抗野值与看门狗急停的工程可靠性。

---

## 1. 全篇 6 章逐节大纲（5 章正文 + 总结与展望）

### 第 1 章 绪论（预计 2,800–3,500 字）
- **1.1 研究背景与工程意义**：仓储物流、服务配送与巡检机器人对高频、高精度、高安全导航的迫切需求；复杂地面摩擦变化与行人横穿带来的耦合挑战。
- **1.2 国内外研究现状与评述**
  - 1.2.1 移动机器人轨迹跟踪控制（Kanayama 运动学控制、LTV-LQR、NMPC）
  - 1.2.2 复杂干扰抑制与非匹配扰动观测（DOB、ADRC/LESO、Offset-Free MPC）
  - 1.2.3 动态安全避障方法（APF、硬约束 MPC、连续/离散 CBF 与软松弛）
  - 1.2.4 预测控制实时优化求解与嵌入式部署（IPOPT 内点法 vs OSQP/HPIPM 稀疏凸 QP）
- **1.3 本文主要研究内容与创新点**（3 条清晰凝练：离散全带宽稳定 LESO+非匹配蟹行无偏补偿；初始非线性锚定全局软 D-CBF+双层非线性安全滤波；零重建稀疏 OSQP 实时加速与 ROS 2 双速率 Sim2Real 架构）
- **1.4 论文组织结构安排**

### 第 2 章 差速移动机器人扰动建模与基准控制分析（预计 3,200–3,800 字）
> **核心参考**：`docs/phase1_math_notes.md`、`sim_core/robot_model.py`、`sim_core/mujoco_env.py`、`controllers/baselines.py`
- **2.1 差速移动机器人运动学与非完整约束分析**：3 维运动学方程、Brockett 不可镇定性与 Kanayama 体坐标系误差动力学。
- **2.2 计及底层速度环滞后与非匹配侧滑的 5 维耦合动力学模型**：引入 STM32 底层时间常数 $(\tau_v, \tau_\omega)$、匹配扰动 $(d_v, d_\omega)$ 与体横向非匹配侧滑 $d_y$；给出 T3 典型室内小车参数表（表 2-1）。
- **2.3 MuJoCo 3D 刚体摩擦物理仿真环境构建**：差速两轮驱动+万向轮建模、地面库仑摩擦系数 $\mu$、外力脉冲侧推与可变负载注入机制（含轮胎牵引物理极限 $\mu m g$ 校验）。
- **2.4 经典基准控制器设计与痛点复现**：分别介绍 `Kanayama PID+APF`、`LTV-LQR` 与 `Pure-NMPC (CasADi/IPOPT)`，展示标称与受扰工况对比图（图 2-1：`phase1_baseline_comparison.png`），定量引出后续第 3 章要攻克的三大痛点（扰动稳态偏移、硬避障递归不可行、IPOPT 实时性瓶颈）。

### 第 3 章 基于离散 LESO 与鲁棒软 D-CBF 的实时预测控制器设计（预计 5,500–6,500 字，论文核心理论章）
> **核心参考**：`docs/phase2_math_notes.md`、`controllers/eso_observer.py`、`controllers/eso_cbf_ltv_mpc_osqp.py`
- **3.1 精确 ZOH 模型辅助离散 LESO 设计与稳定性证明**
  - 3.1.1 速度内环精确 ZOH 离散化（系数 $a, b, g$）
  - 3.1.2 当前步滤波 ESO 增益参数化（$l_1=1-\beta^2,\, l_2=(1-\beta)(1-a\beta)/g$）及特征值 $\{a\beta, \beta\} \subset (0,1)$ 严格稳定证明（对比前向欧拉高带宽发散问题）
  - 3.1.3 基于 2D 中点法向投影的弯道侧滑纯净解耦机制
  - 3.1.4 带宽 $\omega_o$ 权衡与快攻慢放自适应安全裕度 $\delta_{\text{margin}}(\bar{e}_d) \in [0.08, 0.14]\text{ m}$
- **3.2 面向非匹配侧滑的 Offset-Free MPC 目标修正**
  - 3.2.1 侧风蟹行直角三角形解析平衡点推导（$\Delta\theta_{\text{crab}} = -\arcsin(d_y/v_r),\, v_{\text{eq}}=\operatorname{sgn}(v_r)\sqrt{v_r^2 - d_y^2}$）
  - 3.2.2 低速奇异保护、蟹行角限幅与匹配通道前馈
  - 3.2.3 预测模型与代价目标同步修正的必要性分析
- **3.3 初始精确非线性锚定的全局保守软 D-CBF 构造**
  - 3.3.1 符号距离 D-CBF 前向不变性与衰减率 $\gamma = 0.22$ 的制动距离物理标定
  - 3.3.2 两段式线性化负右端级联漏洞剖析与初始精确非线性锚定改进
  - 3.3.3 基于 Cauchy-Schwarz 不等式的全局保守性证明与有界迎面破对称法向（$\le 20^\circ$）
  - 3.3.4 独立软松弛 $s_{j,k} \ge 0$ 与 $L_1 + L_2$ 精确罚函数权重条件数平衡（$w_1=800, w_2=1500$）
- **3.4 零重建稀疏 OSQP 实时加速与双层非线性安全滤波**
  - 3.4.1 决策向量布局（$n_z=189, n_{\text{con}}=293$）与恒定 Hessian 矩阵 $P$ 构造
  - 3.4.2 固定 CSC 稀疏拓扑映射、Ruiz 均衡缩放与双热启动工程优化
  - 3.4.3 弯曲 SQP 初值展开、自适应 1/2 步 SQP 与第二层 12 步 / 30 动作向量化非线性安全滤波器（图 3-1：双层控制架构框图）

### 第 4 章 仿真对比消融实验与 3D 物理引擎验证（预计 4,200–5,000 字）
> **核心参考**：`outputs/phase2_frozen/tables/*`、`outputs/phase2_frozen/figures/fig01..fig10.*`
- **4.1 公平基准测试平台与 4 类标准化工况设计**：定义 `S1_disturbed_tracking`、`S2_slip_corridor`、`S3_dynamic_crossing`、`S4_extreme_stress`，阐明确定性非重叠约束与 50 种子零剔除机制（表 4-1）。
- **4.2 复合扰动轨迹跟踪与 LESO 观测精度分析**：结合 **图 4-1 (`fig01`)** 与 **图 4-2 (`fig02`)**，定量展示 S1 稳态 RMSE 下降 `81.6%`（`18.95 cm → 3.48 cm`）及三通道扰动快速跟踪特性。
- **4.3 强滑移窄廊与多动障避障消融分析**：结合 **图 4-3 (`fig03`)**、**图 4-4 (`fig04`)**、**图 4-5 (`fig05`)**、**图 4-6 (`fig06`)** 及 **表 4-2 (`ablation_summary.csv`)**，逐项拆解 6 算法 × 4 工况 × 50 种子（1,200 次）消融结论：
  - `Pure-NMPC` vs `ESO-NMPC`：证明 ESO 消除稳态漂移；
  - `ESO-NMPC`（硬约束） vs `ESO-CBF-MPC (No Filter)`（软 D-CBF）：证明软 D-CBF 将可行率由 `73.6%–84.4%` 拉升至 `100.0%`；
  - `No Filter` vs 完整 `OSQP`：证明第二层非线性安全滤波消灭 S3 剩余 `20.0%` 与 S4 剩余 `2.0%` 碰撞，实现全工况 `0.0%` 碰撞。
- **4.4 ESO 带宽帕累托敏感性与求解器实时性剖析**
  - 结合 **图 4-7 (`fig07`)** 与 **表 4-3 (`eso_bandwidth_pareto.csv`)** 验证 $\omega_o = 16.0\text{ rad/s}$ 拐点；
  - 结合 **图 4-8 (`fig08`)**、**图 4-9 (`fig10`)** 与 **表 4-4 (`solver_profile_summary.csv`)** 验证 2,000 步压测均值 `1.80 ms` / P99 `4.68 ms`（`213.7 Hz`，加速 `8.76×/11.16×`）及与 CasADi 非线性原型的近似等价性。
- **4.5 MuJoCo 3D 湿滑强扰物理引擎跨模型闭环验证**：结合 **图 4-10 (`fig09`)** 与 **表 4-5 (`phase2_mujoco_results.json`)**，分析湿滑 $\mu=0.24$ + `4.5 N` 侧推 + `+1.5 kg` 负载 + 双动障下 Circle（侧滑窗 RMSE `0.13 cm`, 10× 优于对比基线，`r=0.9815`）与 Figure-8（`0.66 cm`, `+11.1 cm` 净距, P99 `2.94 ms`, `r=0.9579`）的无碰闭环结果。

### 第 5 章 基于 ROS 2 Jazzy 的实时系统部署与 Sim2Real 验证（预计 3,000–3,800 字）
> **核心参考**：`ros2_ws/src/eso_cbf_nmpc_ros2/`、`docs/phase3_sim2real_guide.md`、`tests/test_phase3_ros2_core.py`
- **5.1 零代码分叉 ROS 2 Jazzy 软件架构与双速率看门狗设计**：核心逻辑与通信胶水层解耦、`repo_bridge` 复用冻结算法、50 Hz EKF/看门狗 + 20 Hz 冻结 MPC 双速率解耦及节点/话题拓扑图（图 5-1）。
- **5.2 俯视 ArUco 定位、抗野值 EKF 融合与 Alpha-Beta 动障追踪**：四点归一化 DLT 单应性标定、5 维 Joseph 形式 EKF 卡方+偏航双门限拒止机制、恒速 Alpha-Beta 滤波降噪 8× 原理。
- **5.3 Ubuntu 24.04 + ROS 2 Jazzy 多节点实时闭环与延迟排雷验证**：
  - 汇报 Windows 离线脏数据故障注入单测（23/23 `pytest` 全绿）及 **Ubuntu 24.04 + ROS 2 Jazzy 实机多节点联调**结果（表 5-1：`ros2_8scenarios_summary.csv`）；
  - 剖析多节点异步通信总延迟 `60–75 ms` 诱发高带宽 LESO 画龙极限环的根因，展示引入时间对齐 Smith 预测补偿（`cmd_latency_comp_s`）+ `/imu` 事件同步发布 + 优先发 `/cmd_vel` 修复前后诊断对比（图 5-2：`ros2_delay_limit_cycle_{before,after}.png`）；
  - 展示 `S1–S4 × Clean/Noisy` 8 组 50 Hz 实时闭环轨迹总览与 RViz2 实况拼图（图 5-3：`all4_scenarios_comparison.png`、图 5-4：`rviz2_8scenarios_contact_sheet.png`，配套 8 段录屏 `outputs/video/*.mp4`），并客观分析 `S3 Noisy` 极限脏数据下 `-1.9 cm` 估计净距所反映的感知误差边界。
- **5.4 T3 实车平台搭建、参数辨识与场地实测 `[实车阶段回填槽位]`**
  - 5.4.1 T3 差速底盘、俯视 USB 相机与 CycloneDDS 单播跨机网络搭建（实车硬件实物图槽位）
  - 5.4.2 底层 `tau_v`/`tau_omega` 阶跃辨识、电机死区标定与四点单应标定误差表
  - 5.4.3 实车低速圆 / 8 字跟踪与人工拖拽动态障碍物避障场地实验曲线与误差统计

### 第 6 章 总结与展望（预计 1,000–1,400 字）
- **6.1 全文工作总结**（呼应第 1 章三大痛点与核心量化结论）
- **6.2 不足与未来展望**（如引入非均匀多步预测支持 50 Hz 全频求解、融合激光雷达/视觉感知摆脱固定俯视场地限制、将静态圆障碍扩展为多边形/非凸动态障碍与多机协同 CBF 避障）

---

## 2. 全论文图表与仓库资产总映射表（Master Asset Map）

| 论文编号 | 拟定图/表题 | 仓库精确资产路径（PNG / 矢量 PDF / CSV） | 对应论文章节 |
|---|---|---|---|
| **表 2-1** | T3 差速机器人 5 维耦合动力学物理参数表 | `sim_core/robot_model.py` (`RobotParams`) | 2.2 |
| **图 2-1** | 标称与受扰工况下 PID+APF / LTV-LQR / Pure-NMPC 基线跟踪对比 | `outputs/phase1_baselines/figures/phase1_baseline_comparison.png` | 2.4 |
| **图 3-1** | 离散 LESO + 鲁棒软 D-CBF + 稀疏 OSQP 双层控制架构框图 | 按 `docs/phase2_math_notes.md` 与 `controllers/` 绘制矢量框图 | 3.4 |
| **表 4-1** | 4 类标准蒙特卡洛仿真工况参数配置表 | `sim_core/scenarios.py` (`S1`–`S4`) | 4.1 |
| **图 4-1** | S1 复合干扰工况轨迹跟踪与位置误差对比 | `outputs/phase2_frozen/figures/fig01_s1_disturbed_tracking.{png,pdf}` | 4.2 |
| **图 4-2** | 离散 LESO 三通道集总扰动估计曲线（含非匹配侧滑 $d_y$） | `outputs/phase2_frozen/figures/fig02_eso_disturbance_estimation.{png,pdf}` | 4.2 |
| **图 4-3** | S2 强滑移狭窄走廊可行率与通过轨迹对比 | `outputs/phase2_frozen/figures/fig03_s2_slip_corridor_feasibility.{png,pdf}` | 4.3 |
| **图 4-4** | S3 多动态障碍横穿避障多帧时序快照 | `outputs/phase2_frozen/figures/fig04_s3_dynamic_avoidance_snapshots.{png,pdf}` | 4.3 |
| **图 4-5** | D-CBF 最小障碍净距、自适应安全裕度与软松弛演化 | `outputs/phase2_frozen/figures/fig05_cbf_safety_evolution.{png,pdf}` | 4.3 |
| **图 4-6** | 6 算法 × 4 工况 × 50 种子（1,200 次）蒙特卡洛消融总览 | `outputs/phase2_frozen/figures/fig06_monte_carlo_ablation_overview.{png,pdf}` | 4.3 |
| **表 4-2** | 1,200 次蒙特卡洛消融实验统计汇总表 | `outputs/phase2_frozen/tables/ablation_summary.csv` | 4.3 |
| **图 4-7** | 离散 LESO 带宽 $\omega_o$ 精度-抖振帕累托权衡曲线 | `outputs/phase2_frozen/figures/fig07_eso_bandwidth_pareto.{png,pdf}` | 4.4 |
| **表 4-3** | ESO 带宽扫频（4–32 rad/s）定量结果表 | `outputs/phase2_frozen/tables/eso_bandwidth_pareto.csv` | 4.4 |
| **图 4-8** | 2,000 步单核连续求解延迟箱线图与实时频率对比 | `outputs/phase2_frozen/figures/fig08_solver_latency_boxplot.{png,pdf}` | 4.4 |
| **表 4-4** | 三种预测控制器 2,000 步单核求解耗时与加速比汇总表 | `outputs/phase2_frozen/tables/solver_profile_summary.csv` | 4.4 |
| **图 4-9** | CasADi 非线性原型与 OSQP 凸近似等价性对比 | `outputs/phase2_frozen/figures/fig10_casadi_vs_osqp_equivalence.{png,pdf}` | 4.4 |
| **图 4-10** | MuJoCo 3D 湿滑侧推负载物理闭环轨迹与侧滑跟踪验证 | `outputs/phase2_frozen/figures/fig09_mujoco_physics_validation.{png,pdf}` | 4.5 |
| **表 4-5** | MuJoCo 3D 物理引擎双轨迹（Circle / Figure-8）定量对比表 | `outputs/phase2_frozen/tables/phase2_mujoco_results.json` | 4.5 |
| **图 5-1** | ROS 2 Jazzy 双速率节点与话题通信架构图 | 按 `docs/phase3_sim2real_guide.md` §1.2 绘制 | 5.1 |
| **表 5-1** | Ubuntu 24.04 + ROS 2 Jazzy 8 组实时闭环实测汇总表（含 Clean/Noisy） | `outputs/phase3_ros2_ubuntu/tables/ros2_8scenarios_summary.csv` | 5.3 |
| **图 5-2** | ROS 2 多节点异步延迟极限环修复前后 4 面板诊断对比 | `outputs/phase3_ros2_ubuntu/figures/ros2_delay_limit_cycle_{before,after}.png` | 5.3 |
| **图 5-3** | ROS 2 Jazzy 全量 4 场景 × Clean/Noisy 闭环轨迹与净距总览 | `outputs/phase3_ros2_ubuntu/figures/all4_scenarios_comparison.png` | 5.3 |
| **图 5-4** | Ubuntu 24.04 RViz2 8 组动态避障实况界面拼图（配套 8 段 MP4） | `outputs/phase3_ros2_ubuntu/figures/rviz2_8scenarios_contact_sheet.png`、`outputs/video/*.mp4` | 5.3 |
| **图 5-5** | T3 实车硬件平台与场地实验曲线 | `[实车阶段回填槽位]` | 5.4 |

> **矢量 PDF 导出提示**：`outputs/phase2_frozen/figures/fig01..fig10.pdf` 已全部在本地生成，LaTeX 排版可直接 `\includegraphics{fig01_s1_disturbed_tracking.pdf}`，Word 排版则直接插入同目录 300 DPI `.png` 即可。

---

## 3. 参考文献检索与组织建议（按 4 大方向核查导出 BibTeX）

> 以下仅列出各方向公认经典文献的**作者、年份与主题线索**，写作时请通过 IEEE Xplore / Google Scholar / 中国知网检索精确卷期页码与 DOI 后导出规范 BibTeX / GB/T 7714 格式，严禁凭记忆编造页码。

1. **移动机器人建模与经典跟踪控制（第 1–2 章）**
   - Kanayama et al. (1990), *A Stable Tracking Control Method for an Autonomous Mobile Robot*, IEEE ICRA（体坐标系误差变换与经典 Lyapunov 跟踪律）。
   - Brockett (1983), *Asymptotic Stability and Feedback Stabilization*（非完整系统不可光滑静态镇定定理）。
   - Rawlings, Mayne & Diehl (2017), *Model Predictive Control: Theory, Computation, and Design*（Offset-Free MPC 与目标计算标准教材）。
   - Pannocchia & Rawlings (2003), *Disturbance Models for Offset-Free Model-Predictive Control*, AIChE Journal（无偏预测控制扰动模型理论）。
2. **扩张状态观测器（ESO）与非匹配抗扰控制（第 1、3 章）**
   - Han (2009), *From PID to Active Disturbance Rejection Control*, IEEE TIE（韩京清先生自抗扰控制与 ESO 奠基综述）。
   - Gao (2003), *Scaling and Bandwidth-Parameterization Based Controller Tuning*, ACC（高志强教授线性 ESO 带宽参数化法）。
   - Miklosovic, Radke & Gao (2006), *Discrete Implementation and Generalization of the Extended State Observer*, ACC（当前步滤波离散 ESO 实现理论）。
   - Li, Yang, Chen & Chen (2012), *Generalized Extended State Observer Based Control for Systems with Mismatched Uncertainties*, IEEE TIE（非匹配扰动观测与补偿经典文献）。
   - Chen, Yang, Guo & Li (2016), *Disturbance-Observer-Based Control and Related Methods—An Overview*, IEEE TIE（抗扰控制全景综述）。
3. **控制障碍函数（CBF）与安全预测控制（第 1、3 章）**
   - Ames et al. (2019), *Control Barrier Functions: Theory and Applications*, ECC（CBF 安全前向不变性综述）。
   - Agrawal & Sreenath (2017), *Discrete Control Barrier Functions for Safety-Critical Control of Discrete Systems with Application to Bipedal Robot Navigation*, RSS（离散 D-CBF 原始提出文献）。
   - Zeng, Zhang & Sreenath (2021), *Safety-Critical Model Predictive Control with Discrete-Time Control Barrier Function*, ACC（MPC-CBF 联合优化框架代表作）。
   - Thirugnanam, Zeng & Sreenath (2022), *Safety-Critical Control and Planning for Obstacle Avoidance between Polytopes with Control Barrier Functions*, IEEE ICRA（D-CBF 避障规划拓展）。
4. **实时优化求解器、物理仿真与 ROS 2 系统（第 2–5 章）**
   - Stellato, Banjac, Goulart, Bemporad & Boyd (2020), *OSQP: An Operator Splitting Solver for Quadratic Programs*, Mathematical Programming Computation（OSQP 稀疏 ADMM 与 Ruiz 均衡算法原论文）。
   - Andersson et al. (2019), *CasADi: A Software Framework for Nonlinear Optimization and Optimal Control*, Mathematical Programming Computation（CasADi 符号微分框架）。
   - Wächter & Biegler (2006), *On the Implementation of an Interior-Point Filter Line-Search Algorithm for Large-Scale Nonlinear Programming*, Mathematical Programming（IPOPT 求解器）。
   - Todorov, Erez & Tassa (2012), *MuJoCo: A Physics Engine for Model-Based Control*, IEEE/RSJ IROS（MuJoCo 3D 物理引擎）。
   - Macenski, Foote, Gerkey, Lalancette & Woodall (2022), *Robot Operating System 2: Design, Architecture, and Uses in the Wild*, Science Robotics（ROS 2 与 DDS 架构权威综述）。
   - Garrido-Jurado et al. (2014), *Automatic Generation and Detection of Highly Reliable Fiducial Markers under Occlusion*, Pattern Recognition（ArUco 视觉定位标志）。
