# 考研复试与答辩 STAR 实战工具包

> **项目题目**：复杂干扰下移动机器人轨迹跟踪与动态避障的实时预测控制设计与实现  
> **数据基准**：全部指标严格取自仓库冻结数据（`outputs/phase2_frozen/tables/`）、Ubuntu 24.04 + ROS 2 Jazzy 8 组实机多节点闭环实测（`outputs/phase3_ros2_ubuntu/tables/ros2_8scenarios_summary.csv`）与 23/23 `pytest` 全绿测试，**严禁虚构 T3 实体硬件场地测试结果**（实车实验位已明确标注为待硬件到位后回填）。

---

## 1. 简历项目模块（直接复制版）

### 1.1 标准 4 句高密度 STAR 锚点（推荐一页纸简历）
- **【情境与痛点 S/T】** 针对室内差速移动机器人在地面湿滑侧滑、变负载阻力与多动态障碍物横穿下的控制难题，解决传统 NMPC 遇非匹配侧滑稳态漂移、硬避障约束易递归不可行以及内点法求解慢（P99 `> 50 ms`）难以实时落地的三大痛点。
- **【核心算法一：离散 LESO + 非匹配蟹行无偏补偿 A1】** 构建计及底层速度环滞后（$\tau_v=\tau_\omega=0.08\text{ s}$）的 5 维耦合动力学模型，推导基于精确 ZOH 与现时滤波极点配置（特征值 $\{a\beta,\beta\}\subset(0,1)$ 全带宽绝对稳定）的离散 LESO；通过 2D 中点法向投影解耦非匹配横向侧滑 $d_y$，并导出直角三角形蟹行平衡角 $\Delta\theta_{\text{crab}}=-\arcsin(d_y/v_r)$ 实现 Offset-Free MPC 目标修正。
- **【核心算法二：鲁棒软 D-CBF + 零重建稀疏 OSQP A2】** 将 ESO 新息能量映射为快攻慢放自适应安全裕度（`0.08–0.14 m`），提出初始精确非线性锚定的全局保守软 D-CBF（独立松弛 + $L_1/L_2$ 精确罚函数）与 12 步/30 动作向量化非线性安全滤波器；采用恒定 Hessian 与固定 CSC 拓扑原地更新将 `189` 变量/`293` 约束 LTV-QP 压缩至 **均值 `1.80 ms`、P99 `4.68 ms`（`213.7 Hz`，相对 IPOPT 均值加速 `8.76×`、P99 加速 `11.16×`）**。
- **【量化验证与 ROS 2 工程落地 A3/R】** 完成 6 算法 × 4 工况 × 50 种子（**1,200 次**零剔除）蒙特卡洛消融：S1 受扰跟踪稳态 RMSE 较 `Pure-NMPC` 下降 **81.6%**（`18.95 cm → 3.48 ± 0.73 cm`），S2/S3/S4 全部实现 **`0.0%` 碰撞率与 `100.0%` 可行率**；在 MuJoCo 3D 湿滑物理引擎（$\mu=0.24$ + `4.5 N` 侧推 + `+1.5 kg` 负载 + 双动障）下两类轨迹均零碰撞通过（侧滑估计相关系数 **`0.9815` / `0.9579`**）；完成零代码分叉的 **Ubuntu 24.04 + ROS 2 Jazzy** 多节点闭环部署（50 Hz 抗野值 EKF + Alpha-Beta 动障追踪 + 20 ms 急停看门狗 + 时间对齐 Smith 预测延迟补偿），在 `S1–S4 × Clean/Noisy` 共 8 组实时 RViz2 闭环中 `/cmd_vel` 稳跑 **`50.1–50.3 Hz`**、OSQP **`100%`** 可行并录制归档全部 8 段演示视频。

### 1.2 极简 3 行版（简历版面极紧时选用）
- **抗扰与无偏跟踪**：设计全带宽稳定精确 ZOH 离散 LESO 与 2D 中点法向侧滑解耦，推导直角三角形蟹行角实现非匹配侧滑 Offset-Free MPC，S1 复合受扰稳态 RMSE 较 `Pure-NMPC` 降 **81.6%**（`3.48 cm`），MuJoCo 侧滑估计相关性达 **`0.9815`**。
- **安全与实时加速**：提出初始精确非线性锚定全局软 D-CBF + 零重建稀疏 OSQP + 微秒级非线性安全滤波双层架构；2,000 步单核压测 P99 **`4.68 ms`（`213.7 Hz`，较 IPOPT 加速 `11.16×`）**，1,200 次蒙特卡洛消融 S2/S3/S4 全工况 **`0.0%` 碰撞 / `100%` 可行**。
- **ROS 2 工程化实测**：开发零算法复制的 Ubuntu 24.04 + ROS 2 Jazzy 多节点功能包（抗野值 EKF + Alpha-Beta 动障追踪 + 时间对齐 Smith 延迟补偿 + 20 ms 急停看门狗），跑通 `S1–S4 × Clean/Noisy` 共 8 组 50 Hz 实时 RViz2 闭环与录屏并根治多节点延迟极限环。

---

## 2. 3 分钟中文口播稿（自然答辩逐字稿，约 680 字）

> **语速提示**：保持约 220 字/分钟，重点数字稍放慢并配合手势，听起来像跟导师面对面聊工程，不要背诵感。

- **`[0:00–0:30] 痛点引入`**  
  各位老师好，我的核心项目是面向室内复杂干扰环境的移动机器人实时轨迹跟踪与动态避障控制。差速小车在湿滑地面、变负载和动态行人横穿场景下，传统预测控制有三个很现实的痛点：第一，差速轮受非完整约束不能横着走，地面一打滑就会出现无法直接前馈抵消的非匹配侧滑稳态误差；第二，硬避障约束遇到强干扰很容易可行域变空、求解器直接崩溃；第三，通用非线性求解器 CasADi/IPOPT 耗时高、尾部延迟动辄四五十毫秒，很难稳跑实时控制。

- **`[0:30–1:30] 核心架构三板斧`**  
  针对这三个问题，我搭了一套“**离散 LESO 抗扰 + 鲁棒软 D-CBF + 稀疏 OSQP 双层安全滤波**”的闭环架构。  
  首先在抗扰层，我针对底层速度环惯性做了精确 ZOH 离散化，并采用当前步滤波极点配置，让观测器特征值严格落在单位圆内 $\{a\beta, \beta\}$，彻底规避了高带宽欧拉发散；同时用 2D 中点法向投影把弯道侧滑纯净解耦出来，再像客机侧风降落那样，推导出解析的直角三角形蟹行平衡角同步修正预测模型和代价目标，做到无偏跟踪。  
  其次在安全层，我把 ESO 新息能量做成快攻慢放的自适应安全裕度，并用初始真实非线性净距锚定支撑半空间，靠 Cauchy-Schwarz 不等式保证全时域全局保守；配合独立 $L_1/L_2$ 软松弛和亚毫秒级的第二层 30 动作向量化非线性安全滤波器兜底，彻底根治了递归不可行和高速斜穿擦碰。  
  最后在求解层，我把问题重构成恒定 Hessian 和固定稀疏度 CSC 模板的 OSQP 二次规划，在线零重建原地更新加双热启动，把 2,000 步单核 P99 耗时压到了 **4.68 毫秒**（相当于 213 赫兹），相比 Pure-NMPC 均值提速 **8.76 倍**、P99 提速 **11.16 倍**。

- **`[1:30–2:25] 硬核验证与排雷亮点`**  
  为了验证不是“调参巧合”，我做了 6 种算法、4 类工况、各 50 个随机种子共 **1,200 次**公平蒙特卡洛消融，0 种子剔除：无障受扰工况 S1 稳态误差从 `18.95 cm` 降到 **`3.48 cm`（下降 81.6%）**，强侧滑窄廊和动态横穿工况全部做到 **0 碰撞、100% 可行**。我还把整套冻结算法放进 MuJoCo 3D 湿滑物理引擎，在 $\mu=0.24$ 叠加 4.5 牛侧推、1.5 公斤负载和双动障下，Circle 工况里传统 LQR 和 Pure-NMPC 双双碰撞，Figure-8 工况里 LQR 也发生碰撞而 Pure-NMPC 出现求解不可行和近 40 毫秒尾部延迟；我的控制器在两条轨迹上都实现零碰撞、100% 可行，侧滑估计相关性高达 **0.98**。

- **`[2:25–3:00] ROS 2 工程化实测与收尾`**  
  工程落地上，我把冻结算法零复制封装进了 Ubuntu 24.04 + ROS 2 Jazzy 功能包，配齐了 50 赫兹抗野值 EKF、Alpha-Beta 动障追踪、超时急停看门狗和 CycloneDDS 配置，并跑通了全部 4 类工况 Clean/Noisy 共 **8 组**实时 RViz2 闭环录屏。在多节点联调时，还真抓出了单进程测试抓不到的 60–75 毫秒异步延迟诱发高带宽 LESO 画龙极限环，通过时间对齐 Smith 预测补偿与事件同步发布彻底压平，`cmd_vel` 稳定在 **50.1–50.3 赫兹**、OSQP 100% 可行。目前这套软件栈已经配齐 4 步实车标定清单，未来有硬件场地即可直接上车。我的汇报到此结束，请各位老师批评指正！

---

## 3. 3 分钟英文口播稿（English Project Pitch，约 350 words）

> **高频术语读音提醒**：Nonholonomic（/ˌnɒnhɒləˈnɒmɪk/，非完整）、Unmatched disturbance（非匹配扰动）、Zero-Order Hold（零阶保持）、Cauchy-Schwarz（柯西-施瓦茨）、Recursive feasibility（递归可行性）、Homography（/hɒˈmɒɡrəfi/，单应性）。

Good morning, professors. Today I would like to briefly introduce my core project: **Real-Time Predictive Control for Trajectory Tracking and Dynamic Obstacle Avoidance of Differential-Drive Mobile Robots under Complex Disturbances**.

In indoor logistics or service robotics, differential-drive vehicles face three coupled challenges: nonholonomic lateral slip acts as an unmatched disturbance that cannot be canceled directly; hard obstacle constraints in nonlinear MPC frequently suffer from recursive infeasibility under sudden pushes; and generic interior-point solvers such as IPOPT incur high tail latencies—over 50 milliseconds at P99—making high-rate control impractical.

To tackle these issues, I designed a unified **Discrete LESO + Robust Soft D-CBF + Sparse OSQP** control architecture. First, I modeled the five-state velocity-coupled dynamics and derived an exact zero-order-hold current-step filtering LESO whose error eigenvalues strictly remain inside the unit circle for any positive bandwidth. By projecting 2D midpoint position innovations onto the body lateral normal, the observer cleanly decouples lateral slip during tight turns. I then derived an exact right-triangle crabbing equilibrium to shift both the prediction model and MPC reference for offset-free tracking.

Second, to guarantee safety without solver crashes, I mapped observer innovation energy into an adaptive safety margin and formulated an **exact-anchored soft discrete CBF**. By anchoring the supporting half-space to the exact initial clearance, global conservatism holds via the Cauchy-Schwarz inequality. Combined with independent L1/L2 slacks and a sub-millisecond vectorized nonlinear safety filter, the controller eliminates edge-case collisions. Using a constant Hessian and fixed-sparsity CSC updates in OSQP, 2,000-step single-core profiling achieves a **1.80 ms mean** and **4.68 ms P99 latency**—an **8.76× mean** and **11.16× P99 speedup** over Pure-NMPC.

Across **1,200 fair Monte Carlo trials** with zero cherry-picking, steady-state RMSE drops by **81.6%** from 18.95 cm to **3.48 cm** in disturbed tracking, while all corridor and dynamic-crossing scenarios achieve **0% collision** and **100% feasibility**. Cross-model validation in the **MuJoCo 3D physics engine** confirms zero collisions under wet-floor slip, lateral pushes, and payload shifts, with **0.98** lateral-slip estimation correlation. Finally, I wrapped the frozen controller—without duplicating any math—into a dual-rate **ROS 2 Jazzy** stack on Ubuntu 24.04 with outlier-rejecting EKF fusion, an Alpha-Beta obstacle tracker, and time-aligned Smith latency compensation that eliminated an asynchronous multi-node delay limit cycle; across all 8 live clean/noisy RViz2 closed-loop scenarios, `/cmd_vel` held steady at **50.1–50.3 Hz** with **100%** OSQP feasibility. Thank you, and I welcome your questions!

---

## 4. 8 页考研复试 / 毕设答辩 PPT 逐页提纲

| 页码 | 页面标题 | 核心论点（1–2 句） | 精确配图 / 表格资产 | 评委最可能打断追问 |
|---|---|---|---|---|
| **P1** | 封面与研究动机 | 室内湿滑/变载/动障场景下传统 NMPC 的三大痛点（非匹配漂移、硬约束无解、IPOPT 慢） | `outputs/phase1_baselines/figures/phase1_baseline_comparison.png` | 为什么不用 PID 或直接 LQR？（见 `professor_qa_30.md` Q1, Q3） |
| **P2** | 整体双层控制框架 | 展示 5 维耦合动力学 → 离散 LESO → Offset-Free 目标 → 稀疏 OSQP Soft D-CBF → 非线性安全滤波全链路 | 自绘架构框图（对应 `docs/phase2_math_notes.md` 与 `controllers/`） | 为什么拆成两层，第二层会不会和第一层打架？（Q14） |
| **P3** | 离散 LESO 与蟹行无偏补偿 | 亮出精确 ZOH 极点 $\{a\beta,\beta\}$ 与侧风蟹行直角三角形公式 $\Delta\theta_{\text{crab}}=-\arcsin(d_y/v_r)$ | `fig01_s1_disturbed_tracking.png` + `fig02_eso_disturbance_estimation.png` | 为什么欧拉离散高带宽会发散？中点法向投影干嘛用？（Q6, Q7, Q8） |
| **P4** | 鲁棒软 D-CBF 与带宽权衡 | 一行展示 Cauchy-Schwarz 全局保守证明 + 独立 $L_1/L_2$ 软松弛 + $\omega_o=16\text{ rad/s}$ Pareto 拐点 | `fig05_cbf_safety_evolution.png` + `fig07_eso_bandwidth_pareto.png` | 两段式线性化为什么失效？$\gamma=0.22$ 怎么定？（Q11, Q12, Q9） |
| **P5** | 稀疏 OSQP 实时加速与等价性 | `n_z=189, n_con=293` 恒定 $P$ + 固定 CSC 原地更新；展示 `1.80 ms` 均值 / `4.68 ms` P99（`213.7 Hz`） | `fig08_solver_latency_boxplot.png` + `fig10_casadi_vs_osqp_equivalence.png` | 1–2 步 SQP 精度损失多少？踩过什么 OSQP 数值坑？（Q16, Q19, Q20） |
| **P6** | 1,200 次公平蒙特卡洛消融 | 展示 S1 降 81.6%、S2/S3/S4 全工况 `0.0%` 碰撞 / `100%` 可行；逐层拆解 ESO / Soft D-CBF / Safety Filter 贡献 | `fig03_s2_slip_corridor_feasibility.png` + `fig04_s3_dynamic_avoidance_snapshots.png` + `fig06_monte_carlo_ablation_overview.png` | 为什么 LQR RMSE 只有 18 cm？为什么 PID+APF S3 也 0 碰撞？（Q3, Q22, Q23） |
| **P7** | MuJoCo 3D 物理引擎跨模型验证 | 打破“自导自演”质疑：$\mu=0.24$ + `4.5 N` 推力 + `+1.5 kg` 负载下双轨迹零碰撞、侧滑窗 RMSE `0.13 cm`（10× 领先）、`r=0.9815` | `fig09_mujoco_physics_validation.png` + `phase2_mujoco_results.json` 精简表 | 为什么不用 $\mu=0.18$？（手算 $\mu m g$ 物理牵引极限！Q24） |
| **P8** | ROS 2 Jazzy 实时闭环与延迟排雷 | 零代码分叉双速率部署（50.1–50.3 Hz `/cmd_vel`、`100%` 可行）；展示异步延迟诱发画龙极限环（Case 09）修复前后对比与 8 组 RViz2 录屏 | `ros2_delay_limit_cycle_{before,after}.png` + `rviz2_8scenarios_contact_sheet.png` + `outputs/video/*.mp4`（T3 实车预留位） | 实车跑过吗？ROS 2 多节点延迟怎么处理？`S3 Noisy` 为何出现 `-1.9 cm`？（Q26–Q30） |

---

## 5. 复试防穿帮红线自检清单（6 条必背）

1. **绝不隐瞒或美化 `LTV-LQR` 与 `PID+APF` 的数字**：`LTV-LQR` 在 S2/S3/S4 上 RMSE 仅 `18–21 cm` 是因为它**无避障模块、100% 穿障撞车**；`PID+APF` 在 S2/S3 虽然 0 碰撞，但被势场暴力弹飞（RMSE `188.66 / 148.88 cm`）且在 S4 撞车 `6.0%`。主动解释清楚，立刻显得科研功底扎实。
2. **区分“2,000 步单核压测 P99 (`4.68 ms`)”与“S4 极端 4 动障 50 种子均值 P99 (`8.23 ms`)”**：两个数字出处不同（前者 `solver_profile_summary.csv`，后者 `ablation_summary.csv`），均远低于 20 Hz（`50 ms`）乃至 50 Hz（`20 ms`）实时上限，绝不混报。
3. **说清 S2/S3/S4 的 SS-RMSE 为何比 S1（`3.48 cm`）大**：有障工况是相对“未避障名义 8 字轨迹”统计，绕障本身必须临时偏离 `0.4–1.0 m`，属于安全优先的合理绕行代价。
4. **绝不编造“真车已经跑通”，也如实说明 Ubuntu 8 组实测的感知边界**：坦诚汇报“Phase 1–2 算法与 MuJoCo 3D 物理闭环已冻结，Ubuntu 24.04 + ROS 2 Jazzy 8 组实时 RViz2 闭环与 23/23 单测已全部跑通并录屏归档，实体 T3 硬件场地实验暂缓待后续条件具备上电”。同时注意 `ros2_8scenarios_summary.csv` 中 7/8 组保持严格正净距（`+3.7` 至 `+11.0 cm`），仅 `S3 Noisy` 在 0.4 s 黑屏叠加 `15 mm` 障碍噪点与 `11.4 mm` 轨迹抖动时出现 `-1.9 cm` 估计净距微侵，绝不笼统宣称 8 组全正。
5. **白板推导切记口径一致**：代码里用的是**当前步滤波型（Current-Step Filtering）离散 LESO**（增益 $l_1=1-\beta^2,\, l_2=(1-\beta)(1-a\beta)/g$，极点 $\{a\beta, \beta\}$）而非连续型 $2\omega_o, \omega_o^2$；D-CBF 用的是**初始精确非线性锚定单侧约束**而非双侧线性化。
6. **只讲真踩过的坑**：复试最容易露馅的是瞎编调试经历。直接用 [debugging_journal.md](debugging_journal.md) 里的 **9 个真实排雷案例**（OSQP Ruiz 缩放与条件数、两段式 D-CBF 负右端穿障、MuJoCo $\mu m g$ 物理极限、Phase 3 差分测速放噪 42×、双速率二次限斜率滞后，以及 Ubuntu 多节点异步延迟极限环 Case 09），每个都有仓库代码、对比图和量化数据背书。
