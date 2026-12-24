# 复杂干扰下移动机器人轨迹跟踪与动态避障的实时预测控制设计与实现

*Real-Time Predictive Control for Trajectory Tracking and Dynamic Obstacle Avoidance of Mobile Robots under Complex Disturbances*

## 项目结构

```text
eso-cbf-nmpc-robot/
├── sim_core/            # 差速机器人运动学/动力学模型、参考轨迹、MuJoCo 物理仿真场景
├── controllers/         # 基线控制器（PID / LTV-LQR / Pure-NMPC）与核心控制器（ESO / D-CBF / OSQP LTV-MPC）
├── benchmarks/          # 消融对比脚本与 IEEE 风格可视化出图
├── tests/               # 自动化单元测试（模型精度、稳定性、安全约束、实时性）
├── docs/                # 边干边学数学推导笔记、STAR 复试文档、踩坑手记
├── AGENTS.md            # 项目级协作与调试红线（跨对话自动加载）
├── PROJECT_STATE.md     # 动态交接班日志（冻结指标、排雷清单、下一步待办）
├── ros2_ws/             # Phase 3 ROS 2 Jazzy 功能包（纯 Python 核心层 + 3 个薄节点 + RViz2/launch/CycloneDDS）
└── outputs/             # 按实验分目录，内部统一按 tables / data / figures / animations 分离
    ├── phase1_baselines/
    ├── phase2_frozen/
    ├── phase3_ros2_ubuntu/  # Ubuntu 24.04 + ROS 2 Jazzy 8 组实时闭环实测图与汇总 CSV
    └── video/               # 8 段 Ubuntu RViz2 实况录屏（S1–S4 × clean/noisy MP4）
```

## 快速开始（Windows / Ubuntu 24.04 通用）

```powershell
# 1. 安装依赖（已使用 uv 创建 Python 3.12 虚拟环境）
uv pip install --python .venv\Scripts\python.exe -e .

# 2. 运行全部自动化测试（Phase 1 + Phase 2 + Phase 3，共 23 项，含 50 种子零碰撞与脏数据 Sim2Real 压测）
.venv\Scripts\python.exe -m pytest -v

# 3. 运行 Phase 1 基线对比仿真（输出至 outputs/phase1_baselines/{figures,animations}/）
.venv\Scripts\python.exe benchmarks\run_phase1_demo.py

# 4. 运行 Phase 2 基准（默认输出至 outputs/phase2_frozen/；新实验可加 --exp-name <实验名> 避免覆盖）
.venv\Scripts\python.exe benchmarks\profile_solver.py
.venv\Scripts\python.exe benchmarks\run_phase2_mujoco.py
.venv\Scripts\python.exe benchmarks\run_ablation.py --trials 50 --workers 4
.venv\Scripts\python.exe benchmarks\plot_ieee_figures.py --skip-gif  # 默认仅出 300 DPI PNG；需论文矢量图时加 --export-pdf

# 5. L1 秒级单点调试示例（只跑指定场景和失败种子，不跑全量）
.venv\Scripts\python.exe benchmarks\run_ablation.py --exp-name debug_tmp --scenarios S3_dynamic_crossing --seeds 31 44 --controllers eso_cbf_mpc_osqp --skip-pareto --skip-canonical
```

## 阶段进度
- [x] **Phase 1**：工程初始化、差速模型与 MuJoCo 场景、PID / LTV-LQR / Pure-NMPC 基线对比
- [x] **Phase 2**：离散 ESO 抗扰（含非匹配侧滑前馈）+ 初始锚定软 D-CBF + OSQP 实时加速（P99 < 5 ms）+ 双层非线性安全滤波 + 6 算法 × 4 工况 × 50 种子消融 & 10 张 IEEE 图 & MuJoCo 3D 闭环（已冻结）
- [x] **Phase 3（Ubuntu 24.04 + ROS 2 Jazzy 全链路实测完成）**：ROS 2 Jazzy 功能包 `eso_cbf_nmpc_ros2`、ArUco/EKF 抗野值融合、Alpha-Beta 动障追踪、Smith 预测延迟补偿、双速率安全看门狗、8 组 RViz2 实时闭环录屏（`outputs/video/`）、对比诊断图（`outputs/phase3_ros2_ubuntu/`）与实车标定手册（实体 T3 硬件实测暂缓预留）
- [x] **Phase 4（已收官）**：考研复试 STAR 工具包（[star_interview_kit.md](docs/star_interview_kit.md)）、30 道教授深挖问答（[professor_qa_30.md](docs/professor_qa_30.md)）、毕设论文提纲与资产映射（[thesis_outline.md](docs/thesis_outline.md)）、工程排雷手记（[debugging_journal.md](docs/debugging_journal.md)）及 10 张 IEEE 矢量 PDF 图本地批量导出
