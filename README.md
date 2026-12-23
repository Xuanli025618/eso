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
└── outputs/             # 实验图表与轨迹动画输出
```

## 快速开始（Windows / Ubuntu 24.04 通用）

```powershell
# 1. 安装依赖（已使用 uv 创建 Python 3.12 虚拟环境）
uv pip install --python .venv\Scripts\python.exe -e .

# 2. 运行 Phase 1 自动化测试
.venv\Scripts\python.exe -m pytest -v

# 3. 运行 Phase 1 基线对比仿真（PID vs LTV-LQR vs Pure-NMPC）并生成对比图与动画
.venv\Scripts\python.exe benchmarks\run_phase1_demo.py
```

## 阶段进度
- [x] **Phase 1**：工程初始化、差速模型与 MuJoCo 场景、PID / LTV-LQR / Pure-NMPC 基线对比
- [ ] **Phase 2**：离散 ESO 抗扰（含非匹配侧滑前馈）+ 软松弛 D-CBF + OSQP 实时加速（<5 ms）+ 5 算法蒙特卡洛消融
- [ ] **Phase 3**：ROS 2 Jazzy 与 T3 实车 Sim2Real 闭环
- [ ] **Phase 4**：Git 封存归档与 STAR 复试防穿帮资料整理
