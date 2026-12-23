# Phase 1 边干边学：核心数学推导与复试白板防御笔记

> **对应代码**：`sim_core/robot_model.py`、`sim_core/trajectories.py`、`controllers/baselines.py`  
> **学习原则（防完美主义）**：你不需要把《现代控制理论》和《凸优化》从头啃完。把下面 **4 组公式** 推一遍、对照代码看懂每一行，Phase 1 的数学底盘就已经超过 90% 的考研复试竞争者。

---

## 1. 差速机器人运动学、非完整约束与“匹配 / 非匹配”扰动

### 1.1 标准 3 维运动学模型（名义无打滑）
设机器人在世界坐标系下的位姿为 $x = [p_x,\, p_y,\, \theta]^\top$，控制输入为线速度与角速度 $u = [v,\, \omega]^\top$：

$$\dot{p}_x = v \cos\theta, \qquad \dot{p}_y = v \sin\theta, \qquad \dot{\theta} = \omega$$

- **左右轮转速换算（底层 STM32 与 MuJoCo 共用）**：设轮距为 $L = 0.24\text{ m}$，轮半径为 $r = 0.04\text{ m}$：
  $$\omega_L = \frac{v - \frac{L}{2}\omega}{r}, \qquad \omega_R = \frac{v + \frac{L}{2}\omega}{r}$$
- **非完整约束（Nonholonomic Constraint）**：无侧滑时，机器人横向速度恒为零：
  $$-\dot{p}_x \sin\theta + \dot{p}_y \cos\theta = 0$$
  **直观理解**：就像汽车不能直接横着蟹行平移，侧偏必须通过“前进 + 转向”的耦合动作来消除。

### 1.2 真实物理世界的 5 维扰动动力学模型（`perturbed_dynamic_rhs`）
实车（T3 小车）并不是发一个 $v_{\text{cmd}}$ 瞬间就能达到，而是经过 STM32 底层轮速 PID 闭环（近似一阶惯性 $\tau_v, \tau_\omega \approx 0.08\text{ s}$），同时会遇到地面摩擦变化、载重增加、外推力与轮胎侧滑：

$$\begin{aligned}
\dot{p}_x &= v \cos\theta - d_y \sin\theta \\
\dot{p}_y &= v \sin\theta + d_y \cos\theta \\
\dot{\theta} &= \omega \\
\dot{v} &= \frac{v_{\text{cmd}} - v}{\tau_v} + d_v \\
\dot{\omega} &= \frac{\omega_{\text{cmd}} - \omega}{\tau_\omega} + d_\omega
\end{aligned}$$

- **匹配扰动（Matched Disturbance）** $d_v, d_\omega$：与控制量 $v_{\text{cmd}}, \omega_{\text{cmd}}$ 处在同一通道，物理上对应**斜坡/地毯阻力、突增矿泉水负载、左右轮摩擦不对称**。
- **非匹配扰动（Unmatched Disturbance）** $d_y$：作用在体坐标系横向，**没有直接的横向电机可以抵消**，物理上对应**光滑瓷砖侧滑或侧面被人轻推**。这是 Phase 2 必须把 $\hat{d}_y$ 显式放进 MPC 预测模型提前打角抵消的根本原因！

---

## 2. 体坐标系误差变换与 Kanayama 李雅普诺夫稳定证明（PID 基线）

直接用世界坐标误差 $(x_r - x,\, y_r - y)$ 调参很别扭——机器人朝向变了，“前后误差”和“左右偏航”就混在一起了。因此用旋转矩阵 $R(\theta)^\top$ 把误差转到**机器人自身的车体坐标系**（`body_frame_error`）：

$$\begin{bmatrix} e_x \\ e_y \\ e_\theta \end{bmatrix} = \begin{bmatrix} \cos\theta & \sin\theta & 0 \\ -\sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x_r - p_x \\ y_r - p_y \\ \operatorname{wrap}(\theta_r - \theta) \end{bmatrix}$$

- $e_x > 0$：目标点在车头**正前方**（该加速）；
- $e_y > 0$：目标点在车体**正左侧**（该左转）；
- $e_\theta = \operatorname{wrap}(\theta_r - \theta) \in [-\pi, \pi)$：航向角误差。

对上式求导，利用 $\dot{p}_x = v\cos\theta,\, \dot{p}_y = v\sin\theta$ 化简，可得经典误差动力学：

$$\dot{e}_x = \omega e_y - v + v_r \cos e_\theta, \qquad \dot{e}_y = -\omega e_x + v_r \sin e_\theta, \qquad \dot{e}_\theta = \omega_r - \omega$$

取 Kanayama（ICRA 1990）非线性反馈控制律（不含积分项时）：

$$v = v_r \cos e_\theta + k_x e_x, \qquad \omega = \omega_r + v_r \big(k_y e_y + k_\theta \sin e_\theta\big)$$

构造李雅普诺夫函数 $V = \frac{1}{2}(e_x^2 + e_y^2) + \frac{1 - \cos e_\theta}{k_y} \ge 0$，求导立得：

$$\dot{V} = -k_x e_x^2 - \frac{v_r k_\theta}{k_y} \sin^2 e_\theta \le 0 \quad (v_r > 0,\, k_x, k_y, k_\theta > 0)$$

> **复试加分点**：连你的“PID 基线”都是带前馈和李雅普诺夫理论背书的强基线，不是故意调烂来衬托 MPC 的稻草人！

---

## 3. 离散 LTV-LQR 与“零速不可控”高频复试考点

在平衡点 $e = 0$、$\delta u = [v - v_r,\, \omega - \omega_r]^\top$ 附近对上面的误差方程一阶线性化（忽略二阶小量 $\omega e_y \approx \omega_r e_y$, $\sin e_\theta \approx e_\theta$, $\cos e_\theta \approx 1$）：

$$\dot{e} = \underbrace{\begin{bmatrix} 0 & \omega_r & 0 \\ -\omega_r & 0 & v_r \\ 0 & 0 & 0 \end{bmatrix}}_{A_c} e + \underbrace{\begin{bmatrix} -1 & 0 \\ 0 & 0 \\ 0 & -1 \end{bmatrix}}_{B_c} \delta u$$

1. **为什么当 $v_r = 0$ 时线性系统不可控？（导师最爱问！）**
   当 $v_r = 0$ 且 $\omega_r = 0$ 时，能控性矩阵 $[B_c,\, A_c B_c,\, A_c^2 B_c]$ 的第 2 行全为 0，秩从 3 掉到 2！物理直觉极简单：**原地不动时，无论怎么转方向盘，都无法产生横向位移去消除 $e_y$**。这就是 `LTVLQRController` 中对 $|v_r| < 0.05$ 做线性化下限保护的数学依据。
2. **精确离散化与 DARE 求解**：
   代码中使用增广矩阵指数 $\exp\!\left(\begin{bmatrix} A_c & B_c \\ 0 & 0 \end{bmatrix}\Delta t\right)$ 精确求得 $(A_d, B_d)$，再用 `scipy.linalg.solve_discrete_are` 求解离散代数黎卡提方程得到 $P$，反馈增益为：
   $$K = (R + B_d^\top P B_d)^{-1} B_d^\top P A_d, \qquad u = u_r - K e$$
3. **LQR 的天然局限**：LQR 是**无约束**解析解（只能事后硬截幅 `clip`），无法在优化内部显式考虑避障约束，也没有对未知扰动 $d$ 的在线补偿能力。

---

## 4. Pure-NMPC（多重打靶 + 航向解包裹）与 Phase 2 动机

`PureNMPCController` 在每个控制周期 $\Delta t = 0.05\text{ s}$ 向前预测 $N = 20$ 步（展望未来 $1.0\text{ s}$），求解有限时域非线性规划：

$$\min_{X_{0:N},\, U_{0:N-1}} \sum_{k=0}^{N-1} \Big( \|x_k - x_{r,k}\|_Q^2 + \|u_k - u_{r,k}\|_R^2 + \|\Delta u_k\|_{R_\Delta}^2 \Big) + \|x_N - x_{r,N}\|_{Q_f}^2$$

受限于多重打靶动力学连续约束 $x_{k+1} = F_{\text{RK4}}(x_k, u_k, \Delta t)$、速度幅值约束和加速度约束 $|\Delta u_k| \le a_{\max}\Delta t$。

### 两个你必须懂的工程细节（防穿帮！）
1. **多重打靶（Multiple Shooting） vs 单打靶（Single Shooting）**：
   我们把未来状态 $X_{0:N}$ 和控制 $U_{0:N-1}$ 同时作为决策变量，每步用等式约束缝合。相比只优化 $U$ 的单打靶，它的雅可比矩阵高度稀疏、数值条件数好得多，且天然支持**移位热启动（Shift Warm-Start）**。
2. **$\pm\pi$ 航向角跳变陷阱**：
   若参考航向角从 $+3.13\text{ rad}$ 跳到 $-3.13\text{ rad}$，直接算 $(\theta_k - \theta_{r,k})^2$ 会产生 $(2\pi)^2 \approx 39.5$ 的假巨额惩罚，导致机器人原地乱转！我们的做法是在每步求解前，以当前机器人航向 $\theta_0$ 为基准对参考序列 `ref_poses[:, 2]` 做连续解包裹（`_unwrap_ref_headings`），彻底消除跳变。

---

## 5. Phase 1 闭卷自检 5 题（答得出来就说明你真吃透了！）
1. 差速机器人为什么不能横向平移？数学上怎么写它的非完整约束？
2. 为什么体坐标系误差下，$v_r = 0$ 会导致线性化系统丧失能控性？
3. 在 `PureNMPCController` 里，为什么要把参考航向角先做连续解包裹再喂给 CasADi？
4. 跑完 `benchmarks/run_phase1_demo.py` 后，为什么在无扰动时 Pure-NMPC 跟踪极准，但在出现外阻力/侧滑后也会产生明显稳态误差？
5. 观察 `outputs/phase1_baselines/figures/phase1_baseline_comparison.png` 右下角的 P99 耗时：为什么 `Pure-NMPC (CasADi + IPOPT)` 不能直接上 50 Hz 实车，这如何自然引出我们 Phase 2 的 **ESO 抗扰 + OSQP 凸线性化加速**？
