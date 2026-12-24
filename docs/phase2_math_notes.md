# Phase 2 数学推导：离散 LESO 抗扰、鲁棒软 D-CBF 与稀疏 OSQP 实时加速

> **对应代码**：`controllers/eso_observer.py`、`controllers/eso_cbf_nmpc_casadi.py`、`controllers/eso_cbf_ltv_mpc_osqp.py`  
> **内容概览**：针对 Phase 1 暴露的扰动稳态偏移、硬避障递归不可行与 IPOPT 求解耗时瓶颈，系统推导精确 ZOH 离散 LESO、非匹配侧滑蟹行补偿、初始精确非线性锚定全局软 D-CBF 与零重建稀疏 OSQP 双层安全滤波的完整数学体系。

---

## 1. 模型辅助离散 LESO（同时估计匹配与非匹配扰动）

回顾 Phase 1 的 5 维物理动力学（T3 差速小车参数：$\tau_v = \tau_\omega = 0.08\text{ s}$，控制周期 $\Delta t = 0.05\text{ s}$）：

$$\dot{p}_x = v\cos\theta - d_y\sin\theta, \quad \dot{p}_y = v\sin\theta + d_y\cos\theta, \quad \dot{\theta} = \omega$$

$$\dot{v} = \frac{v_{\text{cmd}} - v}{\tau_v} + d_v, \qquad \dot{\omega} = \frac{\omega_{\text{cmd}} - \omega}{\tau_\omega} + d_\omega$$

我们要在线估计 3 维集总扰动 $\hat{d} = [\hat{d}_v,\, \hat{d}_\omega,\, \hat{d}_y]^\top$，其中 $d_v, d_\omega$ 是**匹配扰动**（阻力/负载/偏摩），$d_y$ 是体坐标系横向的**非匹配侧滑扰动**。

### 1.1 速度内环的精确零阶保持（ZOH）离散化
对线速度与角速度通道，两者具有完全相同的一阶惯性结构（以 $y \in \{v,\omega\}$、$u \in \{v_{\text{cmd}},\omega_{\text{cmd}}\}$、$d \in \{d_v,d_\omega\}$、$\tau \in \{\tau_v,\tau_\omega\}$ 统一记之）：

$$\dot{y}(t) = -\frac{1}{\tau} y(t) + \frac{1}{\tau} u(t) + d(t)$$

在采样区间 $[k\Delta t,\, (k+1)\Delta t)$ 内，$u(t)\equiv u_k$、$d(t)\equiv d_k$ 保持常值（ZOH）。由一阶线性微分方程常数变易法直接积分：

$$y_{k+1} = e^{-\Delta t/\tau} y_k + \left(\int_0^{\Delta t} e^{-s/\tau}\, ds\right)\!\left(\frac{1}{\tau} u_k + d_k\right)$$

利用 $\int_0^{\Delta t} e^{-s/\tau}\,ds = \tau(1 - e^{-\Delta t/\tau})$，定义三个精确离散系数（对应 `DiscreteLESO.__init__` 中的 `_a_v, _b_v, _g_v`）：

$$a = e^{-\Delta t/\tau}, \qquad b = 1 - a, \qquad g = \tau(1 - a)$$

即得精确离散状态方程：

$$y_{k+1} = a y_k + b u_k + g d_k$$

> **直观数值感知（T3 小车）**：$\Delta t = 0.05\text{ s},\, \tau = 0.08\text{ s}$ 时，$a = e^{-0.625} \approx 0.5353$，$b \approx 0.4647$，$g \approx 0.0372\text{ s}$。相比粗暴的欧拉法 $y_{k+1} \approx (1 - \Delta t/\tau)y_k + (\Delta t/\tau)u_k$（当 $\Delta t$ 接近 $\tau$ 时会产生严重相位和幅值畸变），精确 ZOH 零离散误差，把已知的 STM32 底层惯性动力学充分利用起来，这就是 **Model-Assisted（模型辅助）ESO** 的含义。

### 1.2 统一当前步滤波 ESO（Current-Step Filtering ESO）与极点严格稳定证明
将缓变扰动扩张为新状态 $\xi_k = [y_k,\, d_k]^\top$，增广系统为：

$$\xi_{k+1} = \underbrace{\begin{bmatrix} a & g \\ 0 & 1 \end{bmatrix}}_{A}\xi_k + \underbrace{\begin{bmatrix} b \\ 0 \end{bmatrix}}_{B} u_k + \begin{bmatrix} 0 \\ \Delta d_k \end{bmatrix}, \qquad y_k = \underbrace{\begin{bmatrix} 1 & 0 \end{bmatrix}}_{C}\xi_k$$

代码采用**预测-校正（Current-Step Filtering）结构**，拿到本步测量 $y_k$ 后立刻校正，比纯一步预测型 ESO 少一拍延迟：

1. **先验预测**：$\bar{\xi}_k = A\hat{\xi}_{k-1} + B u_{k-1}$，即 $\bar{y}_k = a\hat{y}_{k-1} + b u_{k-1} + g\hat{d}_{k-1}$；
2. **新息校正**：令新息 $e_k = y_k - \bar{y}_k$，取观测器增益 $L_c = [l_1,\, l_2]^\top$：
   $$\hat{\xi}_k = \bar{\xi}_k + L_c (y_k - C\bar{\xi}_k) \iff \begin{cases} \hat{y}_k = \bar{y}_k + l_1 e_k \\ \hat{d}_k = \hat{d}_{k-1} + l_2 e_k \end{cases}$$

**核心定理（统一带宽参数化与全带宽绝对稳定证明）**：  
引入单一带宽旋钮 $\omega_o > 0$，令离散极点 $\beta = e^{-\omega_o \Delta t} \in (0, 1)$，取增益：

$$l_1 = 1 - \beta^2, \qquad l_2 = \frac{(1 - \beta)(1 - a\beta)}{g}$$

下面证明：在常值扰动下（$\Delta d_k = 0$），估计误差 $\tilde{\xi}_k = \xi_k - \hat{\xi}_k$ 的转移矩阵 $F = (I - L_c C) A$ 的特征值精确为 $\{a\beta,\, \beta\}$。

**白板 5 行证明**：
1. 误差递推：$\tilde{\xi}_k = \xi_k - \bar{\xi}_k - L_c C(\xi_k - \bar{\xi}_k) = (I - L_c C)(\xi_k - \bar{\xi}_k) = (I - L_c C) A \tilde{\xi}_{k-1}$。
2. 展开误差转移矩阵 $F = (I - L_c C) A$：
   $$F = \begin{bmatrix} 1 - l_1 & 0 \\ -l_2 & 1 \end{bmatrix}\begin{bmatrix} a & g \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} a(1 - l_1) & g(1 - l_1) \\ -a l_2 & 1 - g l_2 \end{bmatrix}$$
3. 计算行列式（$l_2$ 项神奇消去！）：
   $$\det(F) = a(1 - l_1)(1 - g l_2) + a g l_2(1 - l_1) = a(1 - l_1) = a\beta^2 = (a\beta)\cdot \beta$$
4. 计算迹：
   $$\operatorname{tr}(F) = a(1 - l_1) + 1 - g l_2 = a\beta^2 + 1 - (1 - \beta)(1 - a\beta) = a\beta + \beta$$
5. 特征多项式直接因式分解：
   $$\det(\lambda I - F) = \lambda^2 - (a\beta + \beta)\lambda + (a\beta)\beta = (\lambda - a\beta)(\lambda - \beta) = 0$$

因此特征值精确为：

$$\lambda_1 = a\beta = e^{-(\omega_o + 1/\tau)\Delta t}, \qquad \lambda_2 = \beta = e^{-\omega_o \Delta t}$$

**这一公式的两大“神级”性质**：
- **彻底消灭欧拉离散不稳定**：对**任意** $\omega_o > 0$ 和 $\Delta t > 0$，恒有 $0 < a\beta \le \beta < 1$（实正极点严格落在单位圆内部，零振荡、永不发散）。对比直接对连续 ESO 做前向欧拉离散（极点在 $1 - \omega_o\Delta t$）：在 $\Delta t = 0.05\text{ s}$ 下，欧拉法超过 $\omega_o = 20\text{ rad/s}$ 就开始负实轴高频振铃，超过 $40\text{ rad/s}$ 直接爆炸发散；而我们的离散极点配置法可以放心拉高带宽。
- **无缝退化到横向侧滑通道**：横向位移满足纯积分关系 $\dot{p}_\perp = d_y$（相当于时间常数 $\tau \to \infty$），取极限 $a = e^{-\Delta t/\tau} \to 1$、$g = \tau(1 - e^{-\Delta t/\tau}) \to \Delta t$，上式自动退化为：
  $$l_{p1} = 1 - \beta_{\text{lat}}^2, \qquad l_{p2} = \frac{(1 - \beta_{\text{lat}})^2}{\Delta t}$$
  对应二重极点 $\{\beta_{\text{lat}},\, \beta_{\text{lat}}\}$，与 `eso_observer.py` 第 89–91 行完全一致！

### 1.3 2D 中点运动学新息投影：在 8 字急弯中纯净解耦侧滑 $d_y$
怎么从世界坐标测量 $\mathbf{p}_k^{\text{meas}} = [p_{x,k}, p_{y,k}]^\top$ 里抠出体坐标系横向侧滑 $d_y$？

如果图省事用上一步航向 $\theta_{k-1}$ 做前向欧拉预测 $\bar{\mathbf{p}}_k = \hat{\mathbf{p}}_{k-1} + \Delta t\, v \mathbf{e}_\parallel(\theta_{k-1})$，在 8 字轨迹大曲率转弯时（比如 $v = 0.8\text{ m/s},\, \omega = 1.5\text{ rad/s}$），真实圆弧弦线方向相对起点的切线偏转了 $\frac{1}{2}\omega\Delta t$，会凭空产生一个大小为 $\frac{1}{2}v\omega\Delta t \approx 0.03\text{ m/s}$ 的**假侧滑误差**！

**代码中的解法（`eso_observer.py` 第 158–175 行）**：采用**中点航向 + 正交基投影**：
1. 计算区间中点航向（注意先用 `wrap_angle` 处理 $\pm\pi$ 跨越）与中点线速度：
   $$\Delta\theta_k = \operatorname{wrap}(\theta_k - \theta_{k-1}), \qquad \bar{\theta}_k = \operatorname{wrap}\!\left(\theta_{k-1} + \tfrac{1}{2}\Delta\theta_k\right), \qquad \bar{v}_k = \frac{\hat{v}_{k-1} + \hat{v}_k}{2}$$
   几何上，圆弧的**弦向量与中点处的切向量严格平行**，瞬间消灭转弯引起的横向几何漏差！
2. 在中点航向 $\bar{\theta}_k$ 处构造正交单位基：
   $$\mathbf{e}_\parallel(\bar{\theta}_k) = \begin{bmatrix} \cos\bar{\theta}_k \\ \sin\bar{\theta}_k \end{bmatrix}, \qquad \mathbf{e}_\perp(\bar{\theta}_k) = \begin{bmatrix} -\sin\bar{\theta}_k \\ \cos\bar{\theta}_k \end{bmatrix}$$
3. 做 2D 中点预测并计算位置新息，再向体坐标系法向 $\mathbf{e}_\perp(\bar{\theta}_k)$ 投影：
   $$\bar{\mathbf{p}}_k = \hat{\mathbf{p}}_{k-1} + \Delta t\Big(\bar{v}_k\,\mathbf{e}_\parallel(\bar{\theta}_k) + \hat{d}_{y,k-1}\,\mathbf{e}_\perp(\bar{\theta}_k)\Big)$$
   $$\mathbf{e}_{p,k} = \mathbf{p}_k^{\text{meas}} - \bar{\mathbf{p}}_k, \qquad e_{\text{lat},k} = \mathbf{e}_{p,k}^\top \mathbf{e}_\perp(\bar{\theta}_k)$$
   $$\hat{\mathbf{p}}_k = \bar{\mathbf{p}}_k + l_{p1}\mathbf{e}_{p,k}, \qquad \hat{d}_{y,k} = \operatorname{clip}\!\big(\hat{d}_{y,k-1} + l_{p2} e_{\text{lat},k},\; -d_{y,\max},\; d_{y,\max}\big)$$

因为 $\mathbf{e}_\parallel \perp \mathbf{e}_\perp$，哪怕纵向里程计仍有微小残差，投影后也能被正交滤除，让 $\hat{d}_y$ 在 8 字急弯中依然干干净净。

### 1.4 带宽 $\omega_o$ 的“噪声 vs 跟踪”帕累托权衡与自适应鲁棒安全裕度 $\delta_{\text{margin}}$
1. **带宽 $\omega_o$ 权衡（Pareto Trade-off）**：
   - **扰动跟踪滞后**：当扰动以斜率 $\dot{d}$ 变化时，稳态估计滞后量级为 $|\tilde{d}_{ss}| \approx \frac{2|\dot{d}|}{\omega_o}$（$\omega_o$ 越大，收敛越快，调节时间 $t_s \approx 3/\omega_o$；默认 $\omega_o = 16\text{ rad/s}$ 时，$\beta \approx 0.449$，只需 3～4 拍即约 $0.19\text{ s}$ 就锁定突变扰动）。
   - **测量噪声放大**：高频噪声通过校正增益 $l_2$ 注入扰动估计；当 $\omega_o\Delta t$ 较小时，单步噪声增益幅值 $l_{p2} = (1-\beta)^2/\Delta t \approx \omega_o^2 \Delta t$（按 $\omega_o^2$ 放大），而由离散李雅普诺夫方程可验证，白噪声激励下 $\hat{d}_y$ 的闭环稳态方差随带宽按 **$\omega_o^3$ 立方级**增长（标准差 $\propto \omega_o^{1.5}$）！因此 $\omega_o$ 绝不是越大越好，需要在“抗突变响应速度”与“控制抖振抑制”间取折中（必要时可配合一阶低通 `lpf_alpha` 与幅值限幅 `d_bounds = (5.0, 7.0, 1.0)`）。
2. **快攻慢放（Fast-Attack / Slow-Decay）自适应 Robust D-CBF 安全裕度**：  
   突遇外力踹一脚或踩上油渍的头 0.15 秒，ESO 还没完全锁定，存在瞬态估计误差 $\tilde{d}$。直接把新息除以精确离散输入增益，还原出物理量纲的扰动估计误差下界，合成无量纲误差范数（`eso_observer.py` 第 183–200 行）：
   $$e_{d,k} = \sqrt{\left(\frac{|e_{v,k}|/g_v}{1.0}\right)^2 + \left(\frac{|e_{\omega,k}|/g_\omega}{1.5}\right)^2 + \left(\frac{|e_{\text{lat},k}|/\Delta t}{0.14}\right)^2}$$
   再经过类似音频压缩器的**快攻慢放包络滤波**：
   $$\bar{e}_{d,k} = \begin{cases} 0.25\,\bar{e}_{d,k-1} + 0.75\,e_{d,k}, & e_{d,k} > \bar{e}_{d,k-1} \quad \text{（快攻：突遇扰动瞬间立刻撑大安全圈）} \\ 0.84\,\bar{e}_{d,k-1} + 0.16\,e_{d,k}, & e_{d,k} \le \bar{e}_{d,k-1} \quad \text{（慢放：ESO 锁定后平滑回落，不抖振）} \end{cases}$$
   最终输出动态安全裕度（带 $0.40$ 死区过滤常规测量噪声）：
   $$\delta_{\text{margin}}(\bar{e}_{d,k}) = \operatorname{clip}\!\Big(\delta_{\min} + k_m \max(\bar{e}_{d,k} - 0.40,\, 0),\; \delta_{\min},\; \delta_{\max}\Big)$$
   （冻结版 OSQP 控制器默认 $\delta_{\min} = 0.08\text{ m},\, \delta_{\max} = 0.14\text{ m},\, k_m = 0.035\text{ m}$）。这就把 **ESO 暂态不确定性** 与 **D-CBF 障碍物膨胀半径** 从理论上闭环联动起来了！

---

## 2. 非匹配侧滑的 Offset-Free MPC 目标修正（直角三角形蟹行几何）

> **核心难点**：差速机器人受非完整约束无法直接横向平移，即使 ESO 精确估计出横向侧滑 $d_y$，系统也没有横向执行器直接抵消，如何实现零稳态位置跟踪误差？

**一句话直觉**：就像**侧风降落的客机**或**横渡急流的小船**——船没有侧推器，只要把船头**迎着水流斜打一个“蟹行角（Crabbing Angle）”**，用前进推力的横向分量去顶住侧向水流，船就能沿着正对岸的直线零偏航驶过去！

### 2.1 三行精确几何推导（`compute_disturbance_compensated_target`）
设参考轨迹在 $k$ 步要求地面速度沿切向 $\theta_r$ 为 $v_r$、法向为 $0$。若机器人车头相对参考航向偏转一个蟹行角 $\Delta\theta_{\text{crab}} = \theta - \theta_r$，把机器人真实的地面合速度 $[v\cos\theta - d_y\sin\theta,\; v\sin\theta + d_y\cos\theta]^\top$ 旋转投影到参考切向/法向坐标系中，零误差跟踪条件为：

$$\begin{cases}
v\cos(\Delta\theta_{\text{crab}}) - d_y\sin(\Delta\theta_{\text{crab}}) = v_r & \text{（切向速度严格匹配）} \\
v\sin(\Delta\theta_{\text{crab}}) + d_y\cos(\Delta\theta_{\text{crab}}) = 0 & \text{（法向侧偏速度归零）}
\end{cases}$$

**3 行解出解析平衡点**（无需小角度近似！）：
1. **两式平方相加**（交叉项 $\mp 2 v d_y \sin\Delta\theta\cos\Delta\theta$ 精确抵消）：
   $$v^2 + d_y^2 = v_r^2 \implies v_{\text{eq}} = \operatorname{sgn}(v_r)\sqrt{v_r^2 - d_y^2}$$
   （物理图像：前进速度 $v$ 与横向侧滑 $d_y$ 互相垂直，构成直角三角形的两条直角边，合速度 $v_r$ 正是斜边！）
2. **一式乘 $-\sin\Delta\theta$ 加二式乘 $\cos\Delta\theta$**：
   $$d_y(\sin^2\Delta\theta + \cos^2\Delta\theta) = -v_r\sin(\Delta\theta_{\text{crab}}) \implies \Delta\theta_{\text{crab}} = -\arcsin\!\left(\frac{d_y}{v_r}\right)$$
   - **符号验算**：设小车前进 $v_r = 0.8\text{ m/s}$，左侧滑 $d_y = +0.2\text{ m/s}$（地面把车往左拽），则 $\Delta\theta_{\text{crab}} = -\arcsin(0.25) \approx -14.5^\circ$，车头主动**向右偏 $14.5^\circ$** 迎着侧滑行驶，$v_{\text{eq}} = \sqrt{0.8^2 - 0.2^2} \approx 0.775\text{ m/s}$，合速度依然精确朝前 $0.8\text{ m/s}$、零横向漂移！
3. **匹配扰动稳态前馈**：令 5 维速度方程 $\dot{v}=0,\,\dot{\omega}=0$，得平衡点指令前馈：
   $$v_{\text{cmd,ff}} = \operatorname{clip}\!\big(v_{\text{eq}} - \tau_v \hat{d}_v,\; v_{\min},\; v_{\max}\big), \qquad \omega_{\text{cmd,ff}} = \operatorname{clip}\!\big(\omega_r - \tau_\omega \hat{d}_\omega,\; -\omega_{\max},\; \omega_{\max}\big)$$

代码中同时加入了三个工程保护（`eso_observer.py` 第 219、240 及 247–258 行）：
- 速度下限 $v_{\text{eff}} = \max(|v_r|, 0.25)$，避免低速/停车时除零；
- 最大蟹行角限幅 `max_crab_angle = 0.55 rad`（$\approx 31.5^\circ$），防止极端大侧滑 $|d_y| \ge |v_r|$ 导致 $\arcsin$ 定义域越界（此时物理上已超出非完整小车的抵消极限）；
- 兼容倒车符号 `sign_v = +1 if v_r >= 0 else -1`。

### 2.2 为什么必须“既改预测模型，又改代价目标”？（Offset-Free MPC 核心原理）
很多初学者以为只要把 $\hat{d}$ 塞进 MPC 的动力学预测方程就完事了——**这是错的！**  
如果代价函数里仍然按原参考惩罚 $Q_\theta(\theta_k - \theta_{r,k})^2 + R(u_k - u_{r,k})^2$，那么小车一旦为了抵消侧滑而保持 $\theta = \theta_r + \Delta\theta_{\text{crab}}$、或为了顶住阻力而输出 $v_{\text{cmd}} = v_{\text{eq}} - \tau_v \hat{d}_v$，代价函数就会持续产生一个“把它往 $\theta_r, u_r$ 拉回去”的梯度，最终在位置误差 $e_p$ 和姿态/控制代价之间**妥协出一个永久性的非零稳态偏移**！

通过将参考航向修正为 $\theta_{r,k}^{\text{comp}} = \operatorname{wrap}(\theta_{r,k} + \Delta\theta_{\text{crab}})$（送入 `x_ref_5[:, :3]`）、参考控制修正为 $u_{r,k}^{\text{comp}} = [v_{\text{cmd,ff}},\, \omega_{\text{cmd,ff}}]^\top$（送入 `u_ref`），系统在真实抗扰平衡点处的主要航向与控制代价梯度归零（`x_ref_5[:, 3]` 仍保留 $v_r$，因 $Q_v = 0.15 \ll Q_{xy} = 6.0$，二阶微差 $v_{\text{eq}} - v_r$ 的残余影响可忽略不计），从而在工程上实现高精度 **Offset-Free MPC**。

---

## 3. 鲁棒软离散控制障碍函数（Robust Soft D-CBF）

### 3.1 符号距离 CBF 与衰减率 $\gamma$ 的物理标定
对第 $j$ 个障碍物（预测中心 $o_{j,k}$、半径 $r_{\text{obs},j}$），包含车体半径和 ESO 自适应不确定性裕度的安全总半径为：

$$R_j = r_{\text{rob}} + r_{\text{obs},j} + \delta_{\text{margin}}(\bar{e}_d)$$

定义**符号距离（Signed-Distance）障碍函数**（CasADi 非线性版内部加 $\varepsilon = 10^{-4}$ 平滑避免零点不可导）：

$$h_j(p_k, o_{j,k}) = \|p_k - o_{j,k}\|_2 - R_j$$

安全集合为 $\mathcal{C}_j = \{p : h_j(p, o_j) \ge 0\}$。离散控制障碍函数（D-CBF）约束写作：

$$h_j(p_{k+1}, o_{j,k+1}) - h_j(p_k, o_{j,k}) \ge -\gamma\, h_j(p_k, o_{j,k}) \iff h_j(p_{k+1}, o_{j,k+1}) \ge (1 - \gamma)\, h_j(p_k, o_{j,k})$$

其中 $\gamma \in (0, 1]$ 为单步衰减率（冻结版 CasADi 与 OSQP 均统一取 `0.22`）。

- **前向不变性（Forward Invariance）**：若初始安全 $h_{j,0} \ge 0$ 且每步满足约束，递推立得 $h_{j,k} \ge (1-\gamma)^k h_{j,0} \ge 0$。它像一层指数衰减的“无形气垫”：离障碍远时允许快速接近，越靠近障碍，允许的接近速率被按比例压得越小，在接触前自动柔顺刹停或绕行。
- **$\gamma$ 的物理意义——如何跟制动距离和相对速度挂钩？**  
  将 D-CBF 写成接近速率上界：沿障碍物外法向 $\mathbf{n} = \frac{p-o}{\|p-o\|}$，小车与动态障碍物的相对接近速度为 $v_{\text{rel}} = -\mathbf{n}^\top(v_{\text{rob}} - v_{\text{obs}})$，D-CBF 强制要求：
  $$v_{\text{rel}} \approx -\frac{\Delta h}{\Delta t} \le \frac{\gamma}{\Delta t}\, h$$
  另一方面，要保证小车在最大减速度 $a_{\max}$ 下刹得住，当前净距 $h$ 必须覆盖**运动学制动距离** $d_{\text{brake}} = \frac{v_{\text{rel}}^2}{2 a_{\max}}$。把 $h \ge d_{\text{brake}}$ 与上界条件联立，立得 $\gamma$ 的物理标定尺度：
  $$\frac{\gamma}{\Delta t} \lesssim \frac{2 a_{\max}}{v_{\text{rel}}} \implies \gamma \lesssim \frac{2 a_{\max}\Delta t}{v_{\text{rel}}}$$
  **代入 T3 实车数字验算**：$a_{\max} = 1.5\text{ m/s}^2,\,\Delta t = 0.05\text{ s}$。若机器人全速 $1.0\text{ m/s}$ 接近静止障碍物，$d_{\text{brake}} = \frac{1.0^2}{2\times 1.5} \approx 0.33\text{ m}$，对应纯刹车尺度 $\gamma \approx 0.15$；又因为差速小车除纵向刹车外还能叠加横向转向规避（向心加速度 $v\omega_{\max} \approx 1.6\text{ m/s}^2$），综合能力更强，因此取 $\gamma = 0.20\text{–}0.22$ 恰好处在物理包络的黄金区间——既不会像 $\gamma \to 1$（退化为普通硬约束 $h_{k+1}\ge 0$）那样贴脸急刹，也不会像 $\gamma = 0.02$ 那样隔着三米就吓得绕大圈。

### 3.2 初始锚定 D-CBF 与柯西-施瓦茨全局保守性证明（杜绝负右端级联漏洞）
直接约束 $\|p - o\|_2 \ge R_j$ 是一个**非凸挖孔约束**，OSQP 凸二次规划无法直接求解。我们在预测展开轨迹 $\bar{p}_{k+1}$ 处构造单位法向量 $\mathbf{n}_{j,k+1}$（$\|\mathbf{n}_{j,k+1}\|_2 = 1$），定义线性化支撑半空间障碍函数：

$$\tilde{h}_j(p_{k+1}, o_{j,k+1}; \mathbf{n}_{j,k+1}) \triangleq \mathbf{n}_{j,k+1}^\top (p_{k+1} - o_{j,k+1}) - R_j$$

> **一个极容易踩的线性化隐蔽陷阱（双侧线性化负右端级联）**：如果机械地把两边都线性化写成 $\tilde{h}_{j,k+1} \ge (1-\gamma)\tilde{h}_{j,k} - s_{j,k}$，由于切向绕障时线性投影 $\tilde{h}_{j,k} \le h_{j,k}$ 是下界，当轨迹大角度弯曲时 $\tilde{h}_{j,k}$ 会变成负数，放到不等式右边反而**放宽了约束**，级联允许后续步长零松弛侵入安全圆！

**冻结版解法：精确初始障碍锚定（Exact-Anchored Global D-CBF）**。注意到当前时刻 $k=0$ 的真实非线性障碍值 $h_{j,0} = \|p_0 - o_{j,0}\|_2 - R_j$（其中 $p_0 = x_0[0:2]$）是已知精确常数！由 D-CBF 递推关系 $h_{j,k+1} \ge (1-\gamma)^{k+1} h_{j,0}$，我们在 OSQP 中直接写入稀疏线性约束（对应 `eso_cbf_ltv_mpc_osqp.py` 第 560–583 行）：

$$\mathbf{n}_{j,k+1}^\top p_{k+1} + s_{j,k} \ge \mathbf{n}_{j,k+1}^\top o_{j,k+1} + R_j + (1 - \gamma)^{k+1} h_{j,0}^{\text{eff}}$$

其中 $h_{j,0}^{\text{eff}} = \min(h_{j,0},\, 0.14)$（若 $h_{j,0} \ge 0$，防止远处障碍在窄走廊口人为垒墙；若 $h_{j,0} < 0$ 则取原值 $h_{j,0}$ 实现指数平滑撤回安全域）。移项即等价于 $\tilde{h}_{j,k+1} + s_{j,k} \ge (1-\gamma)^{k+1} h_{j,0}^{\text{eff}}$！

**定理（柯西-施瓦茨全局保守性）**：对**任意**满足 $\|\mathbf{n}_{j,k+1}\|_2 = 1$ 的单位向量和**任意**位置 $p_{k+1} \in \mathbb{R}^2$（无需假设 $p_{k+1}$ 靠近线性化点 $\bar{p}_{k+1}$！），由柯西-施瓦茨不等式：

$$\mathbf{n}_{j,k+1}^\top (p_{k+1} - o_{j,k+1}) \le \|\mathbf{n}_{j,k+1}\|_2 \|p_{k+1} - o_{j,k+1}\|_2 = \|p_{k+1} - o_{j,k+1}\|_2 \implies \tilde{h}_{j,k+1} \le h_{j,k+1}$$

只要初始安全（$h_{j,0} \ge 0$）且零松弛（$s_{j,k}=0$），上式在**全时域 $k=0,\dots,N_{\text{cbf}}-1$ 严格保证** $h_{j,k+1} \ge \tilde{h}_{j,k+1} \ge (1-\gamma)^{k+1} h_{j,0}^{\text{eff}} \ge 0$，同时把 CBF 约束矩阵的动态非零元直接减半（每行只需 2 个系数 $\mathbf{n}_{j,k+1}^\top$ 而非 4 个）！

更妙的是，这一全局保守性在我们的法向工程防护（`_compute_cbf_normals`）下**依然 100% 成立**：
1. **有界迎头防死锁偏转（Bounded Head-on Tie-Breaker）**：当车头几乎正对障碍物中心时（`align_front > 0.80, lat_comp < 0.30` 且 `0.06 < clear < 1.0`），将径向法向朝一致绕行侧 $\sigma_{\text{side}} \in \{+1,-1\}$ 轻转一个不超过 $\approx 20^\circ$ 的小偏角并重新单位化：
   $$\mathbf{n}_t = \mathbf{n}_0 + 0.34\,\tau_{\text{taper}}\,\sigma_{\text{side}}\,\mathbf{h}_{\perp,k}, \qquad \mathbf{n}_k = \frac{\mathbf{n}_t}{\|\mathbf{n}_t\|_2}$$
   因为严格单位化 $\|\mathbf{n}_k\|_2 = 1$，柯西-施瓦茨保守性分毫不损；且偏角被限制在 $\le 20^\circ$（$\cos 20^\circ \ge 0.94$），确保安全外侧点不会产生虚假大松弛，同时在 `clear <= 0.06` 时通过 $\tau_{\text{taper}} = \operatorname{clip}\big((\text{clear}-0.06)/0.20,\, 0,\, 1\big)$ 平滑归零。
2. **圆内防穿隧护盾（Anti-Tunneling Guard）**：若初始展开点 $\bar{p}_k$ 落入安全圆内部（`clear < 0.0`），将其法向按一致绕行侧 $\mathbf{n}_{\text{pass,ref}} = \sigma_{\text{side}}\mathbf{h}_{\perp,k_{\min}}$ 融合并单位化（$\mathbf{n}_k \propto 0.55\mathbf{n}_0 + 0.65\mathbf{n}_{\text{pass,ref}}$），防止法向在圆心两侧 $180^\circ$ 翻转形成穿隧漏洞。

### 3.3 $L_1 + L_2$ 精确软松弛 vs 硬欧氏约束（复现并根治 Pitfall #2）
在消融实验对照组 `ESONMPCController` 中，障碍物使用**硬欧氏约束** $\|p_{k+1} - o_{j,k+1}\|_2^2 \ge R_j^2$（无松弛变量）。一旦突遇强侧滑踢推或高速动态障碍切入，机器人可能瞬间被推入膨胀裕度壳层内部（$r_{\text{rob}} + r_{\text{obs}} < \|p_0 - o_0\| < R_j$，此时尚未发生物理碰撞，但已经小于安全膨胀半径）；受限于最大加速度 $|\Delta u| \le a_{\max}\Delta t$，一步之内物理上不可能跳出 $R_j$，导致**可行域变成空集 $\emptyset$**，求解器直接崩溃报错（**Pitfall #2：递归不可行**）！

在 Robust Soft D-CBF 中，为**每个障碍、每个预测步独立配置非负松弛变量 $s_{j,k} \ge 0$**（避免共享松弛时单个障碍违约给其余障碍“白送”免罚松弛漏洞），并在目标函数中施加 **$L_1 + L_2$ 复合罚项**（CasADi：$w_1 = 2500,\, w_2 = 60000$；冻结版 OSQP：$w_1 = 800,\, w_2 = 1500$，配比缩放后的跟踪权重 $Q_{xy} = 6.0$）：

$$J_{\text{slack}}(s) = \sum_{k=0}^{N_{\text{cbf}}-1}\sum_{j=0}^{M-1}\big(w_1 s_{j,k} + w_2 s_{j,k}^2\big) \qquad (s_{j,k} \ge 0)$$

> **为什么不能只写二次项 $w_2 s^2$？（凸优化“精确罚函数定理”与条件数工程平衡！）**  
> 纯 $L_2$ 罚项在 $s = 0$ 处的导数为 $0$，会导致优化器持续偷吃微小松弛；叠加高权重线性 **$L_1$ 项** $w_1 s$（远超跟踪梯度 $2 Q_{xy} e_p$）后，由**精确罚函数定理（Exact Penalty Theorem）**，只要安全可行解存在就严格满足 $s^* = 0$！同时在 OSQP 这种一阶 ADMM 求解器中，刻意把二次项压在平衡尺度 $w_2 = 1500$（相对 `9500` 将 Hessian 条件数压低 **6.3 倍**，相对病态的 $10^5$ 压低 **67 倍**），既保持了强凸压制大违约的能力，又彻底避免了近障时 OSQP 提前打满 `max_iter` 退化到急刹的工程深坑！

---

## 4. OSQP 稀疏凸 LTV-MPC + 双层非线性安全滤波实时加速架构

CasADi + IPOPT 是通用非线性内点法，每步都要重复算非线性 Hessian、做牛顿线搜索，P99 耗时常达 15～40 ms，难以稳跑 50 Hz 实车。`ESOCBFLTVMPCController` 借鉴 Apollo / Autoware 工业级规划架构，采用**“上层稀疏凸 OSQP LTV-MPC（< 5 ms）+ 下层微秒级精确非线性 CBF 安全滤波器”**双层闭环：

$$\min_{z}\; \frac{1}{2} z^\top P z + q^\top z \qquad \text{s.t.}\quad l \le A z \le u$$

### 4.1 决策变量布局与障碍物独立松弛
冻结版决策向量拼接为（$N = 16,\, N_{\text{cbf}} = 12,\, M = 6$）：

$$z = \big[\underbrace{x_0^\top,\dots,x_N^\top}_{5(N+1)=85},\; \underbrace{u_0^\top,\dots,u_{N-1}^\top}_{2N=32},\; \underbrace{s_{0,0},\dots,s_{M-1,N_{\text{cbf}}-1}}_{M\cdot N_{\text{cbf}}=72}\big]^\top \in \mathbb{R}^{189}$$

总约束行数仅 $293$ 行（5 行初值等式 + 80 行 5 维动力学等式 + 32 行控制幅值 + 32 行加速度限幅 + 72 行初始锚定 D-CBF + 72 行松弛非负）。

### 4.2 为什么 Hessian 矩阵 $P$ 能够 100% 恒定不变？
将 MPC 展开的二次目标函数整理为标准型（默认 $Q = \operatorname{diag}(6.0, 6.0, 0.9, 0.15, 0.08),\, Q_f = 2.2 Q,\, R = \operatorname{diag}(0.06, 0.045),\, R_\Delta = \operatorname{diag}(0.22, 0.15)$）：

$$\begin{aligned}
J(z) &= \sum_{k=0}^{N} (x_k - x_{r,k})^\top Q_k (x_k - x_{r,k}) + \sum_{k=0}^{N-1} (u_k - u_{r,k})^\top R (u_k - u_{r,k}) \\
&\quad + \sum_{k=0}^{N-1} (u_k - u_{k-1})^\top R_\Delta (u_k - u_{k-1}) + \sum_{k=0}^{N_{\text{cbf}}-1}\sum_{j=0}^{M-1} (w_1 s_{j,k} + w_2 s_{j,k}^2)
\end{aligned}$$

拆开平方项后：
- **二次项矩阵 $P$**：仅由固定权重 $Q, Q_f, R, R_\Delta, w_2$ 构成（$u_k$ 对角块为 $2(R+2R_\Delta)$，末步 $u_{N-1}$ 为 $2(R+R_\Delta)$，相邻非对角块 $(u_k, u_{k+1})$ 为 $-2R_\Delta$），**全生命周期 100% 恒定！**
- **所有时变参考全部落入一次项向量 $q$**：$q_{x_k} = -2 Q_k x_{r,k}$，$q_{u_k} = -2 R u_{r,k}$（$k=0$ 额外叠加 $-2R_\Delta u_{\text{prev}}$），$q_{s_{j,k}} = w_1$。

### 4.3 固定 CSC 稀疏映射与 OSQP 数值工程要点
5 维动力学中，$v, \omega, \theta$ 三行的精确 ZOH 转移方程**天然线性**：

$$\theta_{k+1} = \theta_k + a_{24}\omega_k + b_{21}(\omega_{\text{cmd},k} + \tau_\omega \hat{d}_\omega), \qquad a_{24} = \tau_\omega(1 - a_\omega),\quad b_{21} = \Delta t - a_{24}$$

真正每步时变的仅有位置 $(p_x, p_y)$ 中点雅可比（每步 10 元，`_linearize_horizon_vec` 向量化计算）和 D-CBF 法向（每障碍每步 2 元 `_cbf_csc_idx`）。初始化时固定 CSC 拓扑结构并缓存索引映射，在线仅做 $O(1)$ NumPy 原地写入 + `update(q, Ax, l, u)` 与**原始+对偶双热启动（`warm_start(x, y)`）**。

> **我们在 OSQP v1.1.3 实战中亲自踩平的 3 个硬核底层坑**：
> 1. **Ruiz 均衡缩放模板陷阱**：OSQP 只在 `setup()` 时跑一次 Ruiz 矩阵均衡；若模板里的时变非零占位符写成 `1e-9` 会严重扭曲缩放权重，改为代表性 `O(0.01–0.7)` 物理量级占位符后收敛步数锐减。
> 2. **等式行边界初始化与跨局确定性**：`setup()` 时必须把初值与动力学等式行的 `_l_base / _u_base` 设为 `0.0 == 0.0`（而非 `[-inf, +inf]`），让 OSQP 从一开始就按等式约束分配 `rho_vec`；同时将 `adaptive_rho_interval=25` 改为固定迭代间隔（替代默认受 CPU 墙钟抖动影响的 `0`），并在 `reset()` 时用缓存的 `(_P_csc, _A_csc)` 0.3 ms 重建干净求解器，实现 100% 跨局位级确定性。
> 3. **松弛二次权重与热启动保护**：将 `slack_w2` 从 `9500` 调优至 `1500`（靠 $L_1$ 项 `w1=800` 保持安全绝对优先级），并允许接近收敛的 `max_iter` 迭代结果（`prim_res < 0.15`）保留热启动平滑过渡，彻底消灭丢弃热启动导致原地刹停死循环的现象。

### 4.4 弯曲 SQP 初值展开 + 自适应 1/2 步 SQP + 双层非线性 CBF 安全滤波器
1. **弯曲初值展开（`_refine_initial_rollout_for_obstacles`）**：针对 Phase 1 提过的**非完整小车零速不可控**问题（当 $\bar{v} \approx 0$ 时线性化转向雅可比 $\frac{\partial \dot{p}}{\partial \theta} \propto \bar{v} \to 0$ 退化），一旦移位初值展开侵入安全圆或低速停滞，自动比较左/右前向 S 形弯曲展开（优先保留跟踪进度；仅在前向均不可行时才评估倒车闪避）作为第 1 步 SQP 的满秩线性化初值。
2. **自适应 1/2 步 SQP**：空旷区（`min_pred_clear >= 0.85 m`）只解 1 步极速 QP（平均 ~0.6 ms）；临近障碍时自动跑第 2 步热启动 SQP 刷新弯曲轨迹法向。
3. **第二层微秒级精确非线性多步 CBF 安全滤波器（`_nonlinear_cbf_safety_filter`）**：针对高速斜穿动障下极少数 2～5 cm 线性化曲率残差，对 OSQP 输出控制序列做一次 12 步（$0.60\text{ s}$，覆盖全速制动距离）的**精确 5 维非线性前向推演**（耗仅 ~0.02 ms）：
   - 95%+ 安全工况下直接零修改透传 `u_mpc`；
   - 仅当精确非线性预测净距低于安全阈值时，单次 NumPy 向量化并行评估 30 组严格受加减速限幅（$|u - u_{\text{prev}}| \le [a_{\max}\Delta t,\, \alpha_{\max}\Delta t]$）的刹车/前冲/倒车/转向动作，选出偏离 `u_mpc` 最小的物理安全控制量，并同步回灌 `_warm_u[0] = u_cmd` 避免上下层打架。
   - 代码保留 `use_safety_filter` 开关，在消融实验中直接给出 **“关掉安全滤波器（纯 OSQP D-CBF）” vs “完整双层框架”** 的定量对照！

### 4.5 评测基准公平性规范（确定性场景构建，零剔除）
为了保证全部 6 组控制器（含 CasADi 非线性基线）在**完全同一份冻结种子集（`seed = 0..49`，0 个种子事后剔除）**上公平竞争，`sim_core/scenarios.py` 的 `_cross_tangent_obstacle` 在场景构造阶段即采用统一的确定性几何约束：自动校核新障碍在起步窗口 $t \in [0, 2.5]\text{ s}$ 与起点保持 $> 1.0\text{ m}$ 净距、且与已有障碍全过程保持 $> 0.55\text{ m}$ 表面间距，避免“出生压车”或双障重叠重合的伪物理死局。

### 4.6 ESO 引导事件触发主动脱困与多拓扑选择（破除非匹配侧滑共振挟持）
在动态横穿工况（如 `S3_dynamic_crossing` `Seed 17`）的单帧分析中发现：短视野（MPC 预测 $0.8\text{ s}$ / D-CBF 约束 $0.6\text{ s}$）局部避障在**非匹配横向侧滑 $d_y$** 参与时会触发一类极具迷惑性的伪平衡锁死——**横向侧滑共振挟持（Lateral-Slip Resonance Locking / Obstacle Herding）**。

#### 1. 挟持锁死的精确运动学机理
考察小车受横向侧滑 $d_y$ 作用的 2D 地面速度：

$$\dot{p}_x = v\cos\theta - d_y\sin\theta, \qquad \dot{p}_y = v\sin\theta + d_y\cos\theta$$

当动态障碍物以速度 $\mathbf{v}_o = [v_{ox}, v_{oy}]^\top$ 横向逼近，而局部 D-CBF 为避碰将车头压至近似垂直于障碍速度（例如 `Seed 17` 在 $t=5.0\text{ s}$ 时 $\theta = -90.14^\circ \implies \cos\theta \approx 0,\, \sin\theta \approx -1$）且纵速压近零（$v \approx 0$）时：
1. **侧滑与障碍同速共振**：$\dot{p}_x \approx -d_y\sin\theta = +d_y \approx v_{ox}$（`Seed 17` 中 $d_y = +0.2136\text{ m/s} \approx v_{ox} = +0.1985\text{ m/s}$），小车被侧滑“水平拖行”与障碍保持几乎恒定的相对方位角（相对角速度 $\dot{\phi} \approx 0$）；
2. **纵速通道水平控制权丧失**：因 $\cos\theta \approx 0$，纵向指令 $v$ 对摆脱水平挟持毫无作用；而在 $0.6\text{ s}$ 局部视野内，车头试图右转或左转都会短期触发 D-CBF 净距下降惩罚，从而在保持 `+12..15 cm` 安全净距的同时被障碍持续顶推长达 `10.4 s`。

#### 2. ESO 真实地速停滞检测与物理不变式
设小车相对最近障碍的位置矢量为 $\mathbf{r} = p - o$，利用离散 LESO 实时估计的非匹配侧滑 $\hat{d}_y$ 构造**真实地面速度估计**：

$$\hat{\mathbf{v}}_r = \begin{bmatrix} v\cos\theta - \hat{d}_y\sin\theta \\ v\sin\theta + \hat{d}_y\cos\theta \end{bmatrix}, \qquad \dot{\phi} = \frac{r_x(\hat{v}_{r,y} - v_{o,y}) - r_y(\hat{v}_{r,x} - v_{o,x})}{\|\mathbf{r}\|_2^2}$$

只有当物理不变式满足——最近障碍为**主动推进的动态障碍**（$\|\mathbf{v}_o\|_2 \ge 0.08\text{ m/s}$ 且 $\mathbf{e}_r^\top \mathbf{v}_o \ge 0.03\text{ m/s}$，从物理机理上彻底杜绝静态窄廊 `S2` 误触发），同时在 `0.50 s` 滑动窗内近障（净距 $\le 0.27\text{ m}$）、相对方位停滞（方位跨度 $< 9^\circ$ 或 $|\dot{\phi}| < 0.24\text{ rad/s}$）且跟踪误差持续增长时，才事件触发脱困规划（`controllers/active_escape.py` 中的 `ESOActiveEscapePlanner`）。

#### 3. 1.6 s 扰动感知 8 拓扑评估与安全优先退让层
- **8 拓扑严格外向原语**：在事件触发瞬间（或每 `replan_interval = 8` 步重规划），沿逆时针/顺时针两侧（$\sigma \in \{+1,-1\}$）各构造 4 类严格保持正外向径向分量（$+0.14\text{–}0.38\,\mathbf{e}_r$，绝不向障碍内侧俯冲）的脱困原语：`tan_tight`（紧切向绕行）、`tan_wide`（宽外向切弧）、`pivot_sprint`（先转头恢复 $\cos\theta$ 控制权再冲刺）与 `rev_sprint`（短倒车 `0.20 s` 旋头再绕行）；
- **带 $\hat{d}$ 向量化 $1.6\text{ s}$ 前推与移位复用**：将 8 条候选序列在单次 NumPy 向量化辛普森/ZOH 推演中携带完整 ESO 扰动 $\hat{d} = [\hat{d}_v, \hat{d}_\omega, \hat{d}_y]^\top$ 前推 $K_{\text{esc}} = 32$ 步（`1.6 s`），综合所有障碍最小净距、绕行角进展 $|\Delta\phi|$、切入障碍尾流（$-\mathbf{r}_{\text{end}}^\top \hat{\mathbf{v}}_o$）与参考回归距离择优，并缓存复用、逐拍移位执行（避免滚动时域在 `k=0` 倒车处停滞，同时将单核延迟增量压在 `< 0.2 ms`）；
- **安全绝对优先退让（Safety-Priority Yield & Multi-Obstacle Pinch Guard）**：脱困模块**仅**作为上层参考与 SQP 初值引导（`blend_alpha = 0.76`），底层全部初始锚定软 D-CBF 约束与 30 动作精确非线性安全滤波器 **100% 保持开启**；一旦最近净距 $< 5.5\text{ cm}$、最佳候选 $1.6\text{ s}$ 最小净距 $< 3.0\text{ cm}$ 或处于多障双侧夹击（次近障净距 $< 0.45\text{ m}$），立刻交还控制权给核心安全 MPC。默认值 `escape_mode="none"` 与冻结 Phase 2 基线保持位级一致。

---

## 5. 核心理论常见问题辨析（FAQ）

> 以下 6 个问题汇总了离散 LESO、非匹配侧滑、相对阶与 D-CBF、软松弛精确罚函数及稀疏 OSQP 加速中的核心理论辨析。

### Q1：同样是估计未知扰动，你的离散 ESO 和卡尔曼滤波（EKF/UKF）或者 PID 积分项有什么本质区别？
- **对比 PID 积分项**：积分项是“事后被动纠偏”，靠累计位置/速度误差慢慢顶起控制量，相位滞后严重且遇执行器饱和容易积分饱和（Windup）；ESO 把扰动显式扩张为独立状态，在速度环/位置新息层直接提前把 $d$ 观测出来做前馈抵消，响应快得多且不依赖大稳态误差。
- **对比 EKF**：EKF 依赖精确的扰动过程噪声协方差 $Q$ 与测量噪声 $R$ 统计假设，参数多且非线性雅可比繁琐；我们的**模型辅助离散 LESO** 只需一个物理含义直观的带宽旋钮 $\omega_o$，把未建模动力学与外力统统打包成“集总扰动”，增益有闭式解 $l_1=1-\beta^2, l_2=(1-\beta)(1-a\beta)/g$，且严格证明全带宽极点 $\{a\beta, \beta\}$ 恒在单位圆内，工程调参极简、鲁棒性强。

### Q2：差速机器人是非完整约束系统，没有横向电机，怎么消除非匹配侧滑扰动 $d_y$ 的稳态误差？
- **物理机理**：借用“侧风降落/斜渡急流”原理，让车头相对轨迹切向偏转一个**蟹行角**，用前进推力的横向分量平衡侧滑。
- **白板三步**：
  1. 写出切向/法向平衡方程 $v\cos\Delta\theta - d_y\sin\Delta\theta = v_r$、$v\sin\Delta\theta + d_y\cos\Delta\theta = 0$；
  2. 平方相加得 $v^2 + d_y^2 = v_r^2$，消元得精确蟹行角 $\Delta\theta_{\text{crab}} = -\arcsin(d_y / v_r)$ 及前馈 $v_{\text{cmd,ff}} = v_{\text{eq}} - \tau_v\hat{d}_v$；
  3. 强调 **Offset-Free MPC** 要点：不仅把 $\hat{d}$ 放进预测动力学，还必须把 MPC 目标航向和参考控制同步修正到该平衡点，否则代价函数的航向/控制惩罚项会和位置惩罚打架，残留稳态静差。

### Q3：从控制理论看，5 维差速小车的 CBF 相对阶（Relative Degree）是多少？为什么单步连续 CBF 很难直接用，而你的 D-CBF 有效？$\gamma$ 怎么物理标定？
- **相对阶分析**：障碍函数 $h(p) = \|p - o\| - R$ 对时间求一阶导只出现 $v, \theta$，二阶导才出现 $v_{\text{cmd}}$（相对阶 $r=2$），三阶导才出现 $\omega_{\text{cmd}}$（相对阶 $r=3$）。连续时间单步 CBF-QP 必须套娃高阶 HOCBF，否则控制量根本进不了约束。
- **离散多步 MPC 的破局**：在离散周期 $\Delta t$ 内（RK4/中点积分），$p_{k+1}$ 已经通过 $b_{00}, b_{01}$（$p_x$ 通道）与 $b_{10}, b_{11}$（$p_y$ 通道）显式包含 $u_k$（离散相对阶降为 1）；更重要的是，我们把 D-CBF 铺在整个预测时域 $N_{\text{cbf}} = 12$ 步上，多步优化天然考虑了底层惯性 $\tau_v,\tau_\omega$ 与加减速约束，提前多拍协同刹车+转向，彻底克服单步 CBF 的短视问题。
- **$\gamma$ 的物理标定**：由 $v_{\text{rel}} \le (\gamma/\Delta t)h$ 与制动距离 $d_{\text{brake}} = v_{\text{rel}}^2/(2a_{\max})$，得标定尺度 $\gamma \lesssim 2a_{\max}\Delta t / v_{\text{rel}}$；结合 T3 参数与转向侧向加速能力，取 $\gamma \approx 0.20\text{–}0.22$ 兼顾早预警与高通过率。

### Q4：消融实验里为什么“硬欧氏约束”会触发 Pitfall #2（无解），而你的 $L_1 + L_2$ 软松弛既保证 100% 可行又不会让机器人随便蹭障碍？
- **无解根因**：突变扰动或动障切入使机器人瞬时落入安全膨胀裕度层内部时，加速度限幅 $|\Delta u| \le a_{\max}\Delta t$ 使一步跳出 $R_j$ 物理上不可达，可行域瞬间变空集，求解器失败。
- **$L_1 + L_2$ 机制**：加入 $s \ge 0$ 后可行域永远非空（100% 递归可行）。纯二次 $w_2 s^2$ 在 $s=0$ 处斜率为零，会导致微小违约常态化；叠加高权重 $L_1$ 项 $w_1 s$ 后，由**精确罚函数定理**，只要原问题可行就严格给出 $s^* = 0$（零妥协），不可行时 $w_2 s^2$ 强凸压制违约幅度并迅速拉回安全集。

### Q5：你为了上 OSQP 把非凸圆障碍物线性化成了平面半空间，万一优化出来的轨迹偏离了展开点，会不会切进障碍物导致穿障？
- **全局保守性证明**：直接写柯西-施瓦茨不等式——只要 $\|\mathbf{n}_k\|_2 = 1$，对全空间任意点 $p$ 恒有 $\mathbf{n}_k^\top(p - o) \le \|p - o\|_2$，半空间严格落在安全圆外部，属于**全局内逼近（Inner Convex Approximation）**，而非只在局部成立的泰勒近似。
- **补齐两处工程边界**：迎头对称时的防死锁偏转、以及初始展开穿心时的防穿隧护盾，在融合方向后全部强制重归一化 $\|\mathbf{n}_k\|_2 = 1$，且锁死全时域单一绕行侧，既打破死锁、堵死 $180^\circ$ 翻转穿隧，又不破坏一丁点全局保守性。

### Q6：同样求解 ESO + D-CBF，为什么你的 OSQP LTV-MPC 能比 CasADi + IPOPT 快 10 倍以上？线性化带来的误差怎么补回来？
- **提速三大支柱**：
  1. **算法范式**：内点法解通用 NLP（每步重复求导、算非线性 Hessian、牛顿迭代）改为 ADMM 解稀疏凸 QP；
  2. **结构利用**：所有时变参考全移进一次项 $q$，Hessian $P$ 100% 恒定；速度/航向 ZOH 约束系数全恒定，预映射固定 CSC 稀疏索引，在线仅做 $O(1)$ NumPy 原地数组写入 + `update(q, Ax, l, u)`，零稀疏矩阵重建、零重复符号分解；
  3. **紧凑建模与双热启动**：初始锚定 D-CBF 把动态法向非零元减半（问题仅 189 变量 / 293 约束），配合 `l==u==0` 等式初始化、代表性 Ruiz 模板缩放、`w2=1500` 条件数平衡以及原始+对偶双热启动；
- **精度与安全补齐**：① 临近障碍时通过弯曲初值展开逃离零速不可控，并自动跑第 2 步热启动 SQP 刷新法向；② 末尾叠加 0.02 ms 级精确非线性多步 CBF 安全滤波器兜底极少数曲率残差，使 200 Hz 凸求解器在动障穿行中追平甚至超越 IPOPT 非线性基准。
