# 控制工程考研复试：30 道教授高频深挖问答与防穿帮手册

> **定位**：覆盖建模基础、离散 LESO、鲁棒软 D-CBF、OSQP 稀疏加速、蒙特卡洛/MuJoCo 严谨性与 ROS 2 Sim2Real 6 大维度。每一题均做到**30 秒直答 + 白板推导核心 + 仓库代码/冻结数据锚点 + 防翻车红线**，确保复试现场滴水不漏。

---

## 模块一：建模与控制基础（Q1–Q5）

### Q1：差速机器人是非完整约束系统，从控制理论上讲它难在哪？你们为什么不用普通线性 PID 直接调参？
- **核心答法**：差速轮满足横向零滑移约束 $\dot{p}_x\sin\theta - \dot{p}_y\cos\theta = 0$，根据 **Brockett 必要条件**，不存在连续时不变光滑静态状态反馈把位姿渐近镇定到任意静止点；并且静止（$v=0$）时线性化系统不可控。普通单回路 PID 既无法天然耦合 $(e_x, e_y, e_\theta)$ 误差，也没法显式处理速度和加速度饱和以及动态障碍物几何约束，因此在 `S2_slip_corridor` 和 `S3_dynamic_crossing` 上即使加了人工势场 `PID+APF`，稳态跟踪 RMSE 也飙升至 `188.66 cm` / `148.88 cm`，且在 `S4_extreme_stress` 上出现 `6.0%` 碰撞。
- **代码与数据锚点**：`sim_core/robot_model.py:L55-L85`、`controllers/baselines.py`（`KanayamaPIDAPFController`）、`outputs/phase2_frozen/tables/ablation_summary.csv`。
- **防翻车提示**：不要说“PID 不能跟踪轨迹”——Kanayama 运动学前馈+反馈在无障标称工况下完全收敛，弱点在于**缺乏多约束预测规划与非匹配侧滑前馈**。

### Q2：大多数论文用 3 维运动学模型 $[x,y,\theta]^\top$，你为什么扩成 5 维状态 $[x,y,\theta,v,\omega]^\top$？
- **核心答法**：真实 T3 差速小车的 STM32 底层速度环存在显著一阶滞后（标定 $\tau_v = \tau_\omega = 0.08\text{ s}$，接近采样周期 $\Delta t = 0.05\text{ s}$ 的 1.6 倍）和力矩/加速度上限。若用 3 维运动学把速度当成瞬间响应的输入，一遇负载阻力或急转弯，预测模型就会与真车出现严重相位滞后，导致高速避障擦碰。扩成 5 维后把速度内环滞后显式纳入模型，再把未知阻力/偏摩归入匹配扰动 $(d_v, d_\omega)$，把横向轮胎侧滑归入非匹配扰动 $d_y$。
- **代码与数据锚点**：`sim_core/robot_model.py:L26-L42`（`RobotParams`）与 `L88-L115`（`perturbed_dynamic_rhs`）。
- **防翻车提示**：切记说明 5 维模型仍是**准动力学（速度环一阶等效）**而非完整牛顿-欧拉轮胎力模型，这样才能顺理成章引出我们再用 MuJoCo 3D 刚体摩擦引擎做跨模型保真度验证。

### Q3：我看你表里 `LTV-LQR` 在 S2/S3/S4 上 RMSE 只有 18–21 cm，比你自己的 OSQP 控制器还小，怎么解释？
- **核心答法**：`LTV-LQR` 是无避障约束的纯跟踪器——它根本不管前面有没有障碍物，闭着眼直穿障碍物走参考 8 字线，所以在 S2/S3/S4 上碰撞率全是 **`100.0%`（50/50 全撞，最深穿透 `-35.4 cm`）**！把 `LTV-LQR` 放进消融表，正是为了立一个“**不顾安全的纯跟踪误差下界**”标尺；同时在无障碍的 `S1_disturbed_tracking` 中，同样无碰条件下我们的 `ESO-CBF-MPC (OSQP)` RMSE 仅 **`3.48 cm`**，而 `LTV-LQR` 为 `14.26 cm`（误差大 4 倍以上）。
- **代码与数据锚点**：`outputs/phase2_frozen/tables/ablation_summary.csv`、`outputs/phase2_frozen/figures/fig06_monte_carlo_ablation_overview.png`。
- **防翻车提示**：主动点出这个表观反差是巨大加分项，说明你真正看懂了自己的消融实验而不是盲目报数。

### Q4：为什么无障碍的 S1 工况里，`Pure-NMPC` 的 SS-RMSE（18.95 cm）甚至比 `PID+APF`（13.22 cm）还差？
- **核心答法**：因为 `Pure-NMPC` 高度依赖名义模型做长达 `0.8 s`（$N=16$）的多步滚动预测。一旦出现持续的阻力阶跃 $d_v$ 和横向侧滑 $d_y$，名义模型每往前预测一步都在累积漂移，导致求解器把有限控制量耗在错误的预测轨迹上，且没有积分/扰动观测环节消除稳态偏差；而我们加入离散 LESO + Offset-Free 目标修正后，同类预测控制器的 S1 SS-RMSE 立刻从 `18.95 cm` 断崖下降至 **`3.48 ± 0.73 cm`（下降 81.6%）**。
- **代码与数据锚点**：`outputs/phase2_frozen/tables/ablation_summary.csv`、`outputs/phase2_frozen/figures/fig01_s1_disturbed_tracking.png`。
- **防翻车提示**：不要贬低 NMPC 本身，准确归因于 **“无扰动补偿的标称模型失配 + 缺少无偏（Offset-Free）目标移位”**。

### Q5：采样周期 $\Delta t = 0.05\text{ s}$ 和预测时域 $N = 16$（$N_{\text{cbf}} = 12$）是怎么选出来的？
- **核心答法**：从物理制动与计算预算两头夹逼：小车最大线速度 $v_{\max} = 1.0\text{ m/s}$、最大减速度 $a_{\max} = 1.5\text{ m/s}^2$，全速刹停耗时 $v_{\max}/a_{\max} \approx 0.67\text{ s}$、制动距离约 $0.33\text{ m}$。取 $\Delta t = 0.05\text{ s}, N = 16$ 对应总预测视野 **`0.80 s`**（D-CBF 覆盖 $N_{\text{cbf}} = 12$ 步即 **`0.60 s`**），刚好完整覆盖一次高速刹停或绕行半周期；同时把 QP 规模控死在 `189` 个变量、`293` 条约束，让 OSQP P99 稳压在 **`4.68 ms`**（远低于 50 ms 周期，留足 >90% CPU 余量）。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L38-L115`、`outputs/phase2_frozen/tables/solver_profile_summary.csv`。
- **防翻车提示**：如果教授问“为什么 $N_{\text{cbf}} = 12 < N = 16$”，回答：远处 0.6–0.8 s 恒速障碍物外推误差已经增大，缩短 $N_{\text{cbf}}$ 既减少无效远端线性化误挡，又省掉 24 个松弛变量加速 OSQP。

---

## 模块二：离散 LESO 观测器与非匹配侧滑抗扰（Q6–Q10）

### Q6：请白板推导你的离散 LESO 增益，为什么说它对任意带宽 $\omega_o > 0$ 都严格稳定？
- **核心答法**：对一阶速度环精确 ZOH 离散化得 $y_{k+1} = a y_k + b u_k + g d_k$（$a=e^{-\Delta t/\tau}, b=1-a, g=\tau(1-a)$）。采用预测-校正（Current-Step Filtering）结构：$\hat{\xi}_k = \bar{\xi}_k + L_c(y_k - C\bar{\xi}_k)$，令 $\beta = e^{-\omega_o \Delta t} \in (0,1)$ 并取：
  $$l_1 = 1 - \beta^2, \qquad l_2 = \frac{(1-\beta)(1-a\beta)}{g}$$
  误差转移矩阵 $F = (I - L_c C)A$ 满足 $\det(F) = a(1-l_1) = a\beta^2$、$\operatorname{tr}(F) = a(1-l_1) + 1 - g l_2 = a\beta + \beta$，故特征多项式精确分解为 $(\lambda - a\beta)(\lambda - \beta) = 0$。对任意 $\omega_o > 0, \Delta t > 0$，两极点严格位于 $(0, 1)$ 区间，彻底避免了前向欧拉法在 $\omega_o\Delta t > 1$ 时高频振铃、$>2$ 时直接发散的病态。
- **代码与数据锚点**：`controllers/eso_observer.py:L67-L92`、`docs/phase2_math_notes.md` §1.2、`tests/test_eso.py`（`test_eso_bandwidth_always_stable_across_wide_range`）。
- **防翻车提示**：**务必区分**“预测型 ESO（$A - L_p C$）”和“当前步滤波型 ESO（$(I - L_c C)A$）”——代码里用的是后者，延迟少一拍，别把公式背串成连续型 $2\omega_o, \omega_o^2$！

### Q7：非匹配侧滑扰动 $d_y$ 没有对应的横向执行器，怎么从位置测量里纯净地估出来？
- **核心答法**：关键在于消除急转弯导致的几何漏差。如果直接用上一步航向 $\theta_{k-1}$ 做前向欧拉位置预测，在 8 字急弯上弦线与切线夹角 $\frac{1}{2}\omega\Delta t$ 会制造虚假侧滑。我们取中点航向 $\bar{\theta}_k = \operatorname{wrap}(\theta_{k-1} + \frac{1}{2}\operatorname{wrap}(\theta_k - \theta_{k-1}))$ 与中点速度 $\bar{v}_k = \frac{1}{2}(\hat{v}_{k-1}+\hat{v}_k)$，因圆弧弦与中点切线平行，做 2D 预测后再向中点体法向 $\mathbf{e}_\perp(\bar{\theta}_k) = [-\sin\bar{\theta}_k, \cos\bar{\theta}_k]^\top$ 正交投影，把纵向残差正交滤除，仅用纯积分极点 $l_{p1}=1-\beta_{\text{lat}}^2,\, l_{p2}=(1-\beta_{\text{lat}})^2/\Delta t$ 更新 $\hat{d}_y$。在 MuJoCo 3D 湿滑物理引擎中，$\hat{d}_y$ 与真实侧滑速度相关系数达到 **`r = 0.9815`（Circle）** 与 **`r = 0.9579`（Figure-8）**。
- **代码与数据锚点**：`controllers/eso_observer.py:L155-L176`、`outputs/phase2_frozen/tables/phase2_mujoco_results.json`。
- **防翻车提示**：不要忘了 $\pm\pi$ 角度跳变必须先 `wrap_angle` 再取中点，否则在航向跨 $\pi$ 瞬间中点角会跳错 $180^\circ$。

### Q8：既然差速车不能横着走，估出 $\hat{d}_y$ 后如何实现“无偏（Offset-Free）”轨迹跟踪？请白板推导。
- **核心答法**：物理上类似**侧风降落的客机蟹行（Crabbing）**——把车头迎着侧滑斜打一个平衡角 $\Delta\theta_{\text{crab}}$，让前向速度的横向分量精准抵消侧滑。把实际地面速度投影到参考切/法向系：
  $$\begin{cases} v\cos\Delta\theta_{\text{crab}} - d_y\sin\Delta\theta_{\text{crab}} = v_r \\ v\sin\Delta\theta_{\text{crab}} + d_y\cos\Delta\theta_{\text{crab}} = 0 \end{cases}$$
  两式平方相加得直角三角形恒等式 $v_{\text{eq}} = \operatorname{sgn}(v_r)\sqrt{v_r^2 - d_y^2}$；消去 $v$ 直接得精确解 $\Delta\theta_{\text{crab}} = -\arcsin(d_y / v_r)$（无需小角度近似）。同时在 MPC 中**必须同步修改预测模型与目标参考**（$\theta_r^{\text{comp}} = \theta_r + \Delta\theta_{\text{crab}}$，匹配前馈 $v_{\text{cmd,ff}} = v_{\text{eq}} - \tau_v \hat{d}_v,\, \omega_{\text{cmd,ff}} = \omega_r - \tau_\omega \hat{d}_\omega$），否则代价函数会把车头硬拽回 $\theta_r$ 产生永久稳态偏差。
- **代码与数据锚点**：`controllers/eso_observer.py:L214-L262`（`compute_disturbance_compensated_target`）、`tests/test_eso.py`（`test_offset_free_target_right_triangle_identity`）。
- **防翻车提示**：主动说明低速奇异保护（$v_{\text{eff}} = \max(|v_r|, 0.25)$）与最大蟹行角限幅 `0.55 rad`（$\approx 31.5^\circ$），避免 $|d_y| \ge |v_r|$ 时 `arcsin` 越界。

### Q9：ESO 带宽 $\omega_o$ 为什么取 `16.0 rad/s` 而不是越高越好？
- **核心答法**：ESO 存在经典的“扰动跟踪速度 vs 测量噪声放大”帕累托权衡：斜坡扰动滞后 $\propto 1/\omega_o$，但高频测量噪声经 $l_{p2} \approx \omega_o^2 \Delta t$ 放大后，闭环扰动估计稳态方差按 $\omega_o^3$ 增长，直接导致执行器高频抖振。我们在 10 种子扫频实验（`eso_bandwidth_pareto.csv`）中明确看到：$\omega_o$ 从 `4.0` 提到 `16.0` 时，SS-RMSE 从 `5.04 cm` 明显降至 **`3.41 cm`**，控制总变差 `TV(u)` 仅 `0.0458`；但继续拉高到 `32.0` 时，RMSE 几乎停滞（`3.35 cm`），控制抖振却暴涨 `66%` 至 **`0.0762`**，`d_y` 估计误差反升至 `0.0632 m/s`。因此 `16.0 rad/s` 是清晰的 Pareto 拐点。
- **代码与数据锚点**：`outputs/phase2_frozen/tables/eso_bandwidth_pareto.csv`、`outputs/phase2_frozen/figures/fig07_eso_bandwidth_pareto.png`。
- **防翻车提示**：实车如果编码器/视觉噪声比仿真大，可以把 $\omega_o$ 适度往 `10–13 rad/s` 降一档或打开一阶低通 `lpf_alpha < 1.0`。

### Q10：ESO 刚开始收敛的那 0.15 秒估计还不准，万一正好贴着障碍物被推了一把怎么办？
- **核心答法**：这正是我们设计**快攻慢放自适应鲁棒安全裕度 $\delta_{\text{margin}}(\bar{e}_d)$** 的原因。把三通道新息按各自精确离散输入增益 $(g_v, g_\omega, \Delta t)$ 折算成物理扰动估计误差下界，合成无量纲误差范数 $e_{d,k}$，通过不对称包络滤波（上升系数 `0.75` 快攻、下降系数 `0.16` 慢放）配 `0.40` 噪声死区，把 D-CBF 安全膨胀裕度动态映射在 **`[0.08, 0.14] m`**。遭遇突加冲击瞬间安全圈立刻撑大护身，ESO 锁定后再平滑收回，兼顾瞬态安全与窄通道通过性。
- **代码与数据锚点**：`controllers/eso_observer.py:L182-L203`、`tests/test_eso.py`（`test_eso_adaptive_safety_margin_inflates_on_shock`）。
- **防翻车提示**：诚实承认这是一种基于新息能量的工程鲁棒界，而非最坏情况 Lipschitz 紧解析上界，但已通过 1,200 次随机扰动消融与 MuJoCo 实测验证。

---

## 模块三：离散 CBF（D-CBF）、安全不变性与可行性保障（Q11–Q15）

### Q11：离散 CBF `h_{k+1} >= (1 - gamma) h_k` 和传统硬避障约束 `h_{k+1} >= 0` 本质区别是什么？$\gamma = 0.22$ 怎么标定？
- **核心答法**：硬约束 $h_{k+1} \ge 0$ 只管“别撞进去”，允许小车全速冲到障碍物前 1 cm 再猛刹车，极易因惯性和加减速饱和撞车或无解；D-CBF 约束把最大允许接近速率限制为 $v_{\text{rel}} \le (\gamma/\Delta t) h$，相当于越靠近障碍阻力越大的指数气垫，保证安全集前向不变（$h_{k} \ge (1-\gamma)^k h_0 \ge 0$）。按制动距离 $d_{\text{brake}} = v_{\text{rel}}^2 / (2 a_{\max})$ 标定得 $\gamma \lesssim 2 a_{\max}\Delta t / v_{\text{rel}}$：对 $a_{\max}=1.5,\Delta t=0.05,v_{\text{rel}}=1.0$ 纯刹车约 `0.15`，加上差速转向横向规避能力取 **`0.22`**，既柔顺提前绕行又不过度保守。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L51,L560-L583`、`docs/phase2_math_notes.md` §3.1。
- **防翻车提示**：$\gamma \to 1$ 时 D-CBF 退化为普通硬避障 $h_{k+1} \ge 0$；$\gamma \to 0$ 时要求距离永不减小（极度保守易卡死）。

### Q12：你们为什么废弃了两段式线性化 D-CBF，改用“初始精确非线性锚定全局 Cauchy-Schwarz D-CBF”？请白板证明其保守性。
- **核心答法**：标准两段线性化写 $\tilde{h}_{k+1} \ge (1-\gamma)\tilde{h}_k$ 有致命漏洞——弯曲绕行时线性支撑面投影 $\tilde{h}_k$ 会变负，放进不等式右边反而**放宽了下一步约束**，级联允许零松弛穿障！我们利用当前时刻 $k=0$ 的真实非线性净距 $h_{j,0} = \|p_0 - o_{j,0}\|_2 - R_j$ 为已知精确常数，直接锚定递推写成：
  $$\mathbf{n}_{j,k+1}^\top (p_{k+1} - o_{j,k+1}) - R_j + s_{j,k} \ge (1-\gamma)^{k+1} h_{j,0}^{\text{eff}}$$
  **全局保守性证明（一行白板）**：对任意单位法向 $\|\mathbf{n}_{j,k+1}\|_2 = 1$ 和**任意** $p_{k+1} \in \mathbb{R}^2$，由 Cauchy-Schwarz 不等式恒有 $\mathbf{n}_{j,k+1}^\top(p_{k+1}-o_{j,k+1}) \le \|p_{k+1}-o_{j,k+1}\|_2$，因此 $\tilde{h}_{j,k+1} \le h_{j,k+1}$ 全局成立！只要 $h_{j,0} \ge 0$ 且 $s_{j,k} = 0$，无需局部线性化近似假设，真距离必然严格安全。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L560-L583`、`docs/phase2_math_notes.md` §3.2。
- **防翻车提示**：顺便提一句 $h_{j,0}^{\text{eff}} = \min(h_{j,0}, 0.14)$（当 $h_{j,0} \ge 0$ 时封顶），防止远处障碍在窄门入口人为拉高右端常数把走廊堵死。

### Q13：为什么用每个障碍每步独立的松弛 $s_{j,k}$，并且要配 $L_1 + L_2$ 复合罚项而不是纯 $L_2$？
- **核心答法**：两个原因：（1）若所有障碍共享一个 $s_k$，一旦 A 障碍迫不得已用了 `0.05 m` 松弛，B 障碍就白白免费获得 `0.05 m` 穿障豁免权，所以必须每个 $(j,k)$ 独立配置 $s_{j,k} \ge 0$；（2）纯二次罚项 $w_2 s^2$ 在 $s=0$ 处梯度为 `0`，优化器会持续偷吃几厘米松弛来省跟踪代价；依据**精确罚函数定理**，加上远超跟踪梯度的线性 $L_1$ 项 $w_1 s$（`w1 = 800`）后，只要安全解存在就严格逼出 $s^* = 0$，同时把 $w_2$ 控在 `1500` 防止 Hessian 条件数爆炸。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L52-L53,L178-L179,L315-L316`、`docs/phase2_math_notes.md` §3.3。
- **防翻车提示**：软约束不是“允许撞车”——它把硬约束崩溃（`Pure-NMPC` 在 S2 可行率跌到 `45.7%`）转化为 `100%` 可行的“优先守住物理本体不碰、极限时先退让安全膨胀裕度层”。

### Q14：既然 OSQP 里的 D-CBF 已经是全局保守的，为什么还要加第二层非线性安全滤波器？消融数据里它贡献了多少？
- **核心答法**：全局保守性依赖“零松弛 $s_{j,k}=0$”且建立在“线性化动力学轨迹”之上。在高速斜穿动障（S3）或强冲击（S4）时，一是松弛 $s_{j,k}$ 被迫短暂非零，二是中点线性化轨迹与真实非线性 5 维推演在急转弯末段存在 2–5 cm 曲率残差。消融数据给出了最直接的证据：去掉第二层滤波的 `ESO-CBF-MPC (No Filter)` 在 S3 仍有 **`20.0%`（10/50）碰撞**、在 S4 有 **`2.0%`（1/50）碰撞**；加上耗时仅 `~0.02–0.12 ms`（常规快路径 `~0.02 ms`）的 12 步 / 30 动作向量化精确非线性安全滤波器后，S2/S3/S4 全部降至 **`0.0%`（150/150 零碰撞）**，且滤波结果同步回写 `_warm_u[0]` 避免上下层热启动打架。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L703-L845`（`_nonlinear_cbf_safety_filter`）、`outputs/phase2_frozen/tables/ablation_summary.csv`。
- **防翻车提示**：强调滤波器只在近障且精确非线性推演真净距低于安全阈值时才接管（95%+ 空旷工况零干预透传），且 30 组候选动作全部严格受加减速限幅约束。

### Q15：障碍物正迎面冲过来时，支持超平面左右完全对称，怎么防止控制器陷入“迎面死锁”？
- **核心答法**：我们做了双保险防死锁：（1）在 `_refine_initial_rollout_for_obstacles` 中，一旦发现上一步移位初值会撞上障碍或卡在低速奇异区，主动评估左/右前向 S 弯弯曲初值展开（仅当两翼均不可行时才切倒车躲避），直接把 SQP 拉进非对称绕行同伦类；（2）在 `_compute_cbf_normals` 中，当正迎面接近且净距在 `(0.06, 1.0) m` 时，把法向朝一致绕行侧轻偏不超过 `20°` 并**严格重新单位化**，既打破对称又不破坏 Cauchy-Schwarz 全局保守性（且贴近障碍 `<= 0.06 m` 时自动平滑归零）。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L456-L518`（`_compute_cbf_normals`）、`L624-L701`（`_refine_initial_rollout_for_obstacles`）。
- **防翻车提示**：顺带提一句我们曾踩过“90° 侧向伪法向”和“强制限速倒车 `0.08 m/s`”的坑，前者制造 `1.1 m` 虚假松弛，后者毁掉 S3/S4 倒车救命能力。

---

## 模块四：OSQP 稀疏二次规划与实时计算加速（Q16–Q20）

### Q16：同样是 $N=16, M=6$，为什么 CasADi/IPOPT P99 要 `52.23 ms`（Pure）/ `14.40 ms`（Soft D-CBF），而你的 OSQP 只要 `4.68 ms`？
- **核心答法**：IPOPT 是通用非线性内点法，每拍都要重算非线性雅可比/海森矩阵并做稠密线性分解和回溯线搜索；而我们把问题重构成**固定稀疏度凸 LTV-QP**，采用一阶 ADMM 求解器 OSQP，配合四大加速手段：（1）二次权重矩阵 $P$ 全生命周期 **100% 恒定**，参考轨迹全进一次项 $q$；（2）预分配 CSC 稀疏拓扑与索引映射，在线零重建仅原地覆写时变非零元；（3）原始+对偶双变量热启动；（4）空旷区 1 步 QP / 近障 2 步自适应 SQP。2,000 步单核连续压测实测均值 **`1.80 ms`**、P99 **`4.68 ms`**（**`213.7 Hz`**），相对 `Pure-NMPC` 实现 **`8.76×` 均值 / `11.16×` P99 加速**，相对 `CasADi ESO-CBF-NMPC` 也有 **`5.29×` 均值 / `3.08×` P99 加速**。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L157-L363`、`outputs/phase2_frozen/tables/solver_profile_summary.csv`、`fig08_solver_latency_boxplot.png`。
- **防翻车提示**：诚实说明在 `S4_extreme_stress` 4 动障同时压境时 50 种子平均 P99 会升至 `8.23 ms`（`mean 3.93 ms`），依然远低于 20 Hz（50 ms）甚至 50 Hz（20 ms）硬实时红线。

### Q17：你论文里写 `n_z = 189`、`n_con = 293`，能现场心算一下这两个数字怎么来的吗？
- **核心答法**：完全透明可心算（$N = 16,\, N_{\text{cbf}} = 12,\, M = 6,\, n_x = 5,\, n_u = 2$）：
  - **决策变量 `n_z = 189`**：状态序列 $x_0 \dots x_{16}$ 占 $5 \times 17 = 85$；控制序列 $u_0 \dots u_{15}$ 占 $2 \times 16 = 32$；独立 D-CBF 松弛 $s_{j,k}$ 占 $6 \times 12 = 72$；合计 $85 + 32 + 72 = \mathbf{189}$。
  - **约束行数 `n_con = 293`**：初始状态等式 `5` 行 + 16 步 5 维动力学等式 `80` 行 + 控制幅值 `32` 行 + 加速度/增量限幅 `32` 行 + 初始锚定 D-CBF 不等式 `72` 行 + 松弛非负 `72` 行；合计 $5 + 80 + 32 + 32 + 72 + 72 = \mathbf{293}$。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L102-L115`、`L157-L363`。
- **防翻车提示**：如果教授问“能不能把 $x_0 \dots x_N$ 消元变成 Condensed QP”，回答：稀疏多打靶（Multiple-Shooting）的 $A$ 呈带状稀疏，ADMM 矩阵乘法 $O(N)$，且能直接把初态与状态轨迹热启动，比稠密 $O(N^3)$ 数值条件数好得多。

### Q18：什么是“零重建固定稀疏度 CSC 更新”？每一步真正改了矩阵里的哪些元素？
- **核心答法**：5 维动力学里 $v, \omega, \theta$ 三行精确 ZOH 转移系数全为常量，只有 $(p_x, p_y)$ 位置更新受当前航向和速度影响（每步仅 10 个时变雅可比非零元），加上每步每个活跃障碍物的 2 个法向分量 $(n_x, n_y)$。我们在 `_setup_osqp()` 初始化时就用占位模板一次性建好固定压缩稀疏列（CSC）结构，并记录每个时变元素在 `A.data` 数组里的整数下标（`_dyn_csc_idx`、`_cbf_csc_idx`）；在线只需把 NumPy 向量化算出的新值直接写进 `self._A_data[idx]`，调用 `osqp.update(q=..., Ax=..., l=..., u=...)`，零内存重分配、零符号分解重建。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L200-L362`、`_linearize_horizon_vec` (`L397-L445`)。
- **防翻车提示**：注意 OSQP 的 `P` 矩阵只需存**上三角 CSC**（`sp.triu(..., format="csc")`），且本架构中 $P$ 永不改变，在线连 `Px` 都不用更新。

### Q19：用 OSQP 这种一阶 ADMM 求解器，你在实战中踩过哪些别人论文里不写但致命的数值坑？
- **核心答法**：踩过四个实打实的 OSQP v1.1.3 数值暗坑并全部根治：（1）Ruiz 均衡缩放只在 `setup()` 执行一次，最初用 `1e-9` 做时变非零占位符严重扭曲缩放权重，改成 `O(0.01~0.7)` 真实量级占位后收敛提速显著；（2）等式行初始上下界不能写 `[-inf, +inf]`，必须设 `0.0 == 0.0`，否则 OSQP 误判成 `LOOSE` 约束破坏等式罚因子 `rho_vec`；（3）默认 `adaptive_rho_interval=0` 依赖系统墙钟导致跨次运行非确定性，固定为 `25` 实现位级可复现；（4）二次松弛 `w2` 过高把 `cond(P)` 顶爆至 `>2e5` 导致近障迭代超限死循环，改 L1 主导 `w1=800, w2=1500` 使条件数下降 **6.3×**。
- **代码与数据锚点**：`controllers/eso_cbf_ltv_mpc_osqp.py:L118-L138`、`docs/debugging_journal.md` Case 01。
- **防翻车提示**：这是复试里最容易让教授眼前一亮的实战题——讲清**现象 → 排查原理 → 量化前后变化**即可。

### Q20：LTV-MPC 只做 1 到 2 步 SQP 近似，怎么证明它没牺牲太多非线性的最优性？
- **核心答法**：我们专门做了 **CasADi 非线性原型 vs OSQP 线性化近似的等价性验证（`fig10_casadi_vs_osqp_equivalence`）**，在相同 `N=16, M=6, omega_o=16, cbf_gamma=0.22` 配置下对比：两者的跟踪轨迹、净距曲线和扰动估计高度吻合，在 2,000 步压测上都达到 `100.0%` 可行率，且 OSQP 把 P99 延迟从 CasADi 的 `14.40 ms` 压缩至 **`4.68 ms`（3.08× P99 加速）**；对于极少数高速弯道曲率二阶残差，再由亚毫秒级（`~0.02–0.12 ms`）的第二层精确非线性安全滤波器兜底，做到“精度近似非线性、速度超越实时线”。
- **代码与数据锚点**：`outputs/phase2_frozen/figures/fig10_casadi_vs_osqp_equivalence.png`、`outputs/phase2_frozen/tables/solver_profile_summary.csv`。
- **防翻车提示**：如实说明 LTV-MPC 依赖较好的展开初值（故配了弯曲初值展开），极端大曲率全自由度规划仍是非线性求解器的强项，但在 20 Hz 滚动时域下 1–2 步 SQP 精度已充分够用。

---

## 模块五：实验严谨性、消融设计与 MuJoCo 3D 物理验证（Q21–Q25）

### Q21：你 1,200 次蒙特卡洛实验是怎么保证对比公平、没有“挑对自己有利的随机种子”的？
- **核心答法**：四条铁律：（1）所有 6 种算法严格共享同一套确定性场景生成器 `build_scenario(scen_id, seed, randomize=True)` 和连续种子 `seed = 0..49`，**0 个种子被事后手工剔除**；（2）为排除物理无解的穿模死局，场景生成时对**所有控制器统一**施加前置几何约束——开局 `[0, 2.5] s` 障碍物距机器人 `> 1.0 m`、障碍物两两间距 `> 0.55 m`；（3）全部预测类控制器统一冻结相同的 `N=16, M=6, dt=0.05 s`；（4）50 种子零碰撞指标已直接固化进自动化单元测试 `pytest`（`test_50_monte_carlo_dynamic_obstacle_safety_and_realtime`），任何人一行命令都能复现。
- **代码与数据锚点**：`sim_core/scenarios.py`、`benchmarks/run_ablation.py`、`tests/test_cbf_safety.py:L113-L133`。
- **防翻车提示**：可以主动补一句“我们甚至用同一套 50 种子保留了全部原始明细表 `ablation_trials.csv`”。

### Q22：为什么在 S2/S3/S4 有障碍工况里，你们 `ESO-CBF-MPC (OSQP)` 的 SS-RMSE（55–90 cm）比 S1（3.48 cm）大很多？
- **核心答法**：这里的 SS-RMSE 是对**原始未绕障的 8 字名义参考轨迹**算出来的。当移动障碍物正好横穿参考轨迹或狭窄走廊逼迫绕行时，安全避障在物理上**必然要求暂时偏离名义轨迹 0.4–1.0 m**（光车体+障碍+安全裕度中心距就超过 `0.45 m`），绕过去后再迅速回归。所以有障场景下应该联合看“**碰撞率 + 可行率 + 偏离代价**”：在同样 0 碰撞的前提下，我们 S2 的 SS-RMSE 为 **`55.73 cm`**，而 `PID+APF` 高达 `188.66 cm`（被势场弹飞）；S3 我们为 **`87.71 cm`**，远优于 `PID+APF` 的 `148.88 cm`。
- **代码与数据锚点**：`outputs/phase2_frozen/tables/ablation_summary.csv`、`fig03_s2_slip_corridor_feasibility.png`、`fig04_s3_dynamic_avoidance_snapshots.png`。
- **防翻车提示**：不要把绕障期间的轨迹偏离误说成“跟踪误差变差”，明确指出它是**安全优先于跟踪的合理绕行代价**。

### Q23：消融表里 `PID+APF` 在 S2 和 S3 上也是 `0.0%` 碰撞，那费这么大劲写 OSQP+D-CBF 的意义在哪？
- **核心答法**：一看三项指标就彻底拉开代差：（1）**跟踪质量崩塌**：`PID+APF` 靠局部排斥势场暴力推离，S2/S3 稳态误差高达 `188.66 cm` / `148.88 cm`（OSQP 仅 `55.73 cm` / `87.71 cm`），且在无障 S1 上误差 `13.22 cm` 仍是 OSQP（`3.48 cm`）的 **3.8 倍**；（2）**无速度预见导致极端失效**：面对 S4 多动障汇聚+冲击，`PID+APF` 陷入局部极小并撞车（碰撞率 **`6.0%`**，最紧穿透 **`-13.87 cm`**），而 `ESO-CBF-MPC (OSQP)` 保持 **`0.0%` 碰撞（最紧净距 `+2.68 cm`）**；（3）**无显式物理约束**：APF 无法在多步视野内协同考虑加减速约束和侧滑漂移。
- **代码与数据锚点**：`outputs/phase2_frozen/tables/ablation_summary.csv`、`fig06_monte_carlo_ablation_overview.png`。
- **防翻车提示**：肯定 `PID+APF` 算力极低（`0.05 ms`）的优点，客观评价其适用边界，才显得有工程格局。

### Q24：你们在 MuJoCo 3D 物理引擎里做验证时，为什么地面摩擦系数设 `mu=0.24` 和 `4.5 N` 侧推，而不是更极端的 `mu=0.18` + `8 N`？
- **核心答法**：做实验前必须先算物理边界！小车加 `+1.5 kg` 负载后总质量 $m = 4.5\text{ kg}$，当 $\mu = 0.18$ 时，全车最大静摩擦牵引力上限仅为 $\mu m g = 0.18 \times 4.5 \times 9.81 = \mathbf{7.95\text{ N}} < 8.0\text{ N}$——超过轮胎物理极限后，哪怕上帝当控制器也会被推着无限侧滑，没有控制对比意义。将工况标定在可控强滑移区（$\mu = 0.24 \implies \mu m g \approx 10.6\text{ N}$，叠 `4.5 N` 持续侧推 + `+1.5 kg` 负载 + 双动障）后，差异立竿见影：Circle 工况下 `LTV-LQR` 和 `Pure-NMPC` **双双碰撞**，而 `ESO-CBF-MPC (OSQP)` 保持 **0 碰撞（`+7.72 cm` 净距）、侧滑窗 RMSE 仅 `0.13 cm`（比两者优 10 倍）、`r = 0.9815`**；Figure-8 工况下同样 **0 碰撞（`+11.07 cm` 净距）、P99 `2.94 ms`、`r = 0.9579`**。
- **代码与数据锚点**：`sim_core/mujoco_env.py`、`benchmarks/run_phase2_mujoco.py`、`outputs/phase2_frozen/tables/phase2_mujoco_results.json`、`fig09_mujoco_physics_validation.png`。
- **防翻车提示**：记住这笔手算 $\mu m g$ 的物理体检故事，教授非常喜欢懂物理边界而不是盲目堆参数的学生。

### Q25：你们的仿真模型和控制器用的是同一套 5 维方程，会不会存在“自己考自己（Inverse Crime）”的嫌疑？
- **核心答法**：我们特意设计了两重“跨模型考场”来打破 Inverse Crime：（1）**Phase 2 的 MuJoCo 3D 刚体物理引擎**——底层是连续接触摩擦、轮地滑移、刚体惯量与外力施加，完全不包含我们的 5 维方程，结果 LESO 侧滑估计相关性仍高达 `0.9815` 且双工况零碰撞；（2）**Phase 3 的 ROS 2 脏数据故障注入闭环**——故意把被控对象时间常数放大 `30%`（模型失配），叠加 `40 ms` 通信延迟、`18%` 轮速打滑、IMU 零偏、12% 丢帧、0.4 s 遮挡黑屏与 180° 反光跳变，同样零碰撞通过。
- **代码与数据锚点**：`outputs/phase2_frozen/tables/phase2_mujoco_results.json`、`tests/test_phase3_ros2_core.py`（`test_dual_rate_runtime_dirty_data_closed_loop_sim2real_stress`）。
- **防翻车提示**：同时坦诚“仿真再严苛也测不出真车电机静摩擦死区和现场光照反光”，顺势引出 Phase 3 的实车 4 步标定清单。

---

## 模块六：ROS 2 Jazzy、多传感器融合与 Sim2Real 实车落地（Q26–Q30）

### Q26：OSQP 都能跑到 213 Hz 了，为什么你在 ROS 2 里仍然让冻结 MPC 跑 20 Hz，而把 EKF 和看门狗放到 50 Hz？
- **核心答法**：这是刻意的**双速率解耦设计**。Phase 2 冻结标定的 MPC 是在 `dt = 0.05 s`（20 Hz）、`N = 16`（`0.80 s` 视野）和 `cbf_gamma = 0.22` 下验证过 1,200 次零碰撞的。如果盲目把 MPC 硬改到 50 Hz（`dt = 0.02 s`）而不改 `N` 和 `gamma`，预测视野会直接腰斩到 `0.32 s`、单步衰减率等效加倍，破坏冻结性能；而把 **EKF 融合、超时看门狗与 `/cmd_vel` 保活跑在 50 Hz（20 ms）**，既保证断联/急停 20 ms 内刹车和底层电机不超时，又 1:1 锁定了 Phase 2 的零碰撞参数。
- **代码与数据锚点**：`ros2_ws/src/eso_cbf_nmpc_ros2/eso_cbf_nmpc_ros2/core/controller_runtime.py`、`config_models.py`、`docs/phase3_sim2real_guide.md` §1.1。
- **防翻车提示**：如果教授问“能不能 50 Hz 求解但预测步长保持 0.05 s”，回答可以（非均匀步长 / 重算 LESO 离散增益），但会打破 `controllers/` 冻结边界，当前双速率解耦工程性价比最高。

### Q27：俯视 USB 相机识别 ArUco 经常出现反光 180° 翻转跳变和短暂遮挡，你的 EKF 是怎么扛住的？
- **核心答法**：三道防线：（1）**几何前置过滤**（`OverheadArucoMapper`）：拒绝像素面积过小、世界边长畸变或越界的误检；（2）**卡方 + 偏航双门限拒止**（`DiffDriveEKF.update_aruco`）：对位置新息做 2 自由度 Mahalanobis 门限校验（$\chi^2 \le 13.82$），同时对航向新息做 `|r_theta| <= 0.65 rad` 硬截断，直接把 180° 翻转飞点挡在门外，且全程使用 **Joseph 形式协方差更新**保证 $P$ 严格对称正定；（3）**遮挡自然膨胀与平滑重锁**：连续遮挡 `0.4–0.5 s` 期间仅靠 `/odom`+`/imu` 推演，$P$ 随过程噪声自然放大，相机恢复瞬间真位姿自动落回卡方门内无缝重锁；若人手把小车搬去新位置，连续 8 帧自洽聚类后触发受控重初始化。
- **代码与数据锚点**：`ros2_ws/src/eso_cbf_nmpc_ros2/eso_cbf_nmpc_ros2/core/aruco_geometry.py`、`ekf_fusion.py`、`tests/test_phase3_ros2_core.py`。
- **防翻车提示**：别忘了讲清 EKF 融合输出的是 5 维状态 `[x,y,theta,v,omega]`，随后再送入冻结控制器内部的 `DiscreteLESO` 估计集总扰动——两者分工清晰，互不替代。

### Q28：你提到在 Phase 3 脏数据测试里抓出过“障碍物测速噪声放大 42 倍”的坑，具体怎么算出来的、怎么修的？
- **核心答法**：30 Hz 俯视相机（$\Delta t = 1/30\text{ s}$）只要有 `1.2 cm` 像素投影噪声，直接做一帧差分 $(p_k - p_{k-1})/\Delta t$，单轴测速标准差就是 $\sqrt{2}\times 0.012 / 0.0333 \approx \mathbf{0.51\text{ m/s}}$（噪声被放大 **42 倍**），实测峰值速度误差飙到 `0.633 m/s`（真速 `0.316 m/s` 的 2 倍），导致 0.6 s 预测视野里障碍物凭空乱跳 20 cm，把 D-CBF 诱导进真障碍里撞车。修复方法是换成经典恒速 **Alpha-Beta 滤波器**（`pos_alpha = 0.30, vel_beta = 0.04`）并将遮挡外推上限提高到 `0.45 s`，实测测速误差骤降 **8 倍**（均值 `0.031 m/s`），且对恒速动障零稳态滞后。
- **代码与数据锚点**：`ros2_ws/src/eso_cbf_nmpc_ros2/eso_cbf_nmpc_ros2/core/obstacle_tracker.py`、`docs/debugging_journal.md` Case 07。
- **防翻车提示**：如果追问“为什么不用卡尔曼滤波追踪障碍物”，答：固定采样周期恒速模型的稳态卡尔曼滤波在数学上就等价于 Alpha-Beta 滤波，计算更轻且仅 2 个直观旋钮。

### Q29：你在 ROS 2 双速率与 Ubuntu 多节点联调里抓出的“二次限斜率滞后”和“异步延迟画龙极限环”分别是什么原理？
- **核心答法**：这两个坑层层递进：（1）**离线双速率二次限斜率滞后（Case 08）**——冻结 20 Hz MPC 已限好 `a_max * 0.05 = 0.075 m/s`，若 50 Hz 看门狗再按同值 `a_max * 0.02` 截断，会把合法单步指令切成 3 拍阶梯波叠加 ~25 ms 滞后，导致 5 种子脏数据碰撞 `4/5`；按双速率比 `mpc_dt / pub_dt` 放宽单拍保护上限后立刻归零（`0/5`）；（2）**Ubuntu 真实多节点延迟极限环（Case 09）**——3 个独立 ROS 2 节点异步定时排队额外吃掉 `20–35 ms`，叠 `40 ms` 延迟使总滞后达 `60–75 ms`，高带宽冻结 LESO（`omega_o=16`）误把延迟当巨幅反相扰动（`d_w` 飙至 `±5.2 rad/s²`）诱发画龙；我们在 `ros2_ws/` 内加入**时间对齐标称 Smith 预测器**（`cmd_latency_comp_s`）+ `/imu` 事件同步发布 + 优先发 `/cmd_vel` 再序列化 RViz2，将 `d_w` 压回 `[-1.02, +1.89]`、倒车率从 `17.3%` 砍半至 `7.4%`，全程不动冻结算法一行代码。
- **代码与数据锚点**：`ros2_ws/src/eso_cbf_nmpc_ros2/eso_cbf_nmpc_ros2/core/{config_models,controller_runtime}.py`、`outputs/phase3_ros2_ubuntu/figures/ros2_delay_limit_cycle_{before,after}.png`、`docs/debugging_journal.md` Case 08 & 09。
- **防翻车提示**：如实说明 `ros2_8scenarios_summary.csv` 中 7/8 组保持正净距（`+3.7` 至 `+11.0 cm`），仅 `S3 Noisy` 在 0.4 s 遮挡叠 `15 mm` 噪点时出现 `-1.9 cm` 估计微侵，展现严谨态度。

### Q30：你们现在实车硬件跑过吗？下一步上 T3 实体小车你最担心哪 3 个问题，打算怎么排查？
- **核心答法**：**坦诚汇报现状**：目前算法与 MuJoCo 3D 物理闭环已冻结验证，**Ubuntu 24.04 + ROS 2 Jazzy 全链路多节点实测（8 组 Clean/Noisy 录屏、50.1–50.3 Hz `/cmd_vel`、100% OSQP 可行与 E-Stop 急停）及 23/23 `pytest` 单测均已跑通归档**，**实体 T3 小车场地硬件实验暂未上电**。上真车最担心也已做好预案的 3 个问题：（1）**电机静摩擦死区与真实 $\tau_v/\tau_\omega$ 偏差**——先架空轮子测极性与急停，再落地做 0.01 m/s 步进测死区（写入 `deadzone_v`）和阶跃响应辨识 `tau_v`；（2）**俯视光照反光与标定误差**——关自动对焦/曝光，用 `compute_planar_homography` 确保四点标定 RMS `< 15 mm`，靠 EKF 卡方+偏航门限拦反光跳变；（3）**跨机 Wi-Fi 抖动与异步延迟**——已配好 `rmw_cyclonedds_cpp` 单播 XML、`cmd_latency_comp_s` Smith 延迟补偿与 `0.25 s` 超时断流自动归零看门狗 + 话题软急停 `/eso_cbf/estop`。
- **代码与数据锚点**：`docs/phase3_sim2real_guide.md`、`ros2_ws/cyclonedds_jazzy_t3.xml`、`ros2_ws/src/eso_cbf_nmpc_ros2/config/t3_real_params.yaml`、`outputs/video/`。
- **防翻车提示**：**绝对不要吹牛说“已经跑过真车”**！坦诚汇报已做到 Ubuntu 真 ROS 2 多节点闭环 + 完备实车预案，反而最显真诚和工程素养。
