# Project Workspace Rules — ESO-CBF-NMPC Mobile Robot

> 本文件由 Antigravity 在打开新对话时**自动加载**，用于保证跨对话的工程一致性、调试效率与防漂移规范。

## 1. 跨对话强制开场与收尾动作
- **开场必读**：每个新对话开始干活前，必须先读取根目录的 `PROJECT_STATE.md`（并视情况执行 `git status -s` / `git log -n 5 --oneline`），以仓库当前状态和冻结数据作为唯一事实来源。
- **收尾同步**：完成任何阶段里程碑或重要改动后，及时更新 `PROJECT_STATE.md`（冻结指标、排雷清单、下一步待办）并提交干净的 Git commit。

## 2. 环境与平台硬约束
- **Python 虚拟环境**：统一使用 `.venv\Scripts\python.exe`（Python 3.12 via `uv`），不要使用系统全局 Python。
- **Windows 多进程防 OOM**：所有使用 `ProcessPoolExecutor` 的脚本，必须在 `import numpy` **之前**将 `OMP_NUM_THREADS / OPENBLAS_NUM_THREADS / MKL_NUM_THREADS / NUMEXPR_NUM_THREADS` 置为 `"1"`，默认 `--workers` 不超过 `min(4, cpu_count - 1)`。
- **回归校验**：任何影响控制器、仿真模型或评测脚本的修改，必须保证 `.venv\Scripts\python.exe -m pytest -v` 全部通过且零 Warning。

## 3. 核心代码冻结边界
- `controllers/` 与 `sim_core/` 在 Phase 2 验证通过后**处于冻结状态**。
- 如确需微调控制律或核心参数，**必须先**在失败单点复现并向用户汇报关键指标（碰撞率、最紧净距、RMSE、平滑度、OSQP 均值/P99 耗时、安全滤波触发率），获得用户明确同意后再修改。
- Phase 3（ROS 2 Jazzy 封装）必须直接复用 `controllers/` 中的冻结实现，严禁复制一份分叉的控制数学代码。

## 4. 三层测试金字塔（禁止盲目重跑全量种子）
调试或定位 bug 时严格遵守以下顺序，严禁每次微调就重跑 50 种子全量消融：
1. **L1 单点秒级复现（2~5 s）**：只跑指定失败 `(scenario, seed)`，输出至临时实验目录 `debug_tmp`：
   ```powershell
   .venv\Scripts\python.exe benchmarks\run_ablation.py --exp-name debug_tmp --scenarios S3_dynamic_crossing --seeds 31 44 --controllers eso_cbf_mpc_osqp --skip-pareto --skip-canonical
   ```
2. **L2 困难边界回归集（15~20 s）**：在少量关键边界种子上对比改动前后差异，确认无跨场景副作用（如改善 S2 不能恶化 S3/S4）。
3. **L3 全量基准（冻结后仅跑 1 次）**：仅在代码冻结、准备更新论文图表或打 Git tag 时跑全量 50 种子，且所有对比基线必须共享同一份确定性种子集（`seed = 0..49`，禁止事后手工剔除不利种子）。

## 5. `outputs/` 目录与出图规范
- 所有脚本统一通过 `benchmarks/output_layout.py` 管理路径，结构为：
  `outputs/<exp_name>/{tables, data, figures, animations}/`
  - 每次独立实验使用独立的 `<exp_name>`（如 `phase1_baselines`、`phase2_frozen`、`phase3_ros2_xxx`、`debug_tmp`），严禁覆盖已冻结里程碑目录；
  - **表格**（`.csv`/`.json`）放 `tables/`，**原始轨迹数据**（`.npz`）放 `data/`，**静态图**（300 DPI `.png`）放 `figures/`，**动图**（`.gif`）放 `animations/`。
- **暂不生成 PDF**：日常迭代有 `.png` / `.gif` 即可，默认关闭 `.pdf` 导出；后期写论文需要矢量图时再传 `--export-pdf` 批量生成。
- `.gitignore` 默认忽略大体积 `.npz`、`.gif`、`.pdf` 及 `outputs/debug_*/`，仅将核心 `.csv`/`.json` 表格和 `.png` 静态图纳入 Git 版本追踪。

## 6. 多代理协作与物理体检规范
- **禁止并发改核心代码**：严禁同时派多个子代理修改 `controllers/` 或 `sim_core/`。
- **文档同步流水线**：遵循“核心代码冻结 → 跑最终基准 → 更新文档/出图 → 派只读审查子代理核对公式/行号/参数一致性”。
- **物理与数值先体检**：新增场景先手算物理边界（如 `mu*m*g` 轮胎牵引上限、执行器饱和）；新增求解器先在单元测试里断言 `status_val`、条件数、零 Warning 与单步耗时。
