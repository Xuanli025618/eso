"""Bridge that imports the frozen Phase 2 `controllers` and `sim_core` packages without duplication.

Rules enforced (see repo AGENTS.md):
- Phase 3 ROS 2 nodes MUST reuse the frozen `controllers/` and `sim_core/` implementation directly.
- Never copy/fork mathematical control code into `ros2_ws/`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace


def _looks_like_repo_root(path: Path) -> bool:
    return (
        (path / "controllers" / "eso_cbf_ltv_mpc_osqp.py").is_file()
        and (path / "sim_core" / "robot_model.py").is_file()
    )


def ensure_repo_on_path(repo_root: str | Path | None = None) -> Path | None:
    """Ensure the repository root containing `controllers/` and `sim_core/` is importable.

    Resolution order:
    1. Explicit `repo_root` argument.
    2. Environment variable `ESO_CBF_REPO_ROOT`.
    3. Already importable in current Python environment (e.g. `pip install -e .`).
    4. Walk ancestors of this file (works seamlessly with `colcon build --symlink-install`).
    5. Walk ancestors of current working directory.
    """
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root).resolve())

    env_root = os.environ.get("ESO_CBF_REPO_ROOT")
    if env_root:
        candidates.append(Path(env_root).resolve())

    for cand in candidates:
        if _looks_like_repo_root(cand):
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return cand

    # Check if already installed (e.g. via `pip install -e .`)
    try:
        import controllers.eso_cbf_ltv_mpc_osqp as _mod  # noqa: F401
        import sim_core.robot_model as _sim  # noqa: F401

        detected = Path(_mod.__file__).resolve().parent.parent
        return detected
    except ImportError:
        pass

    # Walk upward from both this module and cwd
    search_starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for start in search_starts:
        for parent in (start, *start.parents):
            if _looks_like_repo_root(parent):
                if str(parent) not in sys.path:
                    sys.path.insert(0, str(parent))
                return parent

    raise ImportError(
        "Could not locate frozen `controllers/` and `sim_core/` packages. "
        "Run `pip install -e <repo_root>` or set ESO_CBF_REPO_ROOT=<repo_root>."
    )


def load_frozen_modules(repo_root: str | Path | None = None) -> SimpleNamespace:
    """Import and return the exact frozen Phase 2 classes/functions."""
    root = ensure_repo_on_path(repo_root)

    from sim_core.robot_model import RobotParams, clip_control, rk4_step_perturbed, wrap_angle
    from sim_core.scenarios import DynamicObstacle, ObstacleSnapshot
    from sim_core.trajectories import CircleTrajectory, FigureEightTrajectory
    from controllers.baselines import ControlOutput
    from controllers.eso_observer import DiscreteLESO
    from controllers.eso_cbf_ltv_mpc_osqp import ESOCBFLTVMPCController

    return SimpleNamespace(
        repo_root=root,
        RobotParams=RobotParams,
        clip_control=clip_control,
        rk4_step_perturbed=rk4_step_perturbed,
        wrap_angle=wrap_angle,
        DynamicObstacle=DynamicObstacle,
        ObstacleSnapshot=ObstacleSnapshot,
        CircleTrajectory=CircleTrajectory,
        FigureEightTrajectory=FigureEightTrajectory,
        ControlOutput=ControlOutput,
        DiscreteLESO=DiscreteLESO,
        ESOCBFLTVMPCController=ESOCBFLTVMPCController,
    )
