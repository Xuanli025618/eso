"""Standardized experiment output directory layout helper.

All benchmark and plotting scripts write artifacts under:
    outputs/<exp_name>/
        ├── tables/      # Aggregated metrics and per-trial tables (.csv, .json)
        ├── data/        # Raw numerical trace arrays (.npz)
        ├── figures/     # Static publication figures (.png, optional .pdf)
        └── animations/  # Dynamic rollout animations (.gif)

Separating artifacts by experiment name prevents new tuning/Sim2Real runs from
overwriting frozen milestone results, while separating tables/data/figures/animations
keeps paper writing, PPT preparation, and Git version control clean.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUTS_ROOT = ROOT / "outputs"


@dataclass(frozen=True)
class ExperimentDirs:
    """Resolved artifact subdirectories for a single experiment."""

    root: Path
    tables: Path
    data: Path
    figures: Path
    animations: Path

    def ensure_tables(self) -> Path:
        self.tables.mkdir(parents=True, exist_ok=True)
        return self.tables

    def ensure_data(self) -> Path:
        self.data.mkdir(parents=True, exist_ok=True)
        return self.data

    def ensure_figures(self) -> Path:
        self.figures.mkdir(parents=True, exist_ok=True)
        return self.figures

    def ensure_animations(self) -> Path:
        self.animations.mkdir(parents=True, exist_ok=True)
        return self.animations


def resolve_experiment_dirs(
    exp_name: str,
    out_dir: Path | None = None,
    base_dir: Path = DEFAULT_OUTPUTS_ROOT,
) -> ExperimentDirs:
    """Resolve structured output directories for ``exp_name`` or an explicit ``out_dir``."""
    exp_root = out_dir if out_dir is not None else (base_dir / exp_name)
    return ExperimentDirs(
        root=exp_root,
        tables=exp_root / "tables",
        data=exp_root / "data",
        figures=exp_root / "figures",
        animations=exp_root / "animations",
    )


def find_artifact(preferred: Path, fallback_root: Path | None = None) -> Path:
    """Locate an input artifact in the structured subfolder, falling back to a flat root if present."""
    if preferred.exists():
        return preferred
    if fallback_root is not None:
        legacy = fallback_root / preferred.name
        if legacy.exists():
            return legacy
    return preferred
