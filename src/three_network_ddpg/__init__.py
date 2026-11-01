"""Optimized three-network deterministic policy-gradient implementation."""

from .config import ExperimentConfig
from .grid_search import (
    GridSearchPlan,
    GridSearchResult,
    build_explicit_grid_plan,
    build_grid_plan,
    leaderboard_html,
    read_grid_leaderboard,
    refresh_grid_reports,
    run_grid_search,
)
from .trainer import Trainer, TrainingResult

__all__ = [
    "ExperimentConfig",
    "GridSearchPlan",
    "GridSearchResult",
    "Trainer",
    "TrainingResult",
    "build_explicit_grid_plan",
    "build_grid_plan",
    "leaderboard_html",
    "read_grid_leaderboard",
    "refresh_grid_reports",
    "run_grid_search",
]
__version__ = "0.1.0"
