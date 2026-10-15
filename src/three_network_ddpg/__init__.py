"""Optimized three-network deterministic policy-gradient implementation."""

from .config import ExperimentConfig
from .trainer import Trainer, TrainingResult

__all__ = ["ExperimentConfig", "Trainer", "TrainingResult"]
__version__ = "0.1.0"
