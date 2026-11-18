"""Four independently trained networks; isolated from Algorithm B's training code."""

from .config import ExperimentConfig
from .trainer import Trainer, TrainingResult

__all__ = ["ExperimentConfig", "Trainer", "TrainingResult"]
