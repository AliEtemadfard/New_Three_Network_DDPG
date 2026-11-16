"""Algorithm B: stochastic Actor and independent semi-gradient critics."""

from .config import ExperimentConfig
from .trainer import Trainer, TrainingResult

__all__ = ["ExperimentConfig", "Trainer", "TrainingResult"]
__version__ = "0.1.0"
