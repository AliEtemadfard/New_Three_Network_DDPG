"""Two deterministic policies and two own-policy critics with replay value memory."""

from .config import ExperimentConfig
from .trainer import Trainer, TrainingResult

__all__ = ["ExperimentConfig", "Trainer", "TrainingResult"]
