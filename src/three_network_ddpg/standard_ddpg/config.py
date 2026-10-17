"""Resolved configuration for the standard DDPG comparison baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class DDPGConfig:
    """Every effective choice used by the standard DDPG baseline.

    Defaults follow OpenAI Spinning Up's PyTorch DDPG configuration. The
    ``warmup_steps`` field corresponds to its ``start_steps`` argument.
    """

    experiment_name: str = "halfcheetah-standard-ddpg"
    environment_id: str = "HalfCheetah-v5"
    training_seed: int = 1
    evaluation_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    total_environment_steps: int = 1_000_000
    warmup_steps: int = 10_000
    update_after: int = 1_000
    update_every: int = 50
    gradient_updates_per_cycle: int = 50
    batch_size: int = 100
    replay_capacity: int = 1_000_000
    gamma: float = 0.99
    polyak: float = 0.995

    actor_learning_rate: float = 1e-3
    critic_learning_rate: float = 1e-3
    hidden_layers: tuple[int, ...] = (256, 256)
    activation: str = "relu"
    initialization: str = "pytorch_default"
    optimizer: str = "adam"
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    adam_weight_decay: float = 0.0
    adam_amsgrad: bool = False
    gradient_clipping: float | None = None

    exploration_noise: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "gaussian",
            "std_fraction_of_action_scale": 0.1,
            "clip_to_action_bounds": True,
        }
    )
    bootstrap_on_truncation: bool = True
    evaluation_frequency: int = 2_500
    evaluation_episodes: int = 5
    metrics_frequency: int = 100
    progress_frequency: int = 1_000
    checkpoint_frequency: int = 5_000
    device: str = "auto"
    torch_deterministic: bool = True
    cudnn_benchmark: bool = False
    max_episode_steps: int | None = None
    save_checkpoint: bool = True
    output_root: str = "outputs"

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> DDPGConfig:
        normalized = dict(values)
        normalized.pop("resolved_device", None)
        for key in ("evaluation_seeds", "hidden_layers", "adam_betas"):
            if key in normalized:
                normalized[key] = tuple(normalized[key])
        config = cls(**normalized)
        config.validate()
        return config

    def validate(self) -> None:
        if not self.experiment_name or Path(self.experiment_name).name != self.experiment_name:
            raise ValueError("experiment_name must be one non-empty path segment")
        positive_ints = {
            "total_environment_steps": self.total_environment_steps,
            "update_every": self.update_every,
            "gradient_updates_per_cycle": self.gradient_updates_per_cycle,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay_capacity,
            "evaluation_frequency": self.evaluation_frequency,
            "evaluation_episodes": self.evaluation_episodes,
            "metrics_frequency": self.metrics_frequency,
            "progress_frequency": self.progress_frequency,
            "checkpoint_frequency": self.checkpoint_frequency,
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.warmup_steps < 0 or self.update_after < 0:
            raise ValueError("warmup_steps and update_after cannot be negative")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be at least batch_size")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= self.polyak < 1.0:
            raise ValueError("polyak must be in [0, 1)")
        if self.actor_learning_rate <= 0 or self.critic_learning_rate <= 0:
            raise ValueError("Learning rates must be positive")
        if any(beta < 0 or beta >= 1 for beta in self.adam_betas):
            raise ValueError("Adam beta values must be in [0, 1)")
        if self.adam_eps <= 0 or self.adam_weight_decay < 0:
            raise ValueError("Adam epsilon must be positive and weight decay non-negative")
        if self.training_seed in self.evaluation_seeds:
            raise ValueError("training_seed and evaluation_seeds must be disjoint")
        if len(set(self.evaluation_seeds)) != len(self.evaluation_seeds):
            raise ValueError("evaluation_seeds must be unique")
        if len(self.evaluation_seeds) != self.evaluation_episodes:
            raise ValueError("evaluation_seeds must contain one seed per evaluation episode")
        if not self.hidden_layers or any(width <= 0 for width in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive widths")
        if self.activation != "relu":
            raise ValueError("The baseline supports only activation='relu'")
        if self.initialization != "pytorch_default":
            raise ValueError("The baseline supports only PyTorch default initialization")
        if self.optimizer != "adam":
            raise ValueError("The baseline supports only optimizer='adam'")
        if self.gradient_clipping is not None and self.gradient_clipping <= 0:
            raise ValueError("gradient_clipping must be positive or None")
        if self.max_episode_steps is not None and self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive or None")
        required_noise = {"type", "std_fraction_of_action_scale", "clip_to_action_bounds"}
        if set(self.exploration_noise) != required_noise:
            raise ValueError(f"exploration_noise must contain exactly {sorted(required_noise)}")
        if self.exploration_noise["type"] != "gaussian":
            raise ValueError("The baseline supports only Gaussian exploration noise")
        if float(self.exploration_noise["std_fraction_of_action_scale"]) < 0:
            raise ValueError("exploration noise scale cannot be negative")
        if self.exploration_noise["clip_to_action_bounds"] is not True:
            raise ValueError("Exploratory actions must be clipped to action bounds")
        if not self.bootstrap_on_truncation:
            raise ValueError("The baseline bootstraps on time-limit truncation")
        if self.torch_deterministic and self.cudnn_benchmark:
            raise ValueError("cudnn_benchmark must be false for deterministic execution")

    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        requested = torch.device(self.device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        return requested

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["algorithm"] = "standard_ddpg"
        result["evaluation_seeds"] = list(self.evaluation_seeds)
        result["hidden_layers"] = list(self.hidden_layers)
        result["adam_betas"] = list(self.adam_betas)
        result["resolved_device"] = str(self.resolved_device())
        result["output_root"] = str(Path(self.output_root))
        return result
