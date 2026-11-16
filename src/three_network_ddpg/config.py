"""Experiment configuration with no hidden experimental defaults."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class ExperimentConfig:
    """Every effective choice used by a training run."""

    experiment_name: str = "halfcheetah-semi-gradient_20261116_v1"
    environment_id: str = "HalfCheetah-v5"
    training_seed: int = 1
    evaluation_seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
    total_environment_steps: int = 500000
    warmup_steps: int = 25_000
    batch_size: int = 256
    replay_capacity: int = 1_000_000
    gamma: float = 0.99

    algorithm_variant: str = "symmetric_semi_gradient_stochastic_actor_v1"
    # Persisted identities reject incompatible historical checkpoints.
    q_objective: str = "independent_cross_bootstrap_semi_gradient_v1"
    network_initialization_seeds: tuple[int, int, int] = (1_001, 2_001, 3_001)

    actor_learning_rate: float = 2.5e-06
    critic_learning_rate: float = 0.0005
    target_critic_learning_rate: float = 0.0005
    actor_update_frequency: int = 1
    critic_update_frequency: int = 1
    target_critic_update_frequency: int = 1
    actor_disagreement_penalty: float = 0.5
    # State-dependent Gaussian before tanh; the Actor always maximizes minimum Q.
    actor_initial_std: float = 0.1
    actor_log_std_min: float = -5.0
    actor_log_std_max: float = 2.0
    actor_sampling_seed: int = 5_001
    save_best_checkpoint: bool = True
    keep_periodic_checkpoints: bool = False
    compact_training_metrics: bool = True
    intermediate_figures: bool = False
    # Zero disables the held-out first-order stability diagnostic. A positive
    # value evaluates the board inequality every N environment steps.
    stability_diagnostic_frequency: int = 1000
    actor_saturation_stop_threshold: float | None = 0.9
    actor_saturation_stop_patience: int = 3
    actor_saturation_stop_minimum_step: int = 40_000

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
            "std_fraction_of_action_scale": 0.0,
            "clip_to_action_bounds": True,
        }
    )
    bootstrap_on_truncation: bool = True
    evaluation_frequency: int = 10000
    evaluation_episodes: int = 10
    metrics_frequency: int = 500
    progress_frequency: int = 1_000
    checkpoint_frequency: int = 25000
    device: str = "auto"
    torch_deterministic: bool = True
    cudnn_benchmark: bool = False
    max_episode_steps: int | None = None
    save_checkpoint: bool = True
    output_root: str = "outputs"

    @staticmethod
    def normalize_legacy_fields(values: dict[str, Any]) -> dict[str, Any]:
        """Accept inactive fields in saved B configs; reject experimental settings."""
        normalized = dict(values)
        inactive = {
            "q_regularizer_coefficient": 0.0,
            "q_regularizer_schedule": "constant",
            "q_regularizer_floor": 0.0,
            "q_regularizer_decay_end_step": None,
            "critic_q_entropy_coefficient": 0.0,
            "target_q_entropy_coefficient": 0.0,
            "q_entropy_temperature": 1.0,
            "q_entropy_num_actions": 16,
            "q_entropy_seed": 4001,
        }
        for key, expected in inactive.items():
            if key in normalized and normalized.pop(key) != expected:
                raise ValueError(f"Unsupported legacy setting: {key}")
        return normalized

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> ExperimentConfig:
        """Build a validated config from the notebook's editable dictionary."""
        normalized = cls.normalize_legacy_fields(values)
        for key in (
            "evaluation_seeds",
            "hidden_layers",
            "adam_betas",
            "network_initialization_seeds",
        ):
            if key in normalized:
                normalized[key] = tuple(normalized[key])
        config = cls(**normalized)
        config.validate()
        return config

    def validate(self) -> None:
        if self.q_objective != "independent_cross_bootstrap_semi_gradient_v1":
            raise ValueError("q_objective must be independent_cross_bootstrap_semi_gradient_v1")
        if self.algorithm_variant != "symmetric_semi_gradient_stochastic_actor_v1":
            raise ValueError(
                "algorithm_variant must be symmetric_semi_gradient_stochastic_actor_v1"
            )
        if not self.experiment_name or Path(self.experiment_name).name != self.experiment_name:
            raise ValueError("experiment_name must be one non-empty path segment")
        positive_ints = {
            "total_environment_steps": self.total_environment_steps,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay_capacity,
            "actor_update_frequency": self.actor_update_frequency,
            "critic_update_frequency": self.critic_update_frequency,
            "target_critic_update_frequency": self.target_critic_update_frequency,
            "evaluation_frequency": self.evaluation_frequency,
            "evaluation_episodes": self.evaluation_episodes,
            "metrics_frequency": self.metrics_frequency,
            "progress_frequency": self.progress_frequency,
            "checkpoint_frequency": self.checkpoint_frequency,
            "actor_saturation_stop_patience": self.actor_saturation_stop_patience,
            "actor_saturation_stop_minimum_step": self.actor_saturation_stop_minimum_step,
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.stability_diagnostic_frequency < 0:
            raise ValueError("stability_diagnostic_frequency cannot be negative")
        if not all(
            math.isfinite(value)
            for value in (self.actor_initial_std, self.actor_log_std_min, self.actor_log_std_max)
        ):
            raise ValueError("Actor standard deviation parameters must be finite")
        if self.actor_initial_std <= 0 or not (
            self.actor_log_std_min < self.actor_log_std_max
            and self.actor_log_std_min <= math.log(self.actor_initial_std) <= self.actor_log_std_max
        ):
            raise ValueError("Actor initial std must be positive and inside the log-std bounds")
        if (
            type(self.actor_sampling_seed) is not int
            or not 0 <= self.actor_sampling_seed < 2**63 - 2
        ):
            raise ValueError("actor_sampling_seed must be an integer in [0, 2**63 - 2)")
        if self.actor_disagreement_penalty != 0.5:
            raise ValueError(
                "actor_disagreement_penalty must be 0.5 for the minimum-Q Actor objective"
            )
        if float(self.exploration_noise.get("std_fraction_of_action_scale", -1)) != 0.0:
            raise ValueError("Stochastic cases use policy sampling without external action noise")
        if type(self.save_best_checkpoint) is not bool:
            raise ValueError("save_best_checkpoint must be boolean")
        for name in (
            "compact_training_metrics",
            "intermediate_figures",
            "keep_periodic_checkpoints",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if (
            self.actor_saturation_stop_threshold is not None
            and not 0.0 < (self.actor_saturation_stop_threshold) <= 1.0
        ):
            raise ValueError("actor_saturation_stop_threshold must be in (0, 1] or None")
        initialization_seeds = self.network_initialization_seeds
        if len(initialization_seeds) != 3:
            raise ValueError("network_initialization_seeds must contain exactly three seeds")
        if any(seed < 0 for seed in initialization_seeds):
            raise ValueError("network initialization seeds cannot be negative")
        if len(set(initialization_seeds)) != 3:
            raise ValueError("Actor, Critic, and Target Critic initialization seeds must differ")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be at least batch_size")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        learning_rates = (
            self.actor_learning_rate,
            self.critic_learning_rate,
            self.target_critic_learning_rate,
        )
        if any(not math.isfinite(rate) or rate <= 0 for rate in learning_rates):
            raise ValueError("All learning rates must be positive")
        if any(coefficient < 0 for coefficient in self.adam_betas):
            raise ValueError("Adam beta values cannot be negative")
        if any(coefficient >= 1 for coefficient in self.adam_betas):
            raise ValueError("Adam beta values must be less than one")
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
            raise ValueError("The reference algorithm confirms only activation='relu'")
        if self.initialization != "pytorch_default":
            raise ValueError("The reference algorithm confirms only PyTorch default initialization")
        if self.optimizer != "adam":
            raise ValueError("The reference algorithm confirms only optimizer='adam'")
        if self.gradient_clipping is not None and self.gradient_clipping <= 0:
            raise ValueError("gradient_clipping must be positive or None")
        if self.max_episode_steps is not None and self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive or None")
        noise = self.exploration_noise
        required = {"type", "std_fraction_of_action_scale", "clip_to_action_bounds"}
        if set(noise) != required:
            raise ValueError(f"exploration_noise must contain exactly {sorted(required)}")
        if noise["type"] != "gaussian":
            raise ValueError("The reference algorithm confirms only Gaussian exploration noise")
        if float(noise["std_fraction_of_action_scale"]) < 0:
            raise ValueError("exploration noise scale cannot be negative")
        if noise["clip_to_action_bounds"] is not True:
            raise ValueError("The reference algorithm clips exploratory actions to action bounds")
        if not self.bootstrap_on_truncation:
            raise ValueError("The reference algorithm bootstraps on truncation")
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
        result["evaluation_seeds"] = list(self.evaluation_seeds)
        result["hidden_layers"] = list(self.hidden_layers)
        result["adam_betas"] = list(self.adam_betas)
        result["network_initialization_seeds"] = list(self.network_initialization_seeds)
        result["resolved_device"] = str(self.resolved_device())
        result["output_root"] = str(Path(self.output_root))
        return result
