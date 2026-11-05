"""Experiment configuration with no hidden experimental defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class ExperimentConfig:
    """Every effective choice used by a training run."""

    experiment_name: str = "halfcheetah-optimized"
    environment_id: str = "HalfCheetah-v5"
    training_seed: int = 1
    evaluation_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    total_environment_steps: int = 1_000_000
    warmup_steps: int = 25_000
    batch_size: int = 256
    replay_capacity: int = 1_000_000
    gamma: float = 0.99

    actor_learning_rate: float = 1e-6
    critic_learning_rate: float = 4e-5
    target_critic_learning_rate: float = 4e-5
    actor_update_frequency: int = 1
    critic_update_frequency: int = 1
    target_critic_update_frequency: int = 1
    # Zero disables the first-order learning-rate-ratio diagnostic. A positive
    # value evaluates the board inequality every N environment steps.
    lr_ratio_diagnostic_frequency: int = 0

    # REMOVED CRITIC AGREEMENT TERM: retained only to load older configs; it is a no-op.
    critic_agreement_coefficient: float = 0.0
    critic_value_coefficient: float = 0.0  # beta_c * sqrt(mean_batch(Q_c(s,a)^2))
    critic_value_coefficient_schedule: str = "constant"
    critic_value_coefficient_floor: float = 0.0
    critic_value_decay_end_step: int | None = None
    target_consistency_coefficient: float = 0.1  # notebook lambda_
    target_consistency_coefficient_schedule: str = "constant"
    target_consistency_coefficient_floor: float = 0.0
    target_consistency_decay_end_step: int | None = None
    target_value_coefficient: float = 0.0  # notebook beta; zero disables the term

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
    evaluation_episodes: int = 10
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
    def from_mapping(cls, values: dict[str, Any]) -> ExperimentConfig:
        """Build a validated config from the notebook's editable dictionary."""
        normalized = dict(values)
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
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.lr_ratio_diagnostic_frequency < 0:
            raise ValueError("lr_ratio_diagnostic_frequency cannot be negative")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be at least batch_size")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        learning_rates = (
            self.actor_learning_rate,
            self.critic_learning_rate,
            self.target_critic_learning_rate,
        )
        if any(rate <= 0 for rate in learning_rates):
            raise ValueError("All learning rates must be positive")
        if not isinstance(self.exploration_noise, dict):
            raise ValueError("exploration_noise must be a dictionary")
        noise_type = self.exploration_noise.get("type")
        if noise_type == "gaussian":
            required = {"type", "std_fraction_of_action_scale", "clip_to_action_bounds"}
            if set(self.exploration_noise) != required:
                raise ValueError(
                    f"Gaussian exploration_noise must contain exactly {sorted(required)}"
                )
            noise_std = self.exploration_noise.get("std_fraction_of_action_scale")
            if not isinstance(noise_std, int | float) or not torch.isfinite(
                torch.tensor(float(noise_std))
            ):
                raise ValueError("Gaussian exploration noise requires a finite std fraction")
            if float(noise_std) < 0.0:
                raise ValueError("Gaussian exploration noise std fraction cannot be negative")
            if not isinstance(self.exploration_noise.get("clip_to_action_bounds"), bool):
                raise ValueError("clip_to_action_bounds must be a boolean")
            if self.exploration_noise["clip_to_action_bounds"] is not True:
                raise ValueError("Gaussian exploratory actions must be clipped to action bounds")
        elif noise_type == "scheduled_gaussian":
            required = {"type", "schedule", "clip_to_action_bounds"}
            if set(self.exploration_noise) != required:
                raise ValueError(
                    f"Scheduled Gaussian exploration_noise must contain exactly {sorted(required)}"
                )
            if self.exploration_noise.get("clip_to_action_bounds") is not True:
                raise ValueError("Scheduled Gaussian exploratory actions must be clipped")
            schedule = self.exploration_noise.get("schedule")
            if not isinstance(schedule, list) or not schedule:
                raise ValueError("Scheduled Gaussian exploration requires a non-empty schedule")
            starts: list[int] = []
            for phase in schedule:
                phase_required = {"start_step", "std_fraction_of_action_scale"}
                if not isinstance(phase, dict) or set(phase) != phase_required:
                    raise ValueError(
                        "Each scheduled Gaussian phase must contain exactly "
                        f"{sorted(phase_required)}"
                    )
                start_step = phase.get("start_step")
                if (
                    not isinstance(start_step, int)
                    or isinstance(start_step, bool)
                    or not 0 <= start_step < self.total_environment_steps
                ):
                    raise ValueError(
                        "Scheduled Gaussian start_step must be an integer in "
                        "[0, total_environment_steps)"
                    )
                noise_std = phase.get("std_fraction_of_action_scale")
                if not isinstance(noise_std, int | float) or not torch.isfinite(
                    torch.tensor(float(noise_std))
                ):
                    raise ValueError("Scheduled Gaussian phases require a finite std fraction")
                if float(noise_std) < 0.0:
                    raise ValueError("Scheduled Gaussian std fractions cannot be negative")
                starts.append(start_step)
            if starts[0] != 0:
                raise ValueError("Scheduled Gaussian exploration must start at step 0")
            if starts != sorted(starts) or len(starts) != len(set(starts)):
                raise ValueError("Scheduled Gaussian start_step values must be strictly increasing")
        elif noise_type in {
            "adaptive_parameter",
            "gaussian_then_bounded_adaptive_parameter",
        }:
            parameter_required = {
                "type",
                "initial_std",
                "desired_action_std_fraction",
                "adaptation_coefficient",
                "minimum_std",
                "maximum_std",
                "observation_sample_size",
            }
            required = set(parameter_required)
            if noise_type == "gaussian_then_bounded_adaptive_parameter":
                required.update(
                    {
                        "switch_step",
                        "gaussian_std_fraction_of_action_scale",
                        "clip_to_action_bounds",
                        "resample_attempts",
                        "minimum_action_distance_fraction",
                        "maximum_action_distance_fraction",
                    }
                )
            if set(self.exploration_noise) != required:
                raise ValueError(
                    f"{noise_type} exploration_noise must contain exactly {sorted(required)}"
                )
            parameter_values = {
                "initial_std": self.exploration_noise.get("initial_std", 0.01),
                "desired_action_std_fraction": self.exploration_noise.get(
                    "desired_action_std_fraction", 0.1
                ),
                "adaptation_coefficient": self.exploration_noise.get(
                    "adaptation_coefficient", 1.01
                ),
                "minimum_std": self.exploration_noise.get("minimum_std", 1e-5),
                "maximum_std": self.exploration_noise.get("maximum_std", 0.5),
            }
            if any(
                not isinstance(value, int | float) or not torch.isfinite(torch.tensor(float(value)))
                for value in parameter_values.values()
            ):
                raise ValueError("Adaptive parameter-noise values must be finite numbers")
            if any(float(parameter_values[name]) <= 0.0 for name in parameter_values):
                raise ValueError("Adaptive parameter-noise values must be positive")
            if float(parameter_values["adaptation_coefficient"]) <= 1.0:
                raise ValueError("adaptation_coefficient must be greater than one")
            if float(parameter_values["minimum_std"]) > float(parameter_values["initial_std"]):
                raise ValueError("minimum_std cannot exceed initial_std")
            if float(parameter_values["initial_std"]) > float(parameter_values["maximum_std"]):
                raise ValueError("initial_std cannot exceed maximum_std")
            sample_size = self.exploration_noise.get("observation_sample_size", 256)
            if (
                not isinstance(sample_size, int)
                or isinstance(sample_size, bool)
                or sample_size <= 0
            ):
                raise ValueError("observation_sample_size must be a positive integer")
            if noise_type == "gaussian_then_bounded_adaptive_parameter":
                switch_step = self.exploration_noise.get("switch_step")
                if (
                    not isinstance(switch_step, int)
                    or isinstance(switch_step, bool)
                    or not self.warmup_steps < switch_step < self.total_environment_steps
                ):
                    raise ValueError(
                        "switch_step must be an integer strictly between warmup_steps "
                        "and total_environment_steps"
                    )
                gaussian_std = self.exploration_noise.get("gaussian_std_fraction_of_action_scale")
                if not isinstance(gaussian_std, int | float) or not torch.isfinite(
                    torch.tensor(float(gaussian_std))
                ):
                    raise ValueError("Hybrid exploration requires a finite Gaussian std fraction")
                if float(gaussian_std) < 0.0:
                    raise ValueError("Hybrid Gaussian std fraction cannot be negative")
                if self.exploration_noise.get("clip_to_action_bounds") is not True:
                    raise ValueError("Hybrid Gaussian exploratory actions must be clipped")
                resample_attempts = self.exploration_noise.get("resample_attempts")
                if (
                    not isinstance(resample_attempts, int)
                    or isinstance(resample_attempts, bool)
                    or resample_attempts <= 0
                ):
                    raise ValueError("resample_attempts must be a positive integer")
                minimum_distance = self.exploration_noise.get("minimum_action_distance_fraction")
                maximum_distance = self.exploration_noise.get("maximum_action_distance_fraction")
                distance_values = (minimum_distance, maximum_distance)
                if any(
                    not isinstance(value, int | float)
                    or not torch.isfinite(torch.tensor(float(value)))
                    for value in distance_values
                ):
                    raise ValueError("Hybrid action-distance bounds must be finite numbers")
                desired_distance = float(parameter_values["desired_action_std_fraction"])
                if not 0.0 < float(minimum_distance) <= desired_distance:
                    raise ValueError(
                        "minimum_action_distance_fraction must be positive and no larger "
                        "than desired_action_std_fraction"
                    )
                if not desired_distance <= float(maximum_distance):
                    raise ValueError(
                        "maximum_action_distance_fraction cannot be smaller than "
                        "desired_action_std_fraction"
                    )
        else:
            raise ValueError(
                "exploration_noise.type must be 'gaussian', 'scheduled_gaussian', "
                "'adaptive_parameter', or 'gaussian_then_bounded_adaptive_parameter'"
            )
        objective_coefficients = (
            # REMOVED CRITIC AGREEMENT TERM:
            # self.critic_agreement_coefficient,
            self.critic_value_coefficient,
            self.target_consistency_coefficient,
            self.target_value_coefficient,
        )
        if any(coefficient < 0 for coefficient in objective_coefficients):
            raise ValueError("Objective coefficients beta_c, lambda, and beta cannot be negative")
        if self.critic_value_coefficient_floor < 0:
            raise ValueError("critic_value_coefficient_floor cannot be negative")
        if self.critic_value_coefficient_floor > self.critic_value_coefficient:
            raise ValueError(
                "critic_value_coefficient_floor cannot exceed critic_value_coefficient"
            )
        valid_beta_c_schedules = {"constant", "linear_to_zero", "linear_to_floor"}
        if self.critic_value_coefficient_schedule not in valid_beta_c_schedules:
            raise ValueError(
                "critic_value_coefficient_schedule must be 'constant', "
                "'linear_to_zero', or 'linear_to_floor'"
            )
        if (
            self.critic_value_coefficient_schedule == "linear_to_zero"
            and self.critic_value_coefficient_floor != 0.0
        ):
            raise ValueError("linear_to_zero requires critic_value_coefficient_floor=0")
        decay_end_step = self.critic_value_decay_end_step or self.total_environment_steps
        if self.critic_value_decay_end_step is not None and self.critic_value_decay_end_step <= 0:
            raise ValueError("critic_value_decay_end_step must be positive or None")
        if (
            self.critic_value_coefficient_schedule != "constant"
            and self.warmup_steps >= decay_end_step
        ):
            raise ValueError(
                "adaptive beta_c requires warmup_steps < critic_value_decay_end_step "
                "(or total_environment_steps when no decay end is set)"
            )
        if self.target_consistency_coefficient_floor < 0:
            raise ValueError("target_consistency_coefficient_floor cannot be negative")
        if self.target_consistency_coefficient_floor > self.target_consistency_coefficient:
            raise ValueError(
                "target_consistency_coefficient_floor cannot exceed target_consistency_coefficient"
            )
        valid_lambda_schedules = {"constant", "linear_to_zero", "linear_to_floor"}
        if self.target_consistency_coefficient_schedule not in valid_lambda_schedules:
            raise ValueError(
                "target_consistency_coefficient_schedule must be 'constant', "
                "'linear_to_zero', or 'linear_to_floor'"
            )
        if (
            self.target_consistency_coefficient_schedule == "linear_to_zero"
            and self.target_consistency_coefficient_floor != 0.0
        ):
            raise ValueError("linear_to_zero requires target_consistency_coefficient_floor=0")
        lambda_decay_end_step = (
            self.target_consistency_decay_end_step or self.total_environment_steps
        )
        if (
            self.target_consistency_decay_end_step is not None
            and self.target_consistency_decay_end_step <= 0
        ):
            raise ValueError("target_consistency_decay_end_step must be positive or None")
        if (
            self.target_consistency_coefficient_schedule != "constant"
            and self.warmup_steps >= lambda_decay_end_step
        ):
            raise ValueError(
                "adaptive target consistency requires "
                "warmup_steps < target_consistency_decay_end_step "
                "(or total_environment_steps when no decay end is set)"
            )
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
        result["resolved_device"] = str(self.resolved_device())
        result["output_root"] = str(Path(self.output_root))
        return result
