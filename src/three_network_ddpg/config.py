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

    experiment_name: str = "halfcheetah-optimized"
    environment_id: str = "HalfCheetah-v5"
    training_seed: int = 1
    evaluation_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    total_environment_steps: int = 1_000_000
    warmup_steps: int = 25_000
    batch_size: int = 256
    replay_capacity: int = 1_000_000
    gamma: float = 0.99

    algorithm_variant: str = "symmetric_semi_gradient_conservative_actor_v2"
    # Separate from Actor/regularizer variants; persisted to reject legacy Q resumes.
    q_objective: str = "shared_full_residual_v1"
    network_initialization_seeds: tuple[int, int, int] = (1_001, 2_001, 3_001)

    actor_learning_rate: float = 1e-6
    critic_learning_rate: float = 4e-5
    target_critic_learning_rate: float = 4e-5
    actor_update_frequency: int = 1
    critic_update_frequency: int = 1
    target_critic_update_frequency: int = 1
    actor_disagreement_penalty: float = 0.5
    # Case B: state-dependent Gaussian before tanh, with no entropy bonus.
    actor_initial_std: float = 0.1
    actor_log_std_min: float = -5.0
    actor_log_std_max: float = 2.0
    actor_sampling_seed: int = 5_001
    # Active only in the explicit case C maximum-entropy variant.
    policy_entropy_initial_alpha: float = 0.1
    policy_entropy_learning_rate: float = 1e-4
    policy_entropy_target: float | None = None  # normalized action units; None -> -action_dim
    stochastic_evaluation_seed: int = 6_001
    save_best_checkpoint: bool = False
    compact_training_metrics: bool = False
    intermediate_figures: bool = True
    # Shared RMS-Q regularizer for the explicit conservative/minimum-Q variant.
    q_regularizer_coefficient: float = 0.0
    q_regularizer_schedule: str = "constant"
    q_regularizer_floor: float = 0.0
    q_regularizer_decay_end_step: int | None = None
    # Discrete entropy over uniformly sampled, bounded candidate actions.
    critic_q_entropy_coefficient: float = 0.0
    target_q_entropy_coefficient: float = 0.0
    q_entropy_temperature: float = 1.0
    q_entropy_num_actions: int = 16
    q_entropy_seed: int = 4_001
    # Zero disables the held-out first-order stability diagnostic. A positive
    # value evaluates the board inequality every N environment steps.
    stability_diagnostic_frequency: int = 0
    actor_saturation_stop_threshold: float | None = 0.9
    actor_saturation_stop_patience: int = 3
    actor_saturation_stop_minimum_step: int = 40_000

    # REMOVED CRITIC AGREEMENT TERM: retained only to load older configs; it is a no-op.
    critic_agreement_coefficient: float = 0.0
    critic_value_coefficient: float = 0.0  # beta_c * sqrt(mean_batch(Q_c(s,a)^2))
    critic_value_coefficient_schedule: str = "constant"
    critic_value_coefficient_floor: float = 0.0
    critic_value_decay_end_step: int | None = None
    target_consistency_coefficient: float = 0.0  # legacy no-op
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
        if self.q_objective != "shared_full_residual_v1":
            raise ValueError("q_objective must be shared_full_residual_v1")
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
        if self.algorithm_variant not in {
            "symmetric_semi_gradient_conservative_actor_v2",
            "symmetric_semi_gradient_q_action_entropy_v1",
            "symmetric_semi_gradient_mean_residual_actor_v1",
            "symmetric_semi_gradient_conservative_q_rms_v1",
            "symmetric_semi_gradient_stochastic_actor_v1",
            "symmetric_semi_gradient_policy_entropy_v1",
        }:
            raise ValueError(
                "algorithm_variant must identify the conservative baseline, "
                "Q-action entropy, mean-residual Actor, conservative RMS-Q, "
                "or stochastic Actor variant"
            )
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
        if self.algorithm_variant in {
            "symmetric_semi_gradient_stochastic_actor_v1",
            "symmetric_semi_gradient_policy_entropy_v1",
        }:
            if self.actor_disagreement_penalty != 0.5:
                raise ValueError(
                    "Stochastic cases require the minimum-Q Actor objective (penalty=0.5)"
                )
            if any(
                (
                    self.q_regularizer_coefficient,
                    self.critic_q_entropy_coefficient,
                    self.target_q_entropy_coefficient,
                    self.critic_value_coefficient,
                    self.target_value_coefficient,
                    self.critic_agreement_coefficient,
                    self.target_consistency_coefficient,
                )
            ):
                raise ValueError("Stochastic cases disable RMS-Q and candidate-action Q entropy")
            if float(self.exploration_noise.get("std_fraction_of_action_scale", -1)) != 0.0:
                raise ValueError(
                    "Stochastic cases use policy sampling without external action noise"
                )
        for name in ("policy_entropy_initial_alpha", "policy_entropy_learning_rate"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.policy_entropy_target is not None and not math.isfinite(self.policy_entropy_target):
            raise ValueError("policy_entropy_target must be finite or None")
        if (
            type(self.stochastic_evaluation_seed) is not int
            or not 0 <= self.stochastic_evaluation_seed < 2**63
        ):
            raise ValueError("stochastic_evaluation_seed must be an integer in [0, 2**63)")
        if type(self.save_best_checkpoint) is not bool:
            raise ValueError("save_best_checkpoint must be boolean")
        for name in ("compact_training_metrics", "intermediate_figures"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("critic_q_entropy_coefficient", "target_q_entropy_coefficient"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (
            self.critic_q_entropy_coefficient > 0.0 or self.target_q_entropy_coefficient > 0.0
        ) and self.algorithm_variant != "symmetric_semi_gradient_q_action_entropy_v1":
            raise ValueError("Nonzero Q entropy requires the entropy algorithm_variant")
        if not math.isfinite(self.q_entropy_temperature) or self.q_entropy_temperature <= 0.0:
            raise ValueError("q_entropy_temperature must be finite and positive")
        if type(self.q_entropy_num_actions) is not int or self.q_entropy_num_actions < 2:
            raise ValueError("q_entropy_num_actions must be an integer of at least two")
        if type(self.q_entropy_seed) is not int or not 0 <= self.q_entropy_seed < 2**63:
            raise ValueError("q_entropy_seed must be an integer in [0, 2**63)")
        if (
            not math.isfinite(self.actor_disagreement_penalty)
            or self.actor_disagreement_penalty < 0
        ):
            raise ValueError("actor_disagreement_penalty must be finite and non-negative")
        rms_variant = self.algorithm_variant == "symmetric_semi_gradient_conservative_q_rms_v1"
        for name in ("q_regularizer_coefficient", "q_regularizer_floor"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.q_regularizer_coefficient > 0 and not rms_variant:
            raise ValueError("Q regularization requires the conservative_q_rms algorithm_variant")
        if self.q_regularizer_schedule not in {"constant", "linear_to_zero", "linear_to_floor"}:
            raise ValueError(
                "q_regularizer_schedule must be constant, linear_to_zero, or linear_to_floor"
            )
        if self.q_regularizer_floor > self.q_regularizer_coefficient:
            raise ValueError("q_regularizer_floor cannot exceed q_regularizer_coefficient")
        if self.q_regularizer_schedule == "linear_to_zero" and self.q_regularizer_floor != 0:
            raise ValueError("linear_to_zero requires q_regularizer_floor=0")
        if self.q_regularizer_decay_end_step is not None and (
            type(self.q_regularizer_decay_end_step) is not int
            or self.q_regularizer_decay_end_step <= 0
        ):
            raise ValueError("q_regularizer_decay_end_step must be a positive integer or None")
        decay_end = self.q_regularizer_decay_end_step or self.total_environment_steps
        if self.q_regularizer_schedule != "constant" and self.warmup_steps >= decay_end:
            raise ValueError("Q regularizer decay must end after warmup_steps")
        if (
            self.algorithm_variant == "symmetric_semi_gradient_mean_residual_actor_v1"
            and self.actor_disagreement_penalty != 0.0
        ):
            raise ValueError("The mean-residual Actor requires actor_disagreement_penalty=0")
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
        if any(rate <= 0 for rate in learning_rates):
            raise ValueError("All learning rates must be positive")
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
