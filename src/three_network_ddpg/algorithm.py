"""Exact three-network objectives and ordered optimizer phases."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .config import ExperimentConfig
from .networks import Actor, Critic, gradient_norm
from .replay_buffer import ReplayBatch


@dataclass(frozen=True)
class ObjectiveValues:
    critic_td: torch.Tensor
    # REMOVED CRITIC AGREEMENT TERM:
    # critic_agreement: torch.Tensor
    critic_value: torch.Tensor
    critic_total: torch.Tensor
    target_td: torch.Tensor
    target_consistency: torch.Tensor
    target_value: torch.Tensor
    target_total: torch.Tensor


@dataclass(frozen=True)
class LearningRateStabilityDiagnostics:
    """First-order terms in the board condition A - alpha * B < 0."""

    lyapunov: float
    actor_term: float
    critic_term: float
    target_term: float
    descent_term: float
    required_shared_alpha: float
    required_shared_alpha_valid: bool
    critic_alpha: float
    target_alpha: float
    inequality_value: float

    def to_metrics(self) -> dict[str, float]:
        return {
            "lr_stability_lyapunov": self.lyapunov,
            "lr_stability_actor_term": self.actor_term,
            "lr_stability_critic_term": self.critic_term,
            "lr_stability_target_term": self.target_term,
            "lr_stability_descent_term": self.descent_term,
            "lr_stability_required_alpha": self.required_shared_alpha,
            "lr_stability_required_alpha_valid": float(self.required_shared_alpha_valid),
            "lr_stability_critic_alpha": self.critic_alpha,
            "lr_stability_target_alpha": self.target_alpha,
            "lr_stability_inequality_value": self.inequality_value,
            "lr_stability_margin": -self.inequality_value,
            "lr_stability_condition_satisfied": float(self.inequality_value < 0.0),
        }


def _gradient_dot(
    left: tuple[torch.Tensor, ...],
    right: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    if len(left) != len(right):
        raise ValueError("Gradient tuples must have the same length")
    return sum(
        (left_value.detach() * right_value.detach()).sum()
        for left_value, right_value in zip(left, right, strict=True)
    )


def learning_rate_stability_diagnostics(
    *,
    lyapunov: torch.Tensor,
    critic_objective: torch.Tensor,
    target_objective: torch.Tensor,
    actor_drive: torch.Tensor,
    critic_parameters: tuple[nn.Parameter, ...],
    target_parameters: tuple[nn.Parameter, ...],
    actor_parameters: tuple[nn.Parameter, ...],
    critic_learning_rate: float,
    target_learning_rate: float,
    actor_learning_rate: float,
) -> LearningRateStabilityDiagnostics:
    """Evaluate the board inequality using exact autograd directional products.

    The function uses the raw gradient directions from the three objectives.
    It therefore matches the board's first-order SGD analysis; Adam's moment
    preconditioning is intentionally not folded into these terms.
    """
    all_parameters = critic_parameters + target_parameters + actor_parameters
    lyapunov_gradients = torch.autograd.grad(
        lyapunov,
        all_parameters,
        retain_graph=True,
    )
    critic_end = len(critic_parameters)
    target_end = critic_end + len(target_parameters)
    lyapunov_critic = lyapunov_gradients[:critic_end]
    lyapunov_target = lyapunov_gradients[critic_end:target_end]
    lyapunov_actor = lyapunov_gradients[target_end:]

    critic_direction = torch.autograd.grad(
        critic_objective,
        critic_parameters,
        retain_graph=True,
    )
    target_direction = torch.autograd.grad(
        target_objective,
        target_parameters,
        retain_graph=True,
    )
    actor_direction = torch.autograd.grad(
        actor_drive,
        actor_parameters,
        retain_graph=True,
    )

    critic_term = float(_gradient_dot(lyapunov_critic, critic_direction).cpu())
    target_term = float(_gradient_dot(lyapunov_target, target_direction).cpu())
    actor_term = float(_gradient_dot(lyapunov_actor, actor_direction).cpu())
    descent_term = critic_term + target_term
    critic_alpha = critic_learning_rate / actor_learning_rate
    target_alpha = target_learning_rate / actor_learning_rate
    inequality_value = actor_term - critic_alpha * critic_term - target_alpha * target_term

    required_valid = descent_term > 0.0
    required_alpha = max(0.0, actor_term / descent_term) if required_valid else -1.0
    return LearningRateStabilityDiagnostics(
        lyapunov=float(lyapunov.detach().cpu()),
        actor_term=actor_term,
        critic_term=critic_term,
        target_term=target_term,
        descent_term=descent_term,
        required_shared_alpha=required_alpha,
        required_shared_alpha_valid=required_valid,
        critic_alpha=critic_alpha,
        target_alpha=target_alpha,
        inequality_value=inequality_value,
    )


def _effective_linear_coefficient(
    *,
    initial: float,
    schedule: str,
    floor: float,
    warmup_steps: int,
    decay_end_step: int,
    environment_step: int,
) -> float:
    if schedule == "constant":
        return initial
    decay_span = decay_end_step - warmup_steps
    remaining = decay_end_step - environment_step
    fraction = min(1.0, max(0.0, remaining / decay_span))
    decayed = initial * fraction
    return max(floor if schedule == "linear_to_floor" else 0.0, decayed)


def effective_critic_value_coefficient(
    config: ExperimentConfig,
    environment_step: int,
) -> float:
    """Return beta_c at one environment step for the configured schedule."""
    if environment_step < 0:
        raise ValueError("environment_step cannot be negative")
    # Keep beta_c at its initial value during replay warmup, then decay it on an
    # independently configured horizon.  ``linear_to_zero`` preserves the
    # historical behavior; ``linear_to_floor`` remains positive after decay.
    decay_end_step = config.critic_value_decay_end_step or config.total_environment_steps
    return _effective_linear_coefficient(
        initial=config.critic_value_coefficient,
        schedule=config.critic_value_coefficient_schedule,
        floor=config.critic_value_coefficient_floor,
        warmup_steps=config.warmup_steps,
        decay_end_step=decay_end_step,
        environment_step=environment_step,
    )


def effective_target_consistency_coefficient(
    config: ExperimentConfig,
    environment_step: int,
) -> float:
    """Return lambda at one environment step for the configured schedule."""
    if environment_step < 0:
        raise ValueError("environment_step cannot be negative")
    decay_end_step = config.target_consistency_decay_end_step or config.total_environment_steps
    initial = config.target_consistency_coefficient
    schedule = config.target_consistency_coefficient_schedule
    if schedule == "constant":
        return initial
    decay_span = decay_end_step - config.warmup_steps
    remaining = decay_end_step - environment_step
    fraction = min(1.0, max(0.0, remaining / decay_span))
    if schedule == "linear_to_floor":
        floor = config.target_consistency_coefficient_floor
        return floor + (initial - floor) * fraction
    return initial * fraction


def objective_values(
    batch: ReplayBatch,
    q_current: torch.Tensor,
    q_target_current: torch.Tensor,
    q_current_next: torch.Tensor,
    q_target_next: torch.Tensor,
    config: ExperimentConfig,
    *,
    critic_value_coefficient: float | None = None,
    target_consistency_coefficient: float | None = None,
) -> ObjectiveValues:
    """Calculate the objective components with the notebook's signs."""
    reward = batch.rewards.flatten()
    mask = batch.bootstrap_mask.flatten()
    q_current = q_current.flatten()
    q_target_current = q_target_current.flatten()
    q_current_next = q_current_next.flatten()
    q_target_next = q_target_next.flatten()

    critic_bootstrap = reward + mask * config.gamma * q_target_next.detach()
    critic_td = 0.5 * torch.mean((critic_bootstrap - q_current) ** 2)

    # REMOVED CRITIC AGREEMENT TERM:
    # critic_agreement = (config.critic_agreement_coefficient / 2.0) * torch.mean(
    #     (q_target_current.detach() - q_current) ** 2
    # )

    # ALGORITHM CHANGE: beta_c multiplies the RMS magnitude of the Critic outputs:
    # sqrt(mean_i(Q_c(s_i, a_i)^2)) = ||q_c||_2 / sqrt(batch_size).
    # This normalization removes the raw L2 norm's sqrt(batch_size) scaling.
    beta_c = (
        config.critic_value_coefficient
        if critic_value_coefficient is None
        else critic_value_coefficient
    )
    critic_value = (
        beta_c * torch.linalg.vector_norm(q_current, ord=2) / math.sqrt(q_current.numel())
    )

    target_residual = reward + mask * config.gamma * q_target_next - q_current.detach()
    target_td = 0.5 * torch.mean(target_residual**2)
    lambda_coefficient = (
        config.target_consistency_coefficient
        if target_consistency_coefficient is None
        else target_consistency_coefficient
    )
    # Stability-control definition: align both critics where the Actor is
    # queried, on next observations and current-policy actions.
    target_consistency = (lambda_coefficient / 2.0) * torch.mean(
        (q_target_next - q_current_next.detach()) ** 2
    )
    target_value = config.target_value_coefficient * torch.mean(q_target_next)
    return ObjectiveValues(
        critic_td=critic_td,
        # REMOVED CRITIC AGREEMENT TERM:
        # critic_agreement=critic_agreement,
        critic_value=critic_value,
        # The Critic now contains only its TD term and adaptive RMS-Q regularizer.
        critic_total=critic_td + critic_value,
        target_td=target_td,
        target_consistency=target_consistency,
        target_value=target_value,
        target_total=target_td + target_consistency + target_value,
    )


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


class ThreeNetworkAlgorithm:
    """Owns the three networks and performs the reference update sequence."""

    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        target_critic: Critic,
        config: ExperimentConfig,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.target_critic = target_critic
        self.config = config
        adam_options = {
            "betas": config.adam_betas,
            "eps": config.adam_eps,
            "weight_decay": config.adam_weight_decay,
            "amsgrad": config.adam_amsgrad,
        }
        self.actor_optimizer = torch.optim.Adam(
            actor.parameters(), lr=config.actor_learning_rate, **adam_options
        )
        self.critic_optimizer = torch.optim.Adam(
            critic.parameters(), lr=config.critic_learning_rate, **adam_options
        )
        self.target_critic_optimizer = torch.optim.Adam(
            target_critic.parameters(), lr=config.target_critic_learning_rate, **adam_options
        )

    def _clip(self, module: nn.Module) -> None:
        if self.config.gradient_clipping is not None:
            torch.nn.utils.clip_grad_norm_(module.parameters(), self.config.gradient_clipping)

    def _lr_stability_metrics(
        self,
        batch: ReplayBatch,
        objectives: ObjectiveValues,
        q_current: torch.Tensor,
        q_target_current: torch.Tensor,
    ) -> dict[str, float]:
        """Calculate the board's local LR-ratio condition at pre-update parameters."""
        actor_actions = self.actor(batch.next_observations)
        q_current_next = self.critic(batch.next_observations, actor_actions).flatten()
        q_target_next = self.target_critic(batch.next_observations, actor_actions).flatten()
        reward = batch.rewards.flatten()
        mask = batch.bootstrap_mask.flatten()

        # D' = R + gamma q'_+ - q' and D'' = R + gamma q_+ - q.
        residual_prime = reward + mask * self.config.gamma * q_target_next - q_target_current
        residual_double_prime = reward + mask * self.config.gamma * q_current_next - q_current
        lyapunov = 0.5 * torch.mean(residual_prime**2) + 0.5 * torch.mean(residual_double_prime**2)

        # Board objective 3: ascend D^T 1, represented with a batch mean.
        main_residual = reward + mask * self.config.gamma * q_target_next - q_current
        actor_drive = main_residual.mean()
        diagnostic = learning_rate_stability_diagnostics(
            lyapunov=lyapunov,
            critic_objective=objectives.critic_total,
            target_objective=objectives.target_total,
            actor_drive=actor_drive,
            critic_parameters=tuple(self.critic.parameters()),
            target_parameters=tuple(self.target_critic.parameters()),
            actor_parameters=tuple(self.actor.parameters()),
            critic_learning_rate=self.config.critic_learning_rate,
            target_learning_rate=self.config.target_critic_learning_rate,
            actor_learning_rate=self.config.actor_learning_rate,
        )
        return diagnostic.to_metrics()

    def update(
        self,
        batch: ReplayBatch,
        *,
        environment_step: int | None = None,
        update_critic: bool = True,
        update_target_critic: bool = True,
        update_actor: bool = True,
    ) -> dict[str, float]:
        """Run critic, target critic, then actor using one sampled minibatch."""
        metrics: dict[str, float] = {}
        if environment_step is None:
            if (
                self.config.critic_value_coefficient_schedule != "constant"
                or self.config.target_consistency_coefficient_schedule != "constant"
            ):
                raise ValueError(
                    "environment_step is required for adaptive beta_c or target consistency"
                )
            beta_c = self.config.critic_value_coefficient
            lambda_coefficient = self.config.target_consistency_coefficient
        else:
            beta_c = effective_critic_value_coefficient(self.config, environment_step)
            lambda_coefficient = effective_target_consistency_coefficient(
                self.config,
                environment_step,
            )

        # These outputs are intentionally all computed before either critic optimizer step.
        q_current = self.critic(batch.observations, batch.actions).flatten()
        q_target_current = self.target_critic(batch.observations, batch.actions).flatten()
        next_actor_actions = self.actor(batch.next_observations).detach()
        q_current_next = self.critic(batch.next_observations, next_actor_actions).flatten()
        q_target_next = self.target_critic(batch.next_observations, next_actor_actions).flatten()
        objectives = objective_values(
            batch,
            q_current,
            q_target_current,
            q_current_next,
            q_target_next,
            self.config,
            critic_value_coefficient=beta_c,
            target_consistency_coefficient=lambda_coefficient,
        )

        diagnostic_frequency = self.config.lr_ratio_diagnostic_frequency
        if (
            diagnostic_frequency > 0
            and environment_step is not None
            and environment_step % diagnostic_frequency == 0
            and update_critic
            and update_target_critic
            and update_actor
        ):
            metrics.update(
                self._lr_stability_metrics(
                    batch,
                    objectives,
                    q_current,
                    q_target_current,
                )
            )

        if update_critic:
            self.critic_optimizer.zero_grad(set_to_none=True)
            objectives.critic_total.backward()
            self._clip(self.critic)
            metrics["critic_gradient_norm"] = gradient_norm(self.critic.parameters())
            self.critic_optimizer.step()
            metrics.update(
                critic_td_component=float(objectives.critic_td.detach()),
                # REMOVED CRITIC AGREEMENT TERM:
                # critic_agreement_component=float(objectives.critic_agreement.detach()),
                critic_value_component=float(objectives.critic_value.detach()),
                critic_loss=float(objectives.critic_total.detach()),
            )

        # Clear online-critic gradients before the independently optimized target phase.
        self.critic_optimizer.zero_grad(set_to_none=True)
        if update_target_critic:
            self.target_critic_optimizer.zero_grad(set_to_none=True)
            objectives.target_total.backward()
            self._clip(self.target_critic)
            metrics["target_critic_gradient_norm"] = gradient_norm(self.target_critic.parameters())
            self.target_critic_optimizer.step()
            metrics.update(
                target_td_component=float(objectives.target_td.detach()),
                target_consistency_component=float(objectives.target_consistency.detach()),
                target_value_component=float(objectives.target_value.detach()),
                target_critic_loss=float(objectives.target_total.detach()),
            )

        # Remove target-phase gradients before actor backpropagation.
        self.target_critic_optimizer.zero_grad(set_to_none=True)
        if update_actor:
            # Board objective 3: maximize mean(D), where
            # D = r + mask * gamma * Q_t(s', mu(s')) - Q_c(s, a).
            # Freeze both critics while retaining the Target Critic's action-input
            # gradient so that the gradient still reaches the Actor.
            _set_requires_grad(self.target_critic, False)
            try:
                actor_q_target_next = self.target_critic(
                    batch.next_observations,
                    self.actor(batch.next_observations),
                ).flatten()
                actor_q_current = self.critic(batch.observations, batch.actions).detach().flatten()
                actor_residual = (
                    batch.rewards.flatten()
                    + batch.bootstrap_mask.flatten() * self.config.gamma * actor_q_target_next
                    - actor_q_current
                )
                actor_loss = -actor_residual.mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self._clip(self.actor)
                metrics["actor_gradient_norm"] = gradient_norm(self.actor.parameters())
                self.actor_optimizer.step()
                metrics["actor_loss"] = float(actor_loss.detach())
            finally:
                _set_requires_grad(self.target_critic, True)

        metrics.update(
            critic_value_coefficient_effective=float(beta_c),
            target_consistency_coefficient_effective=float(lambda_coefficient),
            reward_mean=float(batch.rewards.detach().mean()),
            q_current_mean=float(q_current.detach().mean()),
            q_current_abs_mean=float(q_current.detach().abs().mean()),
            q_target_current_mean=float(q_target_current.detach().mean()),
            q_current_next_mean=float(q_current_next.detach().mean()),
            q_target_next_mean=float(q_target_next.detach().mean()),
        )
        return metrics

    def state_dict(self) -> dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "target_critic_optimizer": self.target_critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore all three networks and optimizers from a trusted checkpoint."""
        self.actor.load_state_dict(state["actor"])  # type: ignore[arg-type]
        self.critic.load_state_dict(state["critic"])  # type: ignore[arg-type]
        self.target_critic.load_state_dict(state["target_critic"])  # type: ignore[arg-type]
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])  # type: ignore[arg-type]
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])  # type: ignore[arg-type]
        self.target_critic_optimizer.load_state_dict(  # type: ignore[arg-type]
            state["target_critic_optimizer"]
        )
