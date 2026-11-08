"""Symmetric cross-bootstrap objectives with independent minibatches."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .config import ExperimentConfig
from .networks import Actor, Critic, gradient_norm
from .replay_buffer import ReplayBatch


@dataclass(frozen=True)
class SymmetricObjectiveValues:
    residual_d: torch.Tensor
    residual_d_prime: torch.Tensor
    d_component: torch.Tensor
    d_prime_component: torch.Tensor
    total: torch.Tensor
    q_critic_current: torch.Tensor
    q_target_current: torch.Tensor
    q_critic_next: torch.Tensor
    q_target_next: torch.Tensor


@dataclass(frozen=True)
class ActorObjectiveValues:
    actions: torch.Tensor
    q_critic: torch.Tensor
    q_target: torch.Tensor
    mean_q: torch.Tensor
    disagreement_penalty: torch.Tensor
    drive: torch.Tensor
    loss: torch.Tensor


def symmetric_objective_values(
    batch: ReplayBatch,
    q_critic_current: torch.Tensor,
    q_target_current: torch.Tensor,
    q_critic_next: torch.Tensor,
    q_target_next: torch.Tensor,
    *,
    gamma: float,
) -> SymmetricObjectiveValues:
    """Compute D, D-prime, and their shared squared objective."""
    reward = batch.rewards.flatten()
    mask = batch.bootstrap_mask.flatten()
    q_critic_current = q_critic_current.flatten()
    q_target_current = q_target_current.flatten()
    q_critic_next = q_critic_next.flatten()
    q_target_next = q_target_next.flatten()
    residual_d = reward + mask * gamma * q_target_next - q_critic_current
    residual_d_prime = reward + mask * gamma * q_critic_next - q_target_current
    d_component = 0.5 * torch.mean(residual_d.square())
    d_prime_component = 0.5 * torch.mean(residual_d_prime.square())
    return SymmetricObjectiveValues(
        residual_d,
        residual_d_prime,
        d_component,
        d_prime_component,
        d_component + d_prime_component,
        q_critic_current,
        q_target_current,
        q_critic_next,
        q_target_next,
    )


def actor_objective_values(
    q_critic: torch.Tensor,
    q_target: torch.Tensor,
    actions: torch.Tensor | None = None,
    *,
    disagreement_penalty: float = 0.0,
) -> ActorObjectiveValues:
    """Maximize mean Q while penalizing disagreement between the Q networks."""
    q_critic = q_critic.flatten()
    q_target = q_target.flatten()
    mean_q = 0.5 * (q_critic + q_target).mean()
    disagreement = disagreement_penalty * (q_critic - q_target).abs().mean()
    drive = mean_q - disagreement
    if actions is None:
        actions = torch.empty(0, device=q_critic.device)
    return ActorObjectiveValues(actions, q_critic, q_target, mean_q, disagreement, drive, -drive)


def semi_gradient_bellman_loss(
    batch: ReplayBatch,
    q_current: torch.Tensor,
    q_bootstrap: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    """Squared Bellman loss with an explicitly fixed bootstrap value."""
    target = (
        batch.rewards.flatten()
        + batch.bootstrap_mask.flatten() * gamma * q_bootstrap.detach().flatten()
    )
    return 0.5 * torch.mean((target - q_current.flatten()).square())


def _dot(
    left: tuple[torch.Tensor, ...],
    right: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    if len(left) != len(right):
        raise ValueError("Gradient tuples must have the same length")
    if not left:
        return torch.zeros(())
    return sum((a.detach() * b.detach()).sum() for a, b in zip(left, right, strict=True))


def _norm(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
    if not values:
        return torch.zeros(())
    return torch.sqrt(sum(value.detach().square().sum() for value in values))


def _cosine(
    left: tuple[torch.Tensor, ...],
    right: tuple[torch.Tensor, ...],
) -> tuple[float, float]:
    denominator = _norm(left) * _norm(right)
    denominator_value = float(denominator)
    if denominator_value == 0.0 or not math.isfinite(denominator_value):
        return 0.0, 0.0
    value = float((_dot(left, right) / denominator).cpu())
    if not math.isfinite(value):
        return 0.0, 0.0
    return value, 1.0


def _clone_parameters(parameters: tuple[nn.Parameter, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(parameter.detach().clone() for parameter in parameters)


def _parameter_delta(
    before: tuple[torch.Tensor, ...],
    parameters: tuple[nn.Parameter, ...],
) -> tuple[torch.Tensor, ...]:
    return tuple(
        parameter.detach() - old for old, parameter in zip(before, parameters, strict=True)
    )


def _assign(
    parameters: tuple[nn.Parameter, ...],
    gradients: tuple[torch.Tensor, ...],
) -> None:
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient.detach().clone()


def _negate(values: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(-value for value in values)


def _objective_metrics(
    prefix: str,
    objective: SymmetricObjectiveValues,
) -> dict[str, float]:
    d = objective.residual_d.detach()
    d_prime = objective.residual_d_prime.detach()
    loss_name = "target_critic_loss" if prefix == "target" else f"{prefix}_loss"
    tensors = {
        loss_name: objective.total,
        f"{prefix}_d_component": objective.d_component,
        f"{prefix}_d_prime_component": objective.d_prime_component,
        f"{prefix}_d_mean": d.mean(),
        f"{prefix}_d_abs_mean": d.abs().mean(),
        f"{prefix}_d_rms": torch.sqrt(d.square().mean()),
        f"{prefix}_d_prime_mean": d_prime.mean(),
        f"{prefix}_d_prime_abs_mean": d_prime.abs().mean(),
        f"{prefix}_d_prime_rms": torch.sqrt(d_prime.square().mean()),
        f"{prefix}_q_critic_current_mean": objective.q_critic_current.detach().mean(),
        f"{prefix}_q_target_current_mean": objective.q_target_current.detach().mean(),
        f"{prefix}_q_critic_next_mean": objective.q_critic_next.detach().mean(),
        f"{prefix}_q_target_next_mean": objective.q_target_next.detach().mean(),
        f"{prefix}_q_critic_current_abs_mean": objective.q_critic_current.detach().abs().mean(),
        f"{prefix}_q_target_current_abs_mean": objective.q_target_current.detach().abs().mean(),
        f"{prefix}_q_critic_next_abs_mean": objective.q_critic_next.detach().abs().mean(),
        f"{prefix}_q_target_next_abs_mean": objective.q_target_next.detach().abs().mean(),
    }
    return {name: float(value.detach().cpu()) for name, value in tensors.items()}


class ThreeNetworkAlgorithm:
    """Apply three pre-update directions computed from independent minibatches."""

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

    def _shared_objective(
        self,
        batch: ReplayBatch,
        *,
        actor_requires_grad: bool,
    ) -> SymmetricObjectiveValues:
        next_actions = self.actor(batch.next_observations)
        if not actor_requires_grad:
            next_actions = next_actions.detach()
        return symmetric_objective_values(
            batch,
            self.critic(batch.observations, batch.actions),
            self.target_critic(batch.observations, batch.actions),
            self.critic(batch.next_observations, next_actions),
            self.target_critic(batch.next_observations, next_actions),
            gamma=self.config.gamma,
        )

    def _semi_gradient_losses(
        self,
        critic_batch: ReplayBatch,
        critic_objective: SymmetricObjectiveValues,
        target_batch: ReplayBatch,
        target_objective: SymmetricObjectiveValues,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use each network's Bellman residual with bootstrap values held fixed."""
        return (
            semi_gradient_bellman_loss(
                critic_batch,
                critic_objective.q_critic_current,
                critic_objective.q_target_next,
                gamma=self.config.gamma,
            ),
            semi_gradient_bellman_loss(
                target_batch,
                target_objective.q_target_current,
                target_objective.q_critic_next,
                gamma=self.config.gamma,
            ),
        )

    def _actor_objective(self, batch: ReplayBatch) -> ActorObjectiveValues:
        actions = self.actor(batch.observations)
        return actor_objective_values(
            self.critic(batch.observations, actions),
            self.target_critic(batch.observations, actions),
            actions,
            disagreement_penalty=self.config.actor_disagreement_penalty,
        )

    def update(
        self,
        critic_batch: ReplayBatch,
        target_batch: ReplayBatch,
        *,
        diagnostic_batch: ReplayBatch | None = None,
        update_critic: bool = True,
        update_target_critic: bool = True,
        update_actor: bool = True,
    ) -> dict[str, float]:
        """Use distinct Q-training batches and the Critic batch for the Actor."""
        critic_parameters = tuple(self.critic.parameters())
        target_parameters = tuple(self.target_critic.parameters())
        actor_parameters = tuple(self.actor.parameters())
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.target_critic_optimizer.zero_grad(set_to_none=True)
        self.actor_optimizer.zero_grad(set_to_none=True)

        critic_objective = self._shared_objective(critic_batch, actor_requires_grad=False)
        target_objective = self._shared_objective(target_batch, actor_requires_grad=False)
        actor_objective = self._actor_objective(critic_batch)
        critic_loss, target_critic_loss = self._semi_gradient_losses(
            critic_batch,
            critic_objective,
            target_batch,
            target_objective,
        )

        critic_gradients = (
            tuple(torch.autograd.grad(critic_loss, critic_parameters)) if update_critic else ()
        )
        target_gradients = (
            tuple(torch.autograd.grad(target_critic_loss, target_parameters))
            if update_target_critic
            else ()
        )
        actor_ascent_gradients = (
            tuple(torch.autograd.grad(actor_objective.drive, actor_parameters))
            if update_actor
            else ()
        )

        if update_critic:
            _assign(critic_parameters, critic_gradients)
            self._clip(self.critic)
            critic_gradients = tuple(
                parameter.grad.detach().clone()  # type: ignore[union-attr]
                for parameter in critic_parameters
            )
        if update_target_critic:
            _assign(target_parameters, target_gradients)
            self._clip(self.target_critic)
            target_gradients = tuple(
                parameter.grad.detach().clone()  # type: ignore[union-attr]
                for parameter in target_parameters
            )
        if update_actor:
            _assign(actor_parameters, _negate(actor_ascent_gradients))
            self._clip(self.actor)
            actor_loss_gradients = tuple(
                parameter.grad.detach().clone()  # type: ignore[union-attr]
                for parameter in actor_parameters
            )
            actor_ascent_gradients = _negate(actor_loss_gradients)

        metrics = {
            **_objective_metrics("critic", critic_objective),
            **_objective_metrics("target", target_objective),
            "critic_loss": float(critic_loss.detach().cpu()),
            "target_critic_loss": float(target_critic_loss.detach().cpu()),
            "actor_loss": float(actor_objective.loss.detach().cpu()),
            "actor_q_critic_mean": float(actor_objective.q_critic.detach().mean().cpu()),
            "actor_q_target_mean": float(actor_objective.q_target.detach().mean().cpu()),
            "actor_q_average_mean": float(actor_objective.mean_q.detach().cpu()),
            "actor_disagreement_penalty": float(
                actor_objective.disagreement_penalty.detach().cpu()
            ),
            "actor_objective_drive": float(actor_objective.drive.detach().cpu()),
            "actor_q_gap_abs_mean": float(
                (actor_objective.q_critic.detach() - actor_objective.q_target.detach())
                .abs()
                .mean()
                .cpu()
            ),
            "actor_action_abs_mean": float(
                (
                    (actor_objective.actions.detach() - self.actor.action_bias)
                    / self.actor.action_scale
                )
                .abs()
                .mean()
                .cpu()
            ),
            "actor_action_saturation_fraction": float(
                (
                    (
                        (actor_objective.actions.detach() - self.actor.action_bias)
                        / self.actor.action_scale
                    ).abs()
                    > 0.95
                )
                .float()
                .mean()
                .cpu()
            ),
            "actor_action_dimension_std_min": float(
                (
                    (actor_objective.actions.detach() - self.actor.action_bias)
                    / self.actor.action_scale
                )
                .std(dim=0, unbiased=False)
                .min()
                .cpu()
            ),
            "critic_reward_mean": float(critic_batch.rewards.detach().mean().cpu()),
            "target_reward_mean": float(target_batch.rewards.detach().mean().cpu()),
        }
        if update_critic:
            metrics["critic_gradient_norm"] = gradient_norm(critic_parameters)
        if update_target_critic:
            metrics["target_critic_gradient_norm"] = gradient_norm(target_parameters)
        if update_actor:
            metrics["actor_gradient_norm"] = gradient_norm(actor_parameters)

        stability: dict[str, object] | None = None
        if diagnostic_batch is not None and all(
            (update_critic, update_target_critic, update_actor)
        ):
            diagnostic = self._shared_objective(diagnostic_batch, actor_requires_grad=True)
            all_parameters = critic_parameters + target_parameters + actor_parameters
            gradients = tuple(torch.autograd.grad(diagnostic.total, all_parameters))
            critic_end = len(critic_parameters)
            target_end = critic_end + len(target_parameters)
            validation_critic = gradients[:critic_end]
            validation_target = gradients[critic_end:target_end]
            validation_actor = gradients[target_end:]
            critic_alignment = float(_dot(validation_critic, critic_gradients).cpu())
            target_alignment = float(_dot(validation_target, target_gradients).cpu())
            actor_alignment = float(_dot(validation_actor, actor_ascent_gradients).cpu())
            critic_descent = self.config.critic_learning_rate * critic_alignment
            target_descent = self.config.target_critic_learning_rate * target_alignment
            actor_pressure = self.config.actor_learning_rate * actor_alignment
            predicted_sgd_delta = -critic_descent - target_descent + actor_pressure
            alignment_sum = critic_alignment + target_alignment
            ratio_valid = alignment_sum > 0.0
            required_ratio = max(0.0, actor_alignment / alignment_sum) if ratio_valid else -1.0
            actor_bound_valid = actor_alignment > 0.0 and (critic_descent + target_descent) > 0.0
            actor_lr_bound = (
                (critic_descent + target_descent) / actor_alignment if actor_bound_valid else -1.0
            )
            critic_cosine, critic_cosine_valid = _cosine(validation_critic, critic_gradients)
            target_cosine, target_cosine_valid = _cosine(validation_target, target_gradients)
            actor_cosine, actor_cosine_valid = _cosine(validation_actor, actor_ascent_gradients)
            stability = {
                "objective_before": float(diagnostic.total.detach().cpu()),
                "validation_critic": validation_critic,
                "validation_target": validation_target,
                "validation_actor": validation_actor,
                "critic_before": _clone_parameters(critic_parameters),
                "target_before": _clone_parameters(target_parameters),
                "actor_before": _clone_parameters(actor_parameters),
            }
            metrics.update(
                stability_critic_alignment=critic_alignment,
                stability_target_alignment=target_alignment,
                stability_actor_alignment=actor_alignment,
                stability_critic_cosine=critic_cosine,
                stability_target_cosine=target_cosine,
                stability_actor_cosine=actor_cosine,
                stability_critic_cosine_valid=critic_cosine_valid,
                stability_target_cosine_valid=target_cosine_valid,
                stability_actor_cosine_valid=actor_cosine_valid,
                stability_critic_descent=critic_descent,
                stability_target_descent=target_descent,
                stability_actor_pressure=actor_pressure,
                stability_predicted_sgd_delta=predicted_sgd_delta,
                stability_sgd_margin=-predicted_sgd_delta,
                stability_sgd_condition_satisfied=float(predicted_sgd_delta < 0.0),
                stability_required_shared_q_to_actor_ratio=required_ratio,
                stability_required_ratio_valid=float(ratio_valid),
                stability_actor_lr_upper_bound=actor_lr_bound,
                stability_actor_lr_bound_valid=float(actor_bound_valid),
                stability_current_critic_to_actor_ratio=(
                    self.config.critic_learning_rate / self.config.actor_learning_rate
                ),
                stability_current_target_to_actor_ratio=(
                    self.config.target_critic_learning_rate / self.config.actor_learning_rate
                ),
            )

        if update_critic:
            self.critic_optimizer.step()
        if update_target_critic:
            self.target_critic_optimizer.step()
        if update_actor:
            self.actor_optimizer.step()

        if stability is not None and diagnostic_batch is not None:
            critic_delta = _parameter_delta(
                stability["critic_before"],
                critic_parameters,  # type: ignore[arg-type]
            )
            target_delta = _parameter_delta(
                stability["target_before"],
                target_parameters,  # type: ignore[arg-type]
            )
            actor_delta = _parameter_delta(
                stability["actor_before"],
                actor_parameters,  # type: ignore[arg-type]
            )
            validation_critic = stability["validation_critic"]  # type: ignore[assignment]
            validation_target = stability["validation_target"]  # type: ignore[assignment]
            validation_actor = stability["validation_actor"]  # type: ignore[assignment]
            adam_critic = float(_dot(validation_critic, critic_delta).cpu())
            adam_target = float(_dot(validation_target, target_delta).cpu())
            adam_actor = float(_dot(validation_actor, actor_delta).cpu())
            predicted_adam_delta = adam_critic + adam_target + adam_actor
            with torch.no_grad():
                objective_after = float(
                    self._shared_objective(diagnostic_batch, actor_requires_grad=False).total.cpu()
                )
            objective_before = float(stability["objective_before"])
            actual_delta = objective_after - objective_before
            metrics.update(
                stability_objective_before=objective_before,
                stability_objective_after=objective_after,
                stability_adam_critic_contribution=adam_critic,
                stability_adam_target_contribution=adam_target,
                stability_adam_actor_contribution=adam_actor,
                stability_predicted_adam_delta=predicted_adam_delta,
                stability_adam_margin=-predicted_adam_delta,
                stability_adam_condition_satisfied=float(predicted_adam_delta < 0.0),
                stability_actual_delta=actual_delta,
                stability_actual_margin=-actual_delta,
                stability_actual_condition_satisfied=float(actual_delta < 0.0),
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
        self.actor.load_state_dict(state["actor"])  # type: ignore[arg-type]
        self.critic.load_state_dict(state["critic"])  # type: ignore[arg-type]
        self.target_critic.load_state_dict(state["target_critic"])  # type: ignore[arg-type]
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])  # type: ignore[arg-type]
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])  # type: ignore[arg-type]
        self.target_critic_optimizer.load_state_dict(  # type: ignore[arg-type]
            state["target_critic_optimizer"]
        )
