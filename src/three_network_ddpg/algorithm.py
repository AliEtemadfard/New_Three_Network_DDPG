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
    critic_agreement: torch.Tensor
    critic_value: torch.Tensor
    critic_total: torch.Tensor
    target_td: torch.Tensor
    target_consistency: torch.Tensor
    target_value: torch.Tensor
    target_total: torch.Tensor


def objective_values(
    batch: ReplayBatch,
    q_current: torch.Tensor,
    q_target_current: torch.Tensor,
    q_current_next: torch.Tensor,
    q_target_next: torch.Tensor,
    config: ExperimentConfig,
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

    critic_agreement = (config.critic_agreement_coefficient / 2.0) * torch.mean(
        (q_target_current.detach() - q_current) ** 2
    )

    # ALGORITHM CONTRACT - CURRENT-STATE CRITIC REGULARIZER:
    # Add beta_c * RMS(Q_c(s, a)) to the online Critic objective. q_current is
    # evaluated on the replay batch's current (state, action); q_current_next
    # must not enter this term. Dividing the L2 norm by sqrt(batch_size) gives
    # sqrt(mean_i(Q_c(s_i, a_i)^2)) and removes raw norm scaling with batch size.
    critic_value = (
        config.critic_value_coefficient
        * torch.linalg.vector_norm(q_current, ord=2)
        / math.sqrt(q_current.numel())
    )

    target_residual = reward + mask * config.gamma * q_target_next - q_current.detach()
    target_td = 0.5 * torch.mean(target_residual**2)
    target_consistency = (config.target_consistency_coefficient / 2.0) * torch.mean(
        (q_target_next - q_current_next.detach()) ** 2
    )
    target_value = config.target_value_coefficient * torch.mean(q_target_next)
    return ObjectiveValues(
        critic_td=critic_td,
        critic_agreement=critic_agreement,
        critic_value=critic_value,
        critic_total=critic_td + critic_agreement + critic_value,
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

    def update(
        self,
        batch: ReplayBatch,
        *,
        update_critic: bool = True,
        update_target_critic: bool = True,
        update_actor: bool = True,
    ) -> dict[str, float]:
        """Run critic, target critic, then actor using one sampled minibatch."""
        metrics: dict[str, float] = {}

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
        )

        if update_critic:
            self.critic_optimizer.zero_grad(set_to_none=True)
            objectives.critic_total.backward()
            self._clip(self.critic)
            metrics["critic_gradient_norm"] = gradient_norm(self.critic.parameters())
            self.critic_optimizer.step()
            metrics.update(
                critic_td_component=float(objectives.critic_td.detach()),
                critic_agreement_component=float(objectives.critic_agreement.detach()),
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
            # ALGORITHM CONTRACT - TARGET-NEXT-STATE ACTOR OBJECTIVE:
            # Minimize -mean(Q_t(s', mu(s'))). Freeze Q_t parameters while retaining
            # its action-input gradient so that the gradient still reaches the Actor.
            _set_requires_grad(self.target_critic, False)
            try:
                actor_loss = -self.target_critic(
                    batch.next_observations,
                    self.actor(batch.next_observations),
                ).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self._clip(self.actor)
                metrics["actor_gradient_norm"] = gradient_norm(self.actor.parameters())
                self.actor_optimizer.step()
                metrics["actor_loss"] = float(actor_loss.detach())
            finally:
                _set_requires_grad(self.target_critic, True)

        metrics.update(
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
