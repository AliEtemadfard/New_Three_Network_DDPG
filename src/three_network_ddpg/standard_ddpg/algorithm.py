"""Canonical one-actor/one-critic DDPG with Polyak target networks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..networks import Actor, Critic, gradient_norm
from ..replay_buffer import ReplayBatch
from .config import DDPGConfig


@dataclass(frozen=True)
class DDPGLossValues:
    bellman_target: torch.Tensor
    critic_loss: torch.Tensor


def critic_loss_values(
    batch: ReplayBatch,
    q_current: torch.Tensor,
    q_target_next: torch.Tensor,
    gamma: float,
) -> DDPGLossValues:
    """Mean-squared Bellman error with a fully detached target path."""
    bellman_target = (
        batch.rewards.flatten()
        + gamma * batch.bootstrap_mask.flatten() * q_target_next.detach().flatten()
    )
    critic_loss = torch.mean((q_current.flatten() - bellman_target) ** 2)
    return DDPGLossValues(bellman_target=bellman_target, critic_loss=critic_loss)


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


class DDPGAlgorithm:
    """Own online and target actor-critic pairs and apply standard DDPG updates."""

    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        target_actor: Actor,
        target_critic: Critic,
        config: DDPGConfig,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.target_actor = target_actor
        self.target_critic = target_critic
        self.config = config
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        _set_requires_grad(self.target_actor, False)
        _set_requires_grad(self.target_critic, False)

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

    def _clip(self, module: nn.Module) -> None:
        if self.config.gradient_clipping is not None:
            torch.nn.utils.clip_grad_norm_(module.parameters(), self.config.gradient_clipping)

    @torch.no_grad()
    def _update_targets(self) -> None:
        for online, target in (
            (self.actor, self.target_actor),
            (self.critic, self.target_critic),
        ):
            for online_parameter, target_parameter in zip(
                online.parameters(), target.parameters(), strict=True
            ):
                target_parameter.mul_(self.config.polyak)
                target_parameter.add_(online_parameter, alpha=1.0 - self.config.polyak)

    def update(
        self,
        batch: ReplayBatch,
        *,
        environment_step: int | None = None,
        update_critic: bool = True,
        update_target_critic: bool = True,
        update_actor: bool = True,
    ) -> dict[str, float]:
        """Run critic, actor, then the paired Polyak target-network update."""
        del environment_step
        metrics: dict[str, float] = {}
        with torch.no_grad():
            target_actions = self.target_actor(batch.next_observations)
            q_target_next = self.target_critic(batch.next_observations, target_actions).flatten()
            q_current_next = self.critic(batch.next_observations, target_actions).flatten()
            q_target_current = self.target_critic(batch.observations, batch.actions).flatten()

        q_current = self.critic(batch.observations, batch.actions).flatten()
        losses = critic_loss_values(
            batch,
            q_current,
            q_target_next,
            self.config.gamma,
        )

        if update_critic:
            self.critic_optimizer.zero_grad(set_to_none=True)
            losses.critic_loss.backward()
            self._clip(self.critic)
            metrics["critic_gradient_norm"] = gradient_norm(self.critic.parameters())
            self.critic_optimizer.step()
            metrics.update(
                critic_td_component=float(losses.critic_loss.detach()),
                critic_loss=float(losses.critic_loss.detach()),
            )

        self.critic_optimizer.zero_grad(set_to_none=True)
        if update_actor:
            _set_requires_grad(self.critic, False)
            try:
                actor_loss = -self.critic(
                    batch.observations,
                    self.actor(batch.observations),
                ).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self._clip(self.actor)
                metrics["actor_gradient_norm"] = gradient_norm(self.actor.parameters())
                self.actor_optimizer.step()
                metrics["actor_loss"] = float(actor_loss.detach())
            finally:
                _set_requires_grad(self.critic, True)

        if update_target_critic:
            self._update_targets()

        metrics.update(
            reward_mean=float(batch.rewards.detach().mean()),
            q_current_mean=float(q_current.detach().mean()),
            q_current_abs_mean=float(q_current.detach().abs().mean()),
            q_target_current_mean=float(q_target_current.mean()),
            q_current_next_mean=float(q_current_next.mean()),
            q_target_next_mean=float(q_target_next.mean()),
        )
        return metrics

    def state_dict(self) -> dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.actor.load_state_dict(state["actor"])  # type: ignore[arg-type]
        self.critic.load_state_dict(state["critic"])  # type: ignore[arg-type]
        self.target_actor.load_state_dict(state["target_actor"])  # type: ignore[arg-type]
        self.target_critic.load_state_dict(state["target_critic"])  # type: ignore[arg-type]
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])  # type: ignore[arg-type]
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])  # type: ignore[arg-type]
        _set_requires_grad(self.target_actor, False)
        _set_requires_grad(self.target_critic, False)
