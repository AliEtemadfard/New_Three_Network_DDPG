"""Optimizer, serialization and RNG core for four-network value-memory DDPG."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from three_network_ddpg.networks import Actor, Critic
from three_network_ddpg.replay_buffer import ReplayBatch

from .config import ExperimentConfig


@dataclass(frozen=True)
class Losses:
    critic: torch.Tensor
    target_critic: torch.Tensor
    actor: torch.Tensor
    target_actor: torch.Tensor
    critic_target: torch.Tensor
    target_critic_target: torch.Tensor
    actor_actions: torch.Tensor
    target_actor_actions: torch.Tensor
    actor_log_probability: torch.Tensor
    target_actor_log_probability: torch.Tensor
    actor_qc: torch.Tensor
    actor_qt: torch.Tensor
    target_actor_qc: torch.Tensor
    target_actor_qt: torch.Tensor


class FourNetworkAlgorithm:
    """All four Adam directions use the same pre-update parameter state."""

    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        target_critic: Critic,
        target_actor: Actor,
        config: ExperimentConfig,
    ) -> None:
        config.validate()
        if type(self) is FourNetworkAlgorithm:
            raise ValueError("Use ValueMemoryDDPG (or Trainer.build) for the value-memory variant")
        self.config = config
        self.actor = actor
        self.critic = critic
        self.target_critic = target_critic
        self.target_actor = target_actor
        policy_type = Actor
        if not all(isinstance(p, policy_type) for p in (actor, target_actor)):
            raise TypeError("Both policies must be deterministic Actor instances")
        modules = (critic, target_critic, actor, target_actor)
        groups = [set(map(id, m.parameters())) for m in modules]
        storage = [{p.data_ptr() for p in m.parameters()} for m in modules]
        for i in range(4):
            for j in range(i):
                if groups[i] & groups[j] or storage[i] & storage[j]:
                    raise ValueError("All four networks must have independent parameter storage")
        self._rngs = {
            f"{name}_{stream}": torch.Generator(device="cpu").manual_seed(seed + offset)
            for name, seed in (
                ("actor", config.actor_sampling_seed),
                ("target_actor", config.target_actor_sampling_seed),
            )
            for offset, stream in enumerate(("training", "collection", "diagnostic"))
        }
        options = dict(
            betas=config.adam_betas,
            eps=config.adam_eps,
            weight_decay=config.adam_weight_decay,
            amsgrad=config.adam_amsgrad,
        )
        self.critic_optimizer = torch.optim.Adam(
            critic.parameters(), lr=config.critic_learning_rate, **options
        )
        self.target_critic_optimizer = torch.optim.Adam(
            target_critic.parameters(), lr=config.target_critic_learning_rate, **options
        )
        self.actor_optimizer = torch.optim.Adam(
            actor.parameters(), lr=config.actor_learning_rate, **options
        )
        self.target_actor_optimizer = torch.optim.Adam(
            target_actor.parameters(), lr=config.target_actor_learning_rate, **options
        )

    def _noise(self, observations: torch.Tensor, policy: str, stream: str) -> torch.Tensor:
        return torch.randn(
            (len(observations), self.actor.action_scale.numel()),
            generator=self._rngs[f"{policy}_{stream}"],
            device="cpu",
            dtype=observations.dtype,
        ).to(observations.device)

    def update(
        self,
        critic_batch: ReplayBatch,
        target_batch: ReplayBatch,
        *,
        update_critic: bool = True,
        update_target_critic: bool = True,
        update_actor: bool = True,
        update_target_actor: bool = True,
        collect_metrics: bool = True,
        diagnostic_batch: ReplayBatch | tuple[ReplayBatch, ReplayBatch] | None = None,
    ) -> dict[str, float]:
        entries = (
            ("critic", self.critic, self.critic_optimizer, update_critic),
            (
                "target_critic",
                self.target_critic,
                self.target_critic_optimizer,
                update_target_critic,
            ),
            ("actor", self.actor, self.actor_optimizer, update_actor),
            ("target_actor", self.target_actor, self.target_actor_optimizer, update_target_actor),
        )
        for _, _, optimizer, _ in entries:
            optimizer.zero_grad(set_to_none=True)
        diagnostic = None
        if diagnostic_batch is not None:
            dc, dt = (
                diagnostic_batch
                if isinstance(diagnostic_batch, tuple)
                else (diagnostic_batch, diagnostic_batch)
            )
            nc = self._noise(dc.next_observations, "actor", "diagnostic")
            nt = self._noise(dt.next_observations, "target_actor", "diagnostic")
            diagnostic = (dc, dt, nc, nt, self._residual_diagnostic(dc, nc, nt, dt))
        losses = self.compute_losses(critic_batch, target_batch)
        scalars = (losses.critic, losses.target_critic, losses.actor, losses.target_actor)
        gradients = [
            torch.autograd.grad(loss, tuple(module.parameters())) if due else ()
            for loss, (_, module, _, due) in zip(scalars, entries, strict=True)
        ]
        finite = torch.isfinite(torch.stack([loss.detach() for loss in scalars])).all()
        metrics = {}
        for (name, module, _, due), grads in zip(entries, gradients, strict=True):
            if due:
                for p, grad in zip(module.parameters(), grads, strict=True):
                    p.grad = grad.detach().clone()
                raw = torch.cat([g.detach().flatten() for g in grads])
                finite = finite & torch.isfinite(raw).all() & torch.isfinite(raw.norm())
                if self.config.gradient_clipping is not None:
                    nn.utils.clip_grad_norm_(module.parameters(), self.config.gradient_clipping)
                flat = torch.cat([p.grad.flatten() for p in module.parameters()])
                finite = finite & torch.isfinite(flat).all()
                if collect_metrics:
                    metrics[f"{name}_gradient_norm"] = float(flat.norm().cpu())
        if not bool(finite.cpu()):
            for _, _, optimizer, _ in entries:
                optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite loss/gradient: no optimizer was stepped")
        if collect_metrics:
            for (name, _, _, _), loss in zip(entries, scalars, strict=True):
                metrics[f"{name}_loss"] = float(loss.detach().cpu())
            for name, obs, acts, logp, qc, qt in (
                (
                    "actor",
                    critic_batch.observations,
                    losses.actor_actions,
                    losses.actor_log_probability,
                    losses.actor_qc,
                    losses.actor_qt,
                ),
                (
                    "target_actor",
                    target_batch.observations,
                    losses.target_actor_actions,
                    losses.target_actor_log_probability,
                    losses.target_actor_qc,
                    losses.target_actor_qt,
                ),
            ):
                metrics.update(self._policy_metrics(name, obs, acts, logp))
                metrics[f"{name}_q_critic_mean"] = float(qc.detach().mean().cpu())
                metrics[f"{name}_q_target_mean"] = float(qt.detach().mean().cpu())
                metrics[f"{name}_q_gap_abs_mean"] = float((qc - qt).detach().abs().mean().cpu())
            for name, batch, model, target in (
                ("critic", critic_batch, self.critic, losses.critic_target),
                ("target_critic", target_batch, self.target_critic, losses.target_critic_target),
            ):
                with torch.no_grad():
                    q = model(batch.observations, batch.actions).flatten()
                    metrics[f"{name}_q_mean"] = float(q.mean().cpu())
                    metrics[f"{name}_q_abs_mean"] = float(q.abs().mean().cpu())
                    metrics[f"{name}_td_rms"] = float((target - q).square().mean().sqrt().cpu())
        for _, _, optimizer, due in entries:
            if due:
                optimizer.step()
        if diagnostic is not None:
            dc, dt, nc, nt, before = diagnostic
            after = self._residual_diagnostic(dc, nc, nt, dt)
            metrics.update(
                residual_diagnostic_before=before,
                residual_diagnostic_after=after,
                residual_diagnostic_delta=after - before,
            )
        return metrics

    def state_dict(self) -> dict[str, Any]:
        """Snapshot of the four top-level modules, optimizers, and policy RNGs."""
        return copy.deepcopy(
            {
                "format_version": 1,
                "algorithm_variant": self.config.algorithm_variant,
                "q_objective": self.config.q_objective,
                "actor_objective": self.config.actor_objective,
                "networks": {
                    name: getattr(self, name).state_dict()
                    for name in ("critic", "target_critic", "actor", "target_actor")
                },
                "optimizers": {
                    name: getattr(self, f"{name}_optimizer").state_dict()
                    for name in ("critic", "target_critic", "actor", "target_actor")
                },
                "policy_rngs": {name: rng.get_state() for name, rng in self._rngs.items()},
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key in ("algorithm_variant", "q_objective", "actor_objective"):
            if state.get(key) != getattr(self.config, key):
                raise ValueError(f"Incompatible four-network checkpoint: {key}")
        if state.get("format_version") != 1 or set(state.get("policy_rngs", {})) != set(self._rngs):
            raise ValueError("Unsupported four-network checkpoint/RNG format")
        names = {"critic", "target_critic", "actor", "target_actor"}
        if set(state.get("networks", {})) != names or set(state.get("optimizers", {})) != names:
            raise ValueError("Checkpoint must contain exactly four networks and optimizers")
        for name in ("critic", "target_critic", "actor", "target_actor"):
            getattr(self, name).load_state_dict(state["networks"][name], strict=True)
            getattr(self, f"{name}_optimizer").load_state_dict(state["optimizers"][name])
        for name, value in state["policy_rngs"].items():
            self._rngs[name].set_state(value.cpu())
