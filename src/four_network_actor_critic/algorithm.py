"""Two independent policies and two independent cross-bootstrap critics."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from three_network_ddpg.networks import Critic, SquashedGaussianActor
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


def minimum_q(qc: torch.Tensor, qt: torch.Tensor) -> torch.Tensor:
    """Reference mean-minus-half-gap arithmetic, including its equal-Q subgradient."""
    return 0.5 * (qc + qt) - 0.5 * (qc - qt).abs()


class FourNetworkAlgorithm:
    """All four Adam directions use the same pre-update parameter state."""

    def __init__(
        self,
        actor: SquashedGaussianActor,
        critic: Critic,
        target_critic: Critic,
        target_actor: SquashedGaussianActor,
        config: ExperimentConfig,
    ) -> None:
        config.validate()
        self.config = config
        self.actor = actor
        self.critic = critic
        self.target_critic = target_critic
        self.target_actor = target_actor
        if not all(isinstance(p, SquashedGaussianActor) for p in (actor, target_actor)):
            raise TypeError("Both policies must be SquashedGaussianActor instances")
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

    def sample_policy_action(
        self,
        observations: torch.Tensor,
        *,
        policy: str = "actor",
        stream: str = "training",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if policy not in ("actor", "target_actor"):
            raise ValueError(f"Unknown policy: {policy}")
        model = self.actor if policy == "actor" else self.target_actor
        if noise is None:
            noise = self._noise(observations, policy, stream)
        return model.rsample(observations, noise)[0]

    def _target_bootstrap_action(
        self, observations: torch.Tensor, *, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Keep target-side noise draws fixed across the two controlled variants."""
        if noise is None:
            noise = self._noise(observations, "target_actor", "training")
        return self.sample_policy_action(
            observations, policy=self.config.target_critic_bootstrap_policy, noise=noise
        )

    def compute_losses(self, critic_batch: ReplayBatch, target_batch: ReplayBatch) -> Losses:
        """Detached cross-backups; the control uses the main Actor in both targets."""
        bc, bt = critic_batch, target_batch
        with torch.no_grad():
            ac_next = self.sample_policy_action(bc.next_observations)
            at_next = self._target_bootstrap_action(bt.next_observations)
            yc = bc.rewards.flatten() + self.config.gamma * bc.bootstrap_mask.flatten() * (
                self.target_critic(bc.next_observations, ac_next).flatten()
            )
            yt = bt.rewards.flatten() + self.config.gamma * bt.bootstrap_mask.flatten() * (
                self.critic(bt.next_observations, at_next).flatten()
            )
        lc = 0.5 * (self.critic(bc.observations, bc.actions).flatten() - yc).square().mean()
        lt = 0.5 * (self.target_critic(bt.observations, bt.actions).flatten() - yt).square().mean()

        # Freeze Q weights only. Q's derivative with respect to action stays live.
        q_parameters = tuple(self.critic.parameters()) + tuple(self.target_critic.parameters())
        flags = [p.requires_grad for p in q_parameters]
        try:
            for p in q_parameters:
                p.requires_grad_(False)
            ac, logpc = self.actor.rsample(
                bc.observations, self._noise(bc.observations, "actor", "training")
            )
            at, logpt = self.target_actor.rsample(
                bt.observations, self._noise(bt.observations, "target_actor", "training")
            )
            qc, qt = self.critic(bc.observations, ac), self.target_critic(bc.observations, ac)
            tqc, tqt = self.critic(bt.observations, at), self.target_critic(bt.observations, at)
            la = -minimum_q(qc, qt).mean()
            lta = -minimum_q(tqc, tqt).mean()
        finally:
            for p, flag in zip(q_parameters, flags, strict=True):
                p.requires_grad_(flag)
        return Losses(lc, lt, la, lta, yc, yt, ac, at, logpc, logpt, qc, qt, tqc, tqt)

    @torch.no_grad()
    def _residual_diagnostic(
        self, batch: ReplayBatch, actor_noise: torch.Tensor, target_actor_noise: torch.Tensor
    ) -> float:
        ac = self.sample_policy_action(batch.next_observations, noise=actor_noise)
        at = self._target_bootstrap_action(batch.next_observations, noise=target_actor_noise)
        d = (
            batch.rewards.flatten()
            + self.config.gamma
            * batch.bootstrap_mask.flatten()
            * self.target_critic(batch.next_observations, ac).flatten()
            - self.critic(batch.observations, batch.actions).flatten()
        )
        dp = (
            batch.rewards.flatten()
            + self.config.gamma
            * batch.bootstrap_mask.flatten()
            * self.critic(batch.next_observations, at).flatten()
            - self.target_critic(batch.observations, batch.actions).flatten()
        )
        return float((0.5 * (d.square() + dp.square()).mean()).cpu())

    @torch.no_grad()
    def _policy_metrics(
        self,
        name: str,
        observations: torch.Tensor,
        actions: torch.Tensor,
        log_probability: torch.Tensor,
    ) -> dict[str, float]:
        model = self.actor if name == "actor" else self.target_actor
        mean, log_std = model.distribution_parameters(observations)
        deterministic = mean.tanh()
        normalized = (actions - model.action_bias) / model.action_scale
        return {
            f"{name}_policy_std_mean": float(log_std.exp().mean().cpu()),
            f"{name}_policy_std_min": float(log_std.exp().min().cpu()),
            f"{name}_policy_log_std_mean": float(log_std.mean().cpu()),
            f"{name}_policy_entropy_mc": float(-log_probability.mean().cpu()),
            f"{name}_action_saturation_fraction": float(
                (deterministic.abs() > 0.95).float().mean().cpu()
            ),
            f"{name}_sample_saturation_fraction": float(
                (normalized.abs() > 0.95).float().mean().cpu()
            ),
            f"{name}_mean_tanh_slope": float((1 - deterministic.square()).mean().cpu()),
        }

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
        diagnostic_batch: ReplayBatch | None = None,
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
            obs = diagnostic_batch.next_observations
            nc = self._noise(obs, "actor", "diagnostic")
            nt = self._noise(obs, "target_actor", "diagnostic")
            diagnostic = (nc, nt, self._residual_diagnostic(diagnostic_batch, nc, nt))
        losses = self.compute_losses(critic_batch, target_batch)
        scalars = (losses.critic, losses.target_critic, losses.actor, losses.target_actor)
        gradients = [
            torch.autograd.grad(loss, tuple(module.parameters())) if due else ()
            for loss, (_, module, _, due) in zip(scalars, entries, strict=True)
        ]
        # Reject the entire update if even one network's direction is not finite.
        finite = torch.isfinite(torch.stack([loss.detach() for loss in scalars])).all()
        metrics = {}
        for (name, module, _, due), grads in zip(entries, gradients, strict=True):
            if due:
                for p, grad in zip(module.parameters(), grads, strict=True):
                    p.grad = grad.detach().clone()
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
            nc, nt, before = diagnostic
            after = self._residual_diagnostic(diagnostic_batch, nc, nt)
            metrics.update(
                residual_diagnostic_before=before,
                residual_diagnostic_after=after,
                residual_diagnostic_delta=after - before,
            )
        return metrics

    def state_dict(self) -> dict[str, Any]:
        """Complete snapshot; no network is copied or Polyak-updated during learning."""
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
