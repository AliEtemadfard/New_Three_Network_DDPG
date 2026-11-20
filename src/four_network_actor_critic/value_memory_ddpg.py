"""Four independent networks: two deterministic actors and two own-policy critics.

Temporal bootstrap references are scalar replay data. No entropy objective,
temperature, minimum of critics, frozen model, or weight-averaged model is used.
"""

from __future__ import annotations

import torch

from three_network_ddpg.networks import Actor, Critic

from .algorithm import FourNetworkAlgorithm, Losses
from .value_memory_replay import ValueMemoryBatch

POLICIES = ("actor", "target_actor")
CRITICS = ("critic", "target_critic")
MEMORY_METRIC_FIELDS = (
    *(
        f"{p}_{k}"
        for p in POLICIES
        for k in ("exploration_std", "action_step_rms", "step_scale", "logit_abs_mean")
    ),
    *(
        f"{q}_{k}"
        for q in CRITICS
        for k in (
            "reference_mean",
            "live_bootstrap_mean",
            "reference_change_abs",
            "reference_mix_mean",
        )
    ),
)


class ValueMemoryDDPG(FourNetworkAlgorithm):
    def __init__(self, actor, critic, target_critic, target_actor, config):
        if not config.value_memory:
            raise ValueError("ValueMemoryDDPG requires its own algorithm variant")
        if any(type(p) is not Actor for p in (actor, target_actor)):
            raise TypeError("Value-memory policies must be deterministic Actor networks")
        if not all(isinstance(q, Critic) for q in (critic, target_critic)):
            raise TypeError("Value memory requires exactly two single-output critics")
        super().__init__(actor, critic, target_critic, target_actor, config)
        self.update_round = 0

    def sample_policy_action(self, observations, *, policy="actor", stream="training", noise=None):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy: {policy}")
        model = getattr(self, policy)
        action = model(observations)
        if stream == "collection":
            if noise is None:
                noise = self._noise(observations, policy, stream)
            action = action + model.action_scale * self.config.deterministic_exploration_std * noise
            action = torch.maximum(
                torch.minimum(action, model.action_bias + model.action_scale),
                model.action_bias - model.action_scale,
            )
        return action

    @torch.no_grad()
    def initial_reference(self, next_observation, *, target_side: bool, terminated: bool):
        if terminated:
            return 0.0
        pn, qn = ("target_actor", "target_critic") if target_side else ("actor", "critic")
        policy = getattr(self, pn)
        obs = torch.as_tensor(
            next_observation, dtype=torch.float32, device=policy.action_scale.device
        ).reshape(1, -1)
        return float(getattr(self, qn)(obs, policy(obs)).item())

    def compute_losses(self, critic_batch, target_batch):
        batches = (critic_batch, target_batch)
        if not all(isinstance(b, ValueMemoryBatch) for b in batches):
            raise TypeError("Value-memory training requires indexed value-memory batches")
        targets, q_losses, actor_losses, actions, own_values = ([], [], [], [], [])
        for pn, qn, b in zip(POLICIES, CRITICS, batches, strict=True):
            policy, q = (getattr(self, pn), getattr(self, qn))
            with torch.no_grad():
                y = (
                    b.rewards.flatten()
                    + self.config.gamma * b.bootstrap_mask.flatten() * b.reference_values
                )
            q_losses.append(0.5 * (q(b.observations, b.actions).flatten() - y).square().mean())
            targets.append(y)
            parameters = tuple(q.parameters())
            flags = tuple(p.requires_grad for p in parameters)
            try:
                for p in parameters:
                    p.requires_grad_(False)
                logits = policy.network(b.observations)
                action = logits.tanh() * policy.action_scale + policy.action_bias
                value = q(b.observations, action)
                actor_losses.append(
                    -value.mean() + self.config.actor_logit_penalty * logits.square().mean()
                )
                actions.append(action)
                own_values.append(value)
            finally:
                for p, flag in zip(parameters, flags, strict=True):
                    p.requires_grad_(flag)
        zero_a = torch.zeros_like(targets[0])
        zero_b = torch.zeros_like(targets[1])
        return Losses(
            *q_losses,
            *actor_losses,
            *targets,
            *actions,
            zero_a,
            zero_b,
            own_values[0],
            own_values[0].detach(),
            own_values[1].detach(),
            own_values[1],
        )

    @torch.no_grad()
    def _policy_metrics(self, name, observations, actions, log_probability):
        logits = getattr(self, name).network(observations)
        normalized = logits.tanh()
        return {
            name + "_action_saturation_fraction": float(
                (normalized.abs() > 0.95).float().mean().cpu()
            ),
            name + "_sample_saturation_fraction": float(
                (normalized.abs() > 0.95).float().mean().cpu()
            ),
            name + "_mean_tanh_slope": float((1 - normalized.square()).mean().cpu()),
            name + "_logit_abs_mean": float(logits.abs().mean().cpu()),
            name + "_exploration_std": self.config.deterministic_exploration_std,
        }

    @torch.no_grad()
    def _residual_diagnostic(self, batch, actor_noise, target_actor_noise, target_batch=None):
        batches = (batch, batch if target_batch is None else target_batch)
        total = 0.0
        for qn, b in zip(CRITICS, batches, strict=True):
            y = (
                b.rewards.flatten()
                + self.config.gamma * b.bootstrap_mask.flatten() * b.reference_values
            )
            total += float(
                (
                    0.5
                    * (getattr(self, qn)(b.observations, b.actions).flatten() - y).square().mean()
                ).cpu()
            )
        return total

    @torch.no_grad()
    def memory_proposal(self, batch, policy_name, critic_name):
        live = getattr(self, critic_name)(
            batch.next_observations, getattr(self, policy_name)(batch.next_observations)
        ).flatten()
        age = (self.update_round + 1 - batch.reference_steps).to(live.dtype)
        if bool((age <= 0).any().cpu()):
            raise ValueError("Value-memory timestamp is ahead of the learner")
        mix = (-torch.expm1(-age / self.config.value_memory_time_constant)).clamp(
            max=self.config.value_memory_max_mix
        )
        proposal = batch.reference_values + mix * (live - batch.reference_values)
        proposal = torch.where(
            batch.bootstrap_mask.flatten().bool(), proposal, torch.zeros_like(proposal)
        )
        return (proposal, live, mix)

    @torch.no_grad()
    def _limit_policy_step(self, name, observations, old_parameters, old_actions):
        policy = getattr(self, name)
        params = tuple(policy.parameters())
        delta = tuple((p - old for p, old in zip(params, old_parameters, strict=True)))
        scale = 1.0
        for attempt in range(13):
            candidate = policy(observations)
            rms = ((candidate - old_actions) / policy.action_scale).square().mean().sqrt()
            if (
                bool(torch.isfinite(rms).cpu())
                and float(rms.cpu()) <= self.config.actor_action_step_limit
            ):
                return (float(rms.cpu()), scale)
            scale = 0.5 ** (attempt + 1) if attempt < 11 else 0.0
            for p, old, step in zip(params, old_parameters, delta, strict=True):
                if scale:
                    p.copy_(old + scale * step)
                else:
                    p.copy_(old)
        raise RuntimeError("Could not restore a finite policy step")

    def update(
        self,
        critic_batch,
        target_batch,
        *,
        update_critic=True,
        update_target_critic=True,
        update_actor=True,
        update_target_actor=True,
        collect_metrics=True,
        diagnostic_batch=None,
    ):
        batches = (critic_batch, target_batch)
        q_due = (update_critic, update_target_critic)
        p_due = (update_actor, update_target_actor)
        if not all(isinstance(b, ValueMemoryBatch) for b in batches):
            raise TypeError("Value memory requires its own replay type")
        if critic_batch.owner is target_batch.owner:
            raise ValueError("The two learners require distinct replay buffers")
        plans, old = ([], [])
        for pn, qn, b, due, actor_due in zip(POLICIES, CRITICS, batches, q_due, p_due, strict=True):
            if not isinstance(b, ValueMemoryBatch):
                raise TypeError("Value memory requires its own replay type")
            b.validate_memory()
            plan = self.memory_proposal(b, pn, qn) if due else None
            if plan is not None and (not all(bool(torch.isfinite(x).all().cpu()) for x in plan)):
                raise FloatingPointError("Non-finite bootstrap proposal: no update was applied")
            plans.append(plan)
            if actor_due:
                policy = getattr(self, pn)
                with torch.no_grad():
                    old.append(
                        (
                            tuple((p.detach().clone() for p in policy.parameters())),
                            policy(b.observations).detach(),
                        )
                    )
            else:
                old.append(None)
        metrics = super().update(
            critic_batch,
            target_batch,
            update_critic=update_critic,
            update_target_critic=update_target_critic,
            update_actor=update_actor,
            update_target_actor=update_target_actor,
            collect_metrics=collect_metrics,
            diagnostic_batch=diagnostic_batch,
        )
        for pn, b, prior in zip(POLICIES, batches, old, strict=True):
            if prior is not None:
                rms, scale = self._limit_policy_step(pn, b.observations, *prior)
                if collect_metrics:
                    metrics[pn + "_action_step_rms"] = rms
                    metrics[pn + "_step_scale"] = scale
        self.update_round += 1
        for qn, b, plan in zip(CRITICS, batches, plans, strict=True):
            if plan is not None:
                proposal, live, mix = plan
                b.commit_memory(proposal, self.update_round)
                if collect_metrics:
                    metrics.update(
                        {
                            qn + "_reference_mean": float(b.reference_values.mean().cpu()),
                            qn + "_live_bootstrap_mean": float(live.mean().cpu()),
                            qn + "_reference_change_abs": float(
                                (proposal - b.reference_values).abs().mean().cpu()
                            ),
                            qn + "_reference_mix_mean": float(mix.mean().cpu()),
                        }
                    )
        for key in (
            "actor_q_target_mean",
            "target_actor_q_critic_mean",
            "actor_q_gap_abs_mean",
            "target_actor_q_gap_abs_mean",
        ):
            metrics.pop(key, None)
        return metrics

    def state_dict(self):
        state = super().state_dict()
        state["value_memory_algorithm"] = dict(version=1, update_round=self.update_round)
        return state

    def load_state_dict(self, state):
        memory = state.get("value_memory_algorithm", {})
        if (
            memory.get("version") != 1
            or type(memory.get("update_round")) is not int
            or memory["update_round"] < 0
        ):
            raise ValueError("Checkpoint lacks value-memory update state")
        super().load_state_dict(state)
        self.update_round = memory["update_round"]
