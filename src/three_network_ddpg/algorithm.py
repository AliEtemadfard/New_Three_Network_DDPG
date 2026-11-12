"""Symmetric cross-bootstrap objectives with independent minibatches."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import nn

from .config import ExperimentConfig
from .networks import Actor, Critic, SquashedGaussianActor, gradient_norm
from .q_entropy import q_action_entropy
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
    bootstrap_entropy: torch.Tensor | None = None


@dataclass(frozen=True)
class ActorObjectiveValues:
    actions: torch.Tensor
    q_critic: torch.Tensor
    q_target: torch.Tensor
    mean_q: torch.Tensor
    disagreement_penalty: torch.Tensor
    drive: torch.Tensor
    loss: torch.Tensor
    residual_d: torch.Tensor | None = None
    residual_d_prime: torch.Tensor | None = None
    log_probability: torch.Tensor | None = None


def symmetric_objective_values(
    batch: ReplayBatch,
    q_critic_current: torch.Tensor,
    q_target_current: torch.Tensor,
    q_critic_next: torch.Tensor,
    q_target_next: torch.Tensor,
    *,
    gamma: float,
    bootstrap_entropy: torch.Tensor | None = None,
) -> SymmetricObjectiveValues:
    """Compute D, D-prime, and their shared squared objective."""
    reward = batch.rewards.flatten()
    mask = batch.bootstrap_mask.flatten()
    q_critic_current = q_critic_current.flatten()
    q_target_current = q_target_current.flatten()
    q_critic_next = q_critic_next.flatten()
    q_target_next = q_target_next.flatten()
    bonus = bootstrap_entropy.flatten() if bootstrap_entropy is not None else 0.0
    residual_d = reward + mask * gamma * (q_target_next + bonus) - q_critic_current
    residual_d_prime = reward + mask * gamma * (q_critic_next + bonus) - q_target_current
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
        bootstrap_entropy,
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


def effective_q_regularizer_coefficient(config: ExperimentConfig, environment_step: int) -> float:
    """Hold beta during warmup, then linearly decay on a fixed horizon."""
    if environment_step < 0:
        raise ValueError("environment_step cannot be negative")
    if config.q_regularizer_schedule == "constant":
        return config.q_regularizer_coefficient
    end = config.q_regularizer_decay_end_step or config.total_environment_steps
    progress = min(
        1.0, max(0.0, (environment_step - config.warmup_steps) / (end - config.warmup_steps))
    )
    floor = (
        config.q_regularizer_floor if config.q_regularizer_schedule == "linear_to_floor" else 0.0
    )
    return floor + (config.q_regularizer_coefficient - floor) * (1.0 - progress)


def rms_q(values: torch.Tensor) -> torch.Tensor:
    """Batch-normalized L2 norm, including a finite zero subgradient at Q=0."""
    return torch.linalg.vector_norm(values.flatten(), ord=2) / math.sqrt(values.numel())


def mean_residual_actor_objective_values(
    batch: ReplayBatch,
    q_critic_current: torch.Tensor,
    q_target_current: torch.Tensor,
    q_critic_next: torch.Tensor,
    q_target_next: torch.Tensor,
    actions: torch.Tensor,
    *,
    gamma: float,
) -> ActorObjectiveValues:
    """Maximize mean((D + D') / 2), differentiating both next-state Q paths.

    Replay actions are fixed. Current-state Q values contribute to the value of
    the residuals, while only Q(s', actor(s')) supplies the Actor gradient.
    The residuals are signed and unsquared; gamma and terminal masks remain.
    """
    q_critic_next = q_critic_next.flatten()
    q_target_next = q_target_next.flatten()
    reward = batch.rewards.flatten()
    discount = gamma * batch.bootstrap_mask.flatten()
    d = reward + discount * q_target_next - q_critic_current.detach().flatten()
    d_prime = reward + discount * q_critic_next - q_target_current.detach().flatten()
    drive = 0.5 * (d + d_prime).mean()
    mean_q = 0.5 * (q_critic_next + q_target_next).mean()
    return ActorObjectiveValues(
        actions,
        q_critic_next,
        q_target_next,
        mean_q,
        drive.new_zeros(()),
        drive,
        -drive,
        d,
        d_prime,
    )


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
        self.policy_entropy_enabled = (
            config.algorithm_variant == "symmetric_semi_gradient_policy_entropy_v1"
        )
        stochastic = (
            self.policy_entropy_enabled
            or config.algorithm_variant == "symmetric_semi_gradient_stochastic_actor_v1"
        )
        if stochastic != isinstance(actor, SquashedGaussianActor):
            raise ValueError("The Actor class must match the configured algorithm variant")
        # Separate streams keep evaluation and diagnostics from changing training samples.
        self._policy_rngs = {
            name: torch.Generator(device="cpu").manual_seed(config.actor_sampling_seed + offset)
            for offset, name in enumerate(("training", "collection", "diagnostic"))
        }
        # Independent of exploration, replay sampling, and global Torch RNGs.
        self._q_entropy_rng = torch.Generator(device="cpu").manual_seed(config.q_entropy_seed)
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
        self.log_alpha = (
            nn.Parameter(
                actor.action_scale.new_tensor(math.log(config.policy_entropy_initial_alpha))
            )
            if self.policy_entropy_enabled
            else None
        )
        self.alpha_optimizer = (
            torch.optim.Adam(
                [self.log_alpha],
                lr=config.policy_entropy_learning_rate,
                betas=config.adam_betas,
                eps=config.adam_eps,
            )
            if self.log_alpha is not None
            else None
        )
        # Transform a normalized-action entropy target into the density's action units.
        normalized_target = config.policy_entropy_target
        if normalized_target is None:
            normalized_target = -float(actor.action_scale.numel())
        self.target_entropy = normalized_target + float(actor.action_scale.log().sum().cpu())

    def entropy_alpha(self) -> torch.Tensor:
        """Detached temperature: Actor/Q losses never update log alpha."""
        if self.log_alpha is None:
            return self.actor.action_scale.new_zeros(())
        return self.log_alpha.detach().exp()

    def _clip(self, module: nn.Module) -> None:
        if self.config.gradient_clipping is not None:
            torch.nn.utils.clip_grad_norm_(module.parameters(), self.config.gradient_clipping)

    def _shared_objective(
        self,
        batch: ReplayBatch,
        *,
        actor_requires_grad: bool,
        policy_noise: torch.Tensor | None = None,
        entropy_alpha: torch.Tensor | None = None,
    ) -> SymmetricObjectiveValues:
        bootstrap_entropy = None
        if self.policy_entropy_enabled:
            if policy_noise is None:
                policy_noise = self._policy_noise(batch.next_observations, "training")
            next_actions, log_prob = self.actor.rsample(batch.next_observations, policy_noise)
            alpha = self.entropy_alpha() if entropy_alpha is None else entropy_alpha
            bootstrap_entropy = -alpha * log_prob
        else:
            next_actions = self.sample_policy_action(batch.next_observations, noise=policy_noise)
        if not actor_requires_grad:
            next_actions = next_actions.detach()
            if bootstrap_entropy is not None:
                bootstrap_entropy = bootstrap_entropy.detach()
        return symmetric_objective_values(
            batch,
            self.critic(batch.observations, batch.actions),
            self.target_critic(batch.observations, batch.actions),
            self.critic(batch.next_observations, next_actions),
            self.target_critic(batch.next_observations, next_actions),
            gamma=self.config.gamma,
            bootstrap_entropy=bootstrap_entropy,
        )

    def _q_losses(
        self,
        critic_batch: ReplayBatch,
        critic_objective: SymmetricObjectiveValues,
        target_batch: ReplayBatch,
        target_objective: SymmetricObjectiveValues,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared 0.5 E[D^2 + D'^2], differentiating only the selected Q.

        Keep both current and next-state outputs of the selected network live.
        The other Q, policy samples, and any entropy bonus are held fixed.
        Independent minibatches estimate the same population objective.
        """
        return (
            symmetric_objective_values(
                critic_batch,
                critic_objective.q_critic_current,
                critic_objective.q_target_current.detach(),
                critic_objective.q_critic_next,
                critic_objective.q_target_next.detach(),
                gamma=self.config.gamma,
                bootstrap_entropy=(
                    critic_objective.bootstrap_entropy.detach()
                    if critic_objective.bootstrap_entropy is not None
                    else None
                ),
            ).total,
            symmetric_objective_values(
                target_batch,
                target_objective.q_critic_current.detach(),
                target_objective.q_target_current,
                target_objective.q_critic_next.detach(),
                target_objective.q_target_next,
                gamma=self.config.gamma,
                bootstrap_entropy=(
                    target_objective.bootstrap_entropy.detach()
                    if target_objective.bootstrap_entropy is not None
                    else None
                ),
            ).total,
        )

    def _policy_noise(self, observations: torch.Tensor, stream: str) -> torch.Tensor:
        return torch.randn(
            (observations.shape[0], self.actor.action_scale.numel()),
            generator=self._policy_rngs[stream],
            dtype=observations.dtype,
            device="cpu",
        ).to(observations.device)

    def sample_policy_action(
        self,
        observations: torch.Tensor,
        *,
        stream: str = "training",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(self.actor, SquashedGaussianActor):
            if noise is None:
                noise = self._policy_noise(observations, stream)
            return self.actor.rsample(observations, noise)[0]
        return self.actor(observations)

    def _actor_objective(self, batch: ReplayBatch) -> ActorObjectiveValues:
        if self.config.algorithm_variant == "symmetric_semi_gradient_mean_residual_actor_v1":
            actions = self.actor(batch.next_observations)
            with torch.no_grad():
                q_critic_current = self.critic(batch.observations, batch.actions)
                q_target_current = self.target_critic(batch.observations, batch.actions)
            return mean_residual_actor_objective_values(
                batch,
                q_critic_current,
                q_target_current,
                self.critic(batch.next_observations, actions),
                self.target_critic(batch.next_observations, actions),
                actions,
                gamma=self.config.gamma,
            )
        log_probability = None
        if isinstance(self.actor, SquashedGaussianActor):
            actions, log_probability = self.actor.rsample(
                batch.observations, self._policy_noise(batch.observations, "training")
            )
        else:
            actions = self.actor(batch.observations)
        objective = actor_objective_values(
            self.critic(batch.observations, actions),
            self.target_critic(batch.observations, actions),
            actions,
            disagreement_penalty=self.config.actor_disagreement_penalty,
        )
        if self.policy_entropy_enabled:
            assert log_probability is not None
            drive = objective.drive - self.entropy_alpha() * log_probability.mean()
            objective = replace(objective, drive=drive, loss=-drive)
        return replace(objective, log_probability=log_probability)

    def _sample_q_entropy_actions(self, observations: torch.Tensor) -> torch.Tensor:
        """Sample K actions independently per state, uniformly within bounds."""
        unit = torch.rand(
            (
                observations.shape[0],
                self.config.q_entropy_num_actions,
                self.actor.action_scale.numel(),
            ),
            generator=self._q_entropy_rng,
            dtype=observations.dtype,
            device="cpu",
        ).to(observations.device)
        return self.actor.action_bias + (2.0 * unit - 1.0) * self.actor.action_scale

    def _q_entropy_term(
        self,
        network: Critic,
        observations: torch.Tensor,
        coefficient: float,
        candidates: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if coefficient == 0.0:
            zero = observations.new_zeros(())
            return zero, zero
        if candidates is None:
            candidates = self._sample_q_entropy_actions(observations)
        candidates = candidates.detach()
        count = candidates.shape[1]
        states = observations.detach().unsqueeze(1).expand(-1, count, -1)
        values = network(
            states.reshape(-1, observations.shape[-1]),
            candidates.reshape(-1, candidates.shape[-1]),
        ).reshape(observations.shape[0], count)
        entropy = q_action_entropy(values, self.config.q_entropy_temperature).mean()
        return entropy, -coefficient * entropy

    def _diagnostic_objective(
        self,
        batch: ReplayBatch,
        candidates: torch.Tensor | None,
        *,
        environment_step: int = 0,
        policy_noise: torch.Tensor | None = None,
        entropy_alpha: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full residual diagnostic plus regularizers at a fixed step/coefficient."""
        objective = self._shared_objective(
            batch, actor_requires_grad=True, policy_noise=policy_noise, entropy_alpha=entropy_alpha
        )
        bellman = objective.total
        beta = effective_q_regularizer_coefficient(self.config, environment_step)
        rms_component = (
            beta * (rms_q(objective.q_critic_current) + rms_q(objective.q_target_current))
            if beta > 0
            else bellman.new_zeros(())
        )
        _, critic_component = self._q_entropy_term(
            self.critic, batch.observations, self.config.critic_q_entropy_coefficient, candidates
        )
        _, target_component = self._q_entropy_term(
            self.target_critic,
            batch.observations,
            self.config.target_q_entropy_coefficient,
            candidates,
        )
        entropy_component = critic_component + target_component
        return (
            bellman + entropy_component + rms_component,
            bellman,
            entropy_component,
            rms_component,
        )

    def _update_b_without_metrics(
        self,
        critic_batch: ReplayBatch,
        target_batch: ReplayBatch,
        *,
        update_critic: bool,
        update_target_critic: bool,
        update_actor: bool,
    ) -> dict[str, float]:
        """The same full-residual directions, without scalar reporting."""
        for optimizer in (
            self.critic_optimizer,
            self.target_critic_optimizer,
            self.actor_optimizer,
        ):
            optimizer.zero_grad(set_to_none=True)
        # Both Q evaluations at the next state are required by the shared loss.
        critic_objective = self._shared_objective(critic_batch, actor_requires_grad=False)
        target_objective = self._shared_objective(target_batch, actor_requires_grad=False)
        c_loss, t_loss = self._q_losses(
            critic_batch, critic_objective, target_batch, target_objective
        )
        actor_objective = self._actor_objective(critic_batch)
        directions = []
        for module, objective, due, ascent in (
            (self.critic, c_loss, update_critic, False),
            (self.target_critic, t_loss, update_target_critic, False),
            (self.actor, actor_objective.drive, update_actor, True),
        ):
            if due:
                parameters = tuple(module.parameters())
                gradients = torch.autograd.grad(objective, parameters)
                _assign(parameters, _negate(gradients) if ascent else gradients)
                self._clip(module)
                directions.extend(p.grad.detach().flatten() for p in parameters)
        # One device synchronization, while retaining finite checks on every update.
        finite = torch.isfinite(torch.stack((c_loss, t_loss, actor_objective.loss))).all()
        if directions:
            finite = finite & torch.isfinite(torch.cat(directions)).all()
        if not bool(finite.cpu()):
            return {"critic_loss": float("nan")}
        for optimizer, due in (
            (self.critic_optimizer, update_critic),
            (self.target_critic_optimizer, update_target_critic),
            (self.actor_optimizer, update_actor),
        ):
            if due:
                optimizer.step()
        return {}

    def update(
        self,
        critic_batch: ReplayBatch,
        target_batch: ReplayBatch,
        *,
        diagnostic_batch: ReplayBatch | None = None,
        environment_step: int = 0,
        update_critic: bool = True,
        update_target_critic: bool = True,
        update_actor: bool = True,
        collect_metrics: bool = True,
    ) -> dict[str, float]:
        """Use distinct Q-training batches and the Critic batch for the Actor."""
        if (
            not collect_metrics
            and diagnostic_batch is None
            and self.config.algorithm_variant == "symmetric_semi_gradient_stochastic_actor_v1"
        ):
            return self._update_b_without_metrics(
                critic_batch,
                target_batch,
                update_critic=update_critic,
                update_target_critic=update_target_critic,
                update_actor=update_actor,
            )
        critic_parameters = tuple(self.critic.parameters())
        target_parameters = tuple(self.target_critic.parameters())
        actor_parameters = tuple(self.actor.parameters())
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.target_critic_optimizer.zero_grad(set_to_none=True)
        self.actor_optimizer.zero_grad(set_to_none=True)
        alpha_before = self.entropy_alpha().clone()
        alpha_loss = None
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.zero_grad(set_to_none=True)

        critic_objective = self._shared_objective(critic_batch, actor_requires_grad=False)
        target_objective = self._shared_objective(target_batch, actor_requires_grad=False)
        actor_objective = self._actor_objective(critic_batch)
        critic_loss, target_critic_loss = self._q_losses(
            critic_batch,
            critic_objective,
            target_batch,
            target_objective,
        )
        critic_bellman = critic_loss
        target_bellman = target_critic_loss
        beta = effective_q_regularizer_coefficient(self.config, environment_step)
        critic_rms = rms_q(critic_objective.q_critic_current)
        target_rms = rms_q(target_objective.q_target_current)
        critic_regularizer = beta * critic_rms if update_critic else critic_rms.new_zeros(())
        target_regularizer = beta * target_rms if update_target_critic else target_rms.new_zeros(())
        critic_entropy, critic_entropy_component = self._q_entropy_term(
            self.critic,
            critic_batch.observations,
            self.config.critic_q_entropy_coefficient if update_critic else 0.0,
        )
        target_entropy, target_entropy_component = self._q_entropy_term(
            self.target_critic,
            target_batch.observations,
            self.config.target_q_entropy_coefficient if update_target_critic else 0.0,
        )
        critic_loss = critic_bellman + critic_entropy_component + critic_regularizer
        target_critic_loss = target_bellman + target_entropy_component + target_regularizer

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
        if self.log_alpha is not None and update_actor:
            assert actor_objective.log_probability is not None
            alpha_loss = -(
                self.log_alpha * (actor_objective.log_probability.detach() + self.target_entropy)
            ).mean()
            self.log_alpha.grad = torch.autograd.grad(alpha_loss, self.log_alpha)[0].detach()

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
            "critic_bellman_component": float(critic_bellman.detach().cpu()),
            "target_bellman_component": float(target_bellman.detach().cpu()),
            "q_regularizer_coefficient_effective": beta,
            "critic_q_rms": float(critic_rms.detach().cpu()),
            "target_q_rms": float(target_rms.detach().cpu()),
            "critic_q_regularizer_component": float(critic_regularizer.detach().cpu()),
            "target_q_regularizer_component": float(target_regularizer.detach().cpu()),
            "critic_q_entropy_component": float(critic_entropy_component.detach().cpu()),
            "target_q_entropy_component": float(target_entropy_component.detach().cpu()),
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
        if isinstance(self.actor, SquashedGaussianActor):
            with torch.no_grad():
                mean, log_std = self.actor.distribution_parameters(critic_batch.observations)
                normalized_mean = mean.tanh()
                raw_log_std = self.actor.log_std_head(
                    self.actor.network[:-1](critic_batch.observations)
                )
                assert actor_objective.log_probability is not None
                # Existing saturation guard measures the evaluation policy, not a lucky sample.
                metrics["actor_sample_saturation_fraction"] = metrics[
                    "actor_action_saturation_fraction"
                ]
                metrics["actor_action_saturation_fraction"] = float(
                    (normalized_mean.abs() > 0.95).float().mean().cpu()
                )
                metrics.update(
                    actor_policy_raw_log_std_mean=float(raw_log_std.mean().cpu()),
                    actor_policy_lower_clamp_fraction=float(
                        (raw_log_std <= self.actor.log_std_min).float().mean().cpu()
                    ),
                    actor_policy_upper_clamp_fraction=float(
                        (raw_log_std >= self.actor.log_std_max).float().mean().cpu()
                    ),
                    actor_std_head_gradient_norm=gradient_norm(
                        self.actor.log_std_head.parameters()
                    ),
                    actor_policy_std_mean=float(log_std.exp().mean().cpu()),
                    actor_policy_std_min=float(log_std.exp().min().cpu()),
                    actor_policy_std_max=float(log_std.exp().max().cpu()),
                    actor_policy_log_std_mean=float(log_std.mean().cpu()),
                    actor_policy_entropy_mc=float(-actor_objective.log_probability.mean().cpu()),
                    actor_mean_tanh_slope=float((1 - normalized_mean.square()).mean().cpu()),
                    actor_mean_abs_logit=float(mean.abs().mean().cpu()),
                )
        if self.policy_entropy_enabled:
            assert actor_objective.log_probability is not None
            metrics.update(
                policy_entropy_alpha=float(alpha_before.cpu()),
                policy_entropy_target=self.target_entropy,
                actor_policy_entropy_component=float(
                    (-alpha_before * actor_objective.log_probability.mean()).detach().cpu()
                ),
                critic_bootstrap_entropy_mean=float(
                    critic_objective.bootstrap_entropy.detach().mean().cpu()
                ),
                target_bootstrap_entropy_mean=float(
                    target_objective.bootstrap_entropy.detach().mean().cpu()
                ),
            )
            if alpha_loss is not None:
                metrics["policy_entropy_alpha_loss"] = float(alpha_loss.detach().cpu())
        if actor_objective.residual_d is not None:
            # Existing current-state Actor Q fields retain their original meaning
            # for historical runs. This variant records explicitly next-state Qs.
            for name in (
                "actor_q_critic_mean",
                "actor_q_target_mean",
                "actor_q_average_mean",
                "actor_disagreement_penalty",
                "actor_q_gap_abs_mean",
            ):
                metrics.pop(name)
            assert actor_objective.residual_d_prime is not None
            metrics.update(
                actor_d_mean=float(actor_objective.residual_d.detach().mean().cpu()),
                actor_d_prime_mean=float(actor_objective.residual_d_prime.detach().mean().cpu()),
                actor_residual_mean=float(actor_objective.drive.detach().cpu()),
                actor_q_critic_next_mean=float(actor_objective.q_critic.detach().mean().cpu()),
                actor_q_target_next_mean=float(actor_objective.q_target.detach().mean().cpu()),
                actor_q_next_average_mean=float(actor_objective.mean_q.detach().cpu()),
            )
        for prefix, entropy, enabled in (
            (
                "critic",
                critic_entropy,
                update_critic and self.config.critic_q_entropy_coefficient > 0,
            ),
            (
                "target",
                target_entropy,
                update_target_critic and self.config.target_q_entropy_coefficient > 0,
            ),
        ):
            if enabled:
                metrics[f"{prefix}_q_entropy"] = float(entropy.detach().cpu())
                metrics[f"{prefix}_q_entropy_normalized"] = metrics[
                    f"{prefix}_q_entropy"
                ] / math.log(self.config.q_entropy_num_actions)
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
            diagnostic_candidates = (
                self._sample_q_entropy_actions(diagnostic_batch.observations)
                if self.config.critic_q_entropy_coefficient > 0
                or self.config.target_q_entropy_coefficient > 0
                else None
            )
            diagnostic_policy_noise = (
                self._policy_noise(diagnostic_batch.next_observations, "diagnostic")
                if isinstance(self.actor, SquashedGaussianActor)
                else None
            )
            diagnostic_total, diagnostic_bellman, diagnostic_entropy, diagnostic_rms = (
                self._diagnostic_objective(
                    diagnostic_batch,
                    diagnostic_candidates,
                    environment_step=environment_step,
                    policy_noise=diagnostic_policy_noise,
                    entropy_alpha=alpha_before,
                )
            )
            all_parameters = critic_parameters + target_parameters + actor_parameters
            gradients = tuple(torch.autograd.grad(diagnostic_total, all_parameters))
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
                "objective_before": float(diagnostic_total.detach().cpu()),
                "candidates": diagnostic_candidates,
                "policy_noise": diagnostic_policy_noise,
                "validation_critic": validation_critic,
                "validation_target": validation_target,
                "validation_actor": validation_actor,
                "critic_before": _clone_parameters(critic_parameters),
                "target_before": _clone_parameters(target_parameters),
                "actor_before": _clone_parameters(actor_parameters),
            }
            metrics.update(
                stability_bellman_objective_before=float(diagnostic_bellman.detach().cpu()),
                stability_q_entropy_component_before=float(diagnostic_entropy.detach().cpu()),
                stability_q_regularizer_component_before=float(diagnostic_rms.detach().cpu()),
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
            if self.alpha_optimizer is not None:
                self.alpha_optimizer.step()
                metrics["policy_entropy_alpha_after"] = float(self.entropy_alpha().cpu())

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
                after_total, after_bellman, after_entropy, after_rms = self._diagnostic_objective(
                    diagnostic_batch,
                    stability["candidates"],  # type: ignore[arg-type]
                    environment_step=environment_step,
                    policy_noise=stability["policy_noise"],  # type: ignore[arg-type]
                    entropy_alpha=alpha_before,
                )
                objective_after = float(after_total.cpu())
            objective_before = float(stability["objective_before"])
            actual_delta = objective_after - objective_before
            metrics.update(
                stability_bellman_objective_after=float(after_bellman.cpu()),
                stability_q_entropy_component_after=float(after_entropy.cpu()),
                stability_q_regularizer_component_after=float(after_rms.cpu()),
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
        result = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "target_critic_optimizer": self.target_critic_optimizer.state_dict(),
            "q_entropy_rng_state": self._q_entropy_rng.get_state().clone(),
            "policy_rng_states": {
                name: rng.get_state().clone() for name, rng in self._policy_rngs.items()
            },
        }
        if self.log_alpha is not None:
            result["log_alpha"] = self.log_alpha.detach().clone()
            result["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        return result

    def load_state_dict(self, state: dict[str, object]) -> None:
        if self.log_alpha is not None:
            if "log_alpha" not in state or "alpha_optimizer" not in state:
                raise ValueError("Case C checkpoints require log_alpha and alpha_optimizer")
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"].to(self.log_alpha.device))
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        if "policy_rng_states" in state:
            for name, rng in self._policy_rngs.items():
                rng.set_state(state["policy_rng_states"][name].cpu())  # type: ignore[index,union-attr]
        elif isinstance(self.actor, SquashedGaussianActor):
            raise ValueError("Stochastic Actor checkpoints must contain policy_rng_states")
        if "q_entropy_rng_state" in state:
            self._q_entropy_rng.set_state(state["q_entropy_rng_state"].cpu())  # type: ignore[union-attr]
        elif self.config.critic_q_entropy_coefficient or self.config.target_q_entropy_coefficient:
            raise ValueError("Entropy-enabled checkpoints must contain q_entropy_rng_state")
        self.actor.load_state_dict(state["actor"])  # type: ignore[arg-type]
        self.critic.load_state_dict(state["critic"])  # type: ignore[arg-type]
        self.target_critic.load_state_dict(state["target_critic"])  # type: ignore[arg-type]
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])  # type: ignore[arg-type]
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])  # type: ignore[arg-type]
        self.target_critic_optimizer.load_state_dict(  # type: ignore[arg-type]
            state["target_critic_optimizer"]
        )
