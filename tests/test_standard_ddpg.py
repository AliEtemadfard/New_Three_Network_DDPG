from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.networks import Actor, Critic
from three_network_ddpg.replay_buffer import ReplayBatch
from three_network_ddpg.standard_ddpg.algorithm import DDPGAlgorithm, critic_loss_values
from three_network_ddpg.standard_ddpg.config import DDPGConfig


def _algorithm(polyak: float = 0.75) -> DDPGAlgorithm:
    config = replace(
        DDPGConfig(),
        environment_id="Pendulum-v1",
        evaluation_seeds=(101,),
        evaluation_episodes=1,
        hidden_layers=(8,),
        batch_size=4,
        replay_capacity=32,
        polyak=polyak,
    )
    torch.manual_seed(17)
    return DDPGAlgorithm(
        Actor(2, np.array([-1.0]), np.array([1.0]), config.hidden_layers),
        Critic(2, 1, config.hidden_layers),
        Actor(2, np.array([-1.0]), np.array([1.0]), config.hidden_layers),
        Critic(2, 1, config.hidden_layers),
        config,
    )


def _parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _unchanged(before: list[torch.Tensor], module: torch.nn.Module) -> bool:
    return all(
        torch.equal(old, new.detach()) for old, new in zip(before, module.parameters(), strict=True)
    )


def test_ddpg_critic_loss_matches_direct_detached_bellman_calculation(
    batch: ReplayBatch,
) -> None:
    q_current = torch.tensor([0.3, -0.2, 0.7, 0.1], requires_grad=True)
    q_target_next = torch.tensor([0.1, 0.9, -0.2, 0.3], requires_grad=True)
    gamma = 0.97

    values = critic_loss_values(batch, q_current, q_target_next, gamma)
    expected_target = (
        batch.rewards.flatten() + gamma * batch.bootstrap_mask.flatten() * q_target_next.detach()
    )
    expected_loss = ((q_current - expected_target) ** 2).sum() / q_current.numel()

    torch.testing.assert_close(values.bellman_target, expected_target)
    torch.testing.assert_close(values.critic_loss, expected_loss)
    critic_gradient, target_gradient = torch.autograd.grad(
        values.critic_loss,
        (q_current, q_target_next),
        allow_unused=True,
    )
    torch.testing.assert_close(
        critic_gradient,
        2.0 * (q_current.detach() - expected_target) / q_current.numel(),
    )
    assert target_gradient is None


def test_ddpg_actor_uses_current_observations_and_does_not_change_critics(
    batch: ReplayBatch,
) -> None:
    algorithm = _algorithm()
    with torch.no_grad():
        expected_actor_loss = -algorithm.critic(
            batch.observations,
            algorithm.actor(batch.observations),
        ).mean()
    actor_inputs: list[torch.Tensor] = []
    handle = algorithm.actor.register_forward_pre_hook(
        lambda _module, inputs: actor_inputs.append(inputs[0].detach().clone())
    )
    critic_before = _parameters(algorithm.critic)
    target_actor_before = _parameters(algorithm.target_actor)
    target_critic_before = _parameters(algorithm.target_critic)
    try:
        metrics = algorithm.update(
            batch,
            update_critic=False,
            update_target_critic=False,
            update_actor=True,
        )
    finally:
        handle.remove()

    assert len(actor_inputs) == 1
    assert actor_inputs[0].equal(batch.observations)
    assert metrics["actor_loss"] == pytest.approx(float(expected_actor_loss))
    assert metrics["actor_gradient_norm"] > 0
    assert _unchanged(critic_before, algorithm.critic)
    assert _unchanged(target_actor_before, algorithm.target_actor)
    assert _unchanged(target_critic_before, algorithm.target_critic)
    assert all(parameter.grad is None for parameter in algorithm.critic.parameters())


def test_ddpg_targets_start_equal_are_frozen_and_follow_exact_polyak_update(
    batch: ReplayBatch,
) -> None:
    algorithm = _algorithm(polyak=0.75)
    assert all(not parameter.requires_grad for parameter in algorithm.target_actor.parameters())
    assert all(not parameter.requires_grad for parameter in algorithm.target_critic.parameters())
    for online, target in (
        (algorithm.actor, algorithm.target_actor),
        (algorithm.critic, algorithm.target_critic),
    ):
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters(), strict=True
        ):
            torch.testing.assert_close(online_parameter, target_parameter)

    target_actor_before = _parameters(algorithm.target_actor)
    target_critic_before = _parameters(algorithm.target_critic)
    with torch.no_grad():
        for parameter in algorithm.actor.parameters():
            parameter.add_(0.2)
        for parameter in algorithm.critic.parameters():
            parameter.sub_(0.3)
    actor_online = _parameters(algorithm.actor)
    critic_online = _parameters(algorithm.critic)

    algorithm.update(
        batch,
        update_critic=False,
        update_target_critic=True,
        update_actor=False,
    )

    for before, online, after in zip(
        target_actor_before,
        actor_online,
        algorithm.target_actor.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(after, 0.75 * before + 0.25 * online)
    for before, online, after in zip(
        target_critic_before,
        critic_online,
        algorithm.target_critic.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(after, 0.75 * before + 0.25 * online)


def test_ddpg_update_order_is_critic_then_actor_then_targets(batch: ReplayBatch) -> None:
    algorithm = _algorithm()
    events: list[str] = []
    handles = [
        algorithm.actor.register_forward_pre_hook(lambda *_: events.append("actor_forward")),
        algorithm.critic.register_forward_pre_hook(lambda *_: events.append("critic_forward")),
    ]
    original_critic_step = algorithm.critic_optimizer.step
    original_actor_step = algorithm.actor_optimizer.step
    original_target_update = algorithm._update_targets

    def critic_step(*args: object, **kwargs: object) -> object:
        events.append("critic")
        return original_critic_step(*args, **kwargs)

    def actor_step(*args: object, **kwargs: object) -> object:
        events.append("actor")
        return original_actor_step(*args, **kwargs)

    def target_update() -> None:
        events.append("targets")
        original_target_update()

    algorithm.critic_optimizer.step = critic_step  # type: ignore[method-assign]
    algorithm.actor_optimizer.step = actor_step  # type: ignore[method-assign]
    algorithm._update_targets = target_update  # type: ignore[method-assign]
    try:
        algorithm.update(batch)
    finally:
        for handle in handles:
            handle.remove()

    critic_step = events.index("critic")
    actor_forward = events.index("actor_forward")
    actor_step = events.index("actor")
    target_step = events.index("targets")
    assert critic_step < actor_forward < actor_step < target_step
    assert "critic_forward" in events[actor_forward + 1 : actor_step]
