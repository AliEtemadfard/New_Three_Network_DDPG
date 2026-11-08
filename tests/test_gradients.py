from __future__ import annotations

import copy

import pytest
import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.replay_buffer import ReplayBatch


def _parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _changed(before: list[torch.Tensor], module: torch.nn.Module) -> bool:
    return any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, module.parameters(), strict=True)
    )


def test_critic_phase_changes_only_online_critic(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    actor_before = _parameters(algorithm.actor)
    critic_before = _parameters(algorithm.critic)
    target_before = _parameters(algorithm.target_critic)
    algorithm.update(
        batch,
        batch,
        update_critic=True,
        update_target_critic=False,
        update_actor=False,
    )
    assert _changed(critic_before, algorithm.critic)
    assert not _changed(actor_before, algorithm.actor)
    assert not _changed(target_before, algorithm.target_critic)


def test_target_phase_changes_only_target_critic(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    actor_before = _parameters(algorithm.actor)
    critic_before = _parameters(algorithm.critic)
    target_before = _parameters(algorithm.target_critic)
    algorithm.update(
        batch,
        batch,
        update_critic=False,
        update_target_critic=True,
        update_actor=False,
    )
    assert _changed(target_before, algorithm.target_critic)
    assert not _changed(actor_before, algorithm.actor)
    assert not _changed(critic_before, algorithm.critic)


def test_actor_phase_freezes_target_critic_but_preserves_action_gradient(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    actor_before = _parameters(algorithm.actor)
    critic_before = _parameters(algorithm.critic)
    target_before = _parameters(algorithm.target_critic)
    target_optimizer_before = copy.deepcopy(algorithm.target_critic_optimizer.state_dict())
    target_outputs: list[torch.Tensor] = []
    critic_outputs: list[torch.Tensor] = []
    handles = [
        algorithm.target_critic.register_forward_hook(
            lambda _module, _inputs, output: target_outputs.append(output.detach().clone())
        ),
        algorithm.critic.register_forward_hook(
            lambda _module, _inputs, output: critic_outputs.append(output.detach().clone())
        ),
    ]
    try:
        metrics = algorithm.update(
            batch,
            batch,
            update_critic=False,
            update_target_critic=False,
            update_actor=True,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert _changed(actor_before, algorithm.actor)
    assert metrics["actor_gradient_norm"] > 0
    critic_q = critic_outputs[-1].flatten()
    target_q = target_outputs[-1].flatten()
    expected_drive = 0.5 * (critic_q + target_q).mean() - (
        algorithm.config.actor_disagreement_penalty * (critic_q - target_q).abs().mean()
    )
    assert metrics["actor_loss"] == pytest.approx(float(-expected_drive))
    assert not _changed(critic_before, algorithm.critic)
    assert not _changed(target_before, algorithm.target_critic)
    assert all(parameter.grad is None for parameter in algorithm.critic.parameters())
    assert all(parameter.grad is None for parameter in algorithm.target_critic.parameters())
    assert algorithm.target_critic_optimizer.state_dict() == target_optimizer_before
