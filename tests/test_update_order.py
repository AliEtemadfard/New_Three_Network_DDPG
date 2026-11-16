from __future__ import annotations

from collections.abc import Callable

import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.replay_buffer import ReplayBatch


def _shifted_batch(batch: ReplayBatch, shift: float) -> ReplayBatch:
    return ReplayBatch(
        observations=batch.observations + shift,
        actions=batch.actions,
        rewards=batch.rewards + shift,
        next_observations=batch.next_observations + shift,
        terminated=batch.terminated,
        truncated=batch.truncated,
        bootstrap_mask=batch.bootstrap_mask,
    )


def test_all_gradients_are_computed_before_optimizer_steps(
    algorithm: ThreeNetworkAlgorithm,
    batch: ReplayBatch,
) -> None:
    events: list[str] = []

    def wrap_step(name: str, original: Callable[..., object]) -> Callable[..., object]:
        def wrapped(*args: object, **kwargs: object) -> object:
            events.append(name)
            return original(*args, **kwargs)

        return wrapped

    algorithm.critic_optimizer.step = wrap_step("critic_step", algorithm.critic_optimizer.step)  # type: ignore[method-assign]
    algorithm.target_critic_optimizer.step = wrap_step(
        "target_step", algorithm.target_critic_optimizer.step
    )  # type: ignore[method-assign]
    algorithm.actor_optimizer.step = wrap_step("actor_step", algorithm.actor_optimizer.step)  # type: ignore[method-assign]

    algorithm.update(batch, _shifted_batch(batch, 0.3))
    assert events == ["critic_step", "target_step", "actor_step"]


def test_q_networks_use_distinct_batches_and_actor_uses_critic_batch(
    algorithm: ThreeNetworkAlgorithm,
    batch: ReplayBatch,
) -> None:
    target_batch = _shifted_batch(batch, 0.3)
    actor_inputs: list[torch.Tensor] = []
    original = algorithm.actor.rsample

    def record(observations, noise):
        actor_inputs.append(observations.detach().clone())
        return original(observations, noise)

    algorithm.actor.rsample = record
    try:
        metrics = algorithm.update(batch, target_batch)
    finally:
        algorithm.actor.rsample = original
    assert len(actor_inputs) == 3
    torch.testing.assert_close(actor_inputs[0], batch.next_observations)
    torch.testing.assert_close(actor_inputs[1], target_batch.next_observations)
    torch.testing.assert_close(actor_inputs[2], batch.observations)
    assert metrics["critic_reward_mean"] != metrics["target_reward_mean"]
