from __future__ import annotations

from collections.abc import Callable

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.replay_buffer import ReplayBatch


def test_reference_update_order_and_actor_recomputation(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    events: list[str] = []
    handles = [
        algorithm.actor.register_forward_pre_hook(lambda *_: events.append("actor_forward")),
        algorithm.critic.register_forward_pre_hook(lambda *_: events.append("critic_forward")),
        algorithm.target_critic.register_forward_pre_hook(
            lambda *_: events.append("target_forward")
        ),
    ]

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

    try:
        algorithm.update(batch)
    finally:
        for handle in handles:
            handle.remove()

    critic_step = events.index("critic_step")
    target_step = events.index("target_step")
    actor_step = events.index("actor_step")
    assert critic_step < target_step < actor_step
    assert events[:5] == [
        "critic_forward",
        "target_forward",
        "actor_forward",
        "critic_forward",
        "target_forward",
    ]
    # The Actor path is recomputed after both critic steps and forms board residual D.
    assert events[target_step + 1 : actor_step] == [
        "actor_forward",
        "target_forward",
        "critic_forward",
    ]


def test_actor_objective_uses_next_observations(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    actor_inputs = []
    handle = algorithm.actor.register_forward_pre_hook(
        lambda _module, inputs: actor_inputs.append(inputs[0].detach().clone())
    )
    try:
        algorithm.update(
            batch,
            update_critic=False,
            update_target_critic=False,
            update_actor=True,
        )
    finally:
        handle.remove()

    assert len(actor_inputs) == 2
    for actor_input in actor_inputs:
        assert actor_input.equal(batch.next_observations)
