from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.evaluation import evaluate_policy
from three_network_ddpg.networks import Actor, Critic, SquashedGaussianActor
from three_network_ddpg.trainer import Trainer

VARIANT = "symmetric_semi_gradient_stochastic_actor_v1"


def stochastic_config(small_config, **changes):
    return replace(
        small_config,
        algorithm_variant=VARIANT,
        exploration_noise={
            "type": "gaussian",
            "std_fraction_of_action_scale": 0.0,
            "clip_to_action_bounds": True,
        },
        **changes,
    )


def make_algorithm(small_config):
    config = stochastic_config(small_config)
    config.validate()
    return ThreeNetworkAlgorithm(
        SquashedGaussianActor(2, np.array([-2.0]), np.array([2.0]), (8,)),
        Critic(2, 1, (8,)),
        Critic(2, 1, (8,)),
        config,
    )


def test_initial_mean_matches_baseline_and_density_matches_change_of_variables():
    torch.manual_seed(1001)
    baseline = Actor(2, np.array([-2.0]), np.array([4.0]), (8,))
    torch.manual_seed(1001)
    actor = SquashedGaussianActor(2, np.array([-2.0]), np.array([4.0]), (8,)).double()
    states = torch.tensor([[0.2, -0.1], [0.3, 0.7]], dtype=torch.float64)
    noise = torch.tensor([[0.8], [-1.2]], dtype=torch.float64)
    torch.testing.assert_close(actor(states).float(), baseline(states.float()))
    mean, log_std = actor.distribution_parameters(states)
    torch.testing.assert_close(log_std.exp(), torch.full_like(log_std, 0.1))
    actions, log_prob = actor.rsample(states, noise)
    u = mean + log_std.exp() * noise
    expected = (
        torch.distributions.Normal(mean, log_std.exp()).log_prob(u)
        - torch.log(1 - u.tanh().square())
        - np.log(3.0)
    ).sum(-1)
    torch.testing.assert_close(log_prob, expected)
    assert ((actions >= -2) & (actions <= 4)).all()
    with torch.no_grad():
        actor.network[-1].bias.fill_(60)
    _, saturated_log_prob = actor.rsample(states, noise)
    assert torch.isfinite(saturated_log_prob).all()


def test_pathwise_derivative_reaches_mean_and_std_heads():
    actor = SquashedGaussianActor(2, np.array([-1.0]), np.array([1.0]), (8,)).double()
    states = torch.tensor([[0.2, -0.1], [0.3, 0.7]], dtype=torch.float64)
    eps = torch.tensor([[0.8], [0.4]], dtype=torch.float64)
    mean, log_std = actor.distribution_parameters(states)
    action, _ = actor.rsample(states, eps)
    actual = torch.autograd.grad(
        action.sum(), (actor.network[-1].bias, actor.log_std_head.bias), retain_graph=True
    )
    slope = 1 - (mean + log_std.exp() * eps).tanh().square()
    torch.testing.assert_close(actual[0], slope.sum(0))
    torch.testing.assert_close(actual[1], (slope * log_std.exp() * eps).sum(0))
    assert actual[0].abs().sum() > 0 and actual[1].abs().sum() > 0


def test_actor_gradient_is_sampled_minimum_and_q_updates_freeze_other_networks(small_config, batch):
    algorithm = make_algorithm(small_config)
    rng = algorithm._policy_rngs["training"]
    state = rng.get_state()
    actual = algorithm._actor_objective(batch)
    grad = torch.autograd.grad(actual.drive, tuple(algorithm.actor.parameters()))
    rng.set_state(state)
    actions = algorithm.sample_policy_action(batch.observations)
    expected = torch.minimum(
        algorithm.critic(batch.observations, actions),
        algorithm.target_critic(batch.observations, actions),
    ).mean()
    torch.testing.assert_close(actual.drive, expected)
    wanted = torch.autograd.grad(expected, tuple(algorithm.actor.parameters()))
    for a, b in zip(grad, wanted, strict=True):
        torch.testing.assert_close(a, b)
    objective = algorithm._shared_objective(batch, actor_requires_grad=False)
    loss, _ = algorithm._q_losses(batch, objective, batch, objective)
    other = tuple(algorithm.actor.parameters()) + tuple(algorithm.target_critic.parameters())
    assert all(g is None for g in torch.autograd.grad(loss, other, allow_unused=True))
    assert all(p.grad is None for p in other)


def test_diagnostic_reuses_noise_and_does_not_change_training_stream(small_config, batch):
    algorithm = make_algorithm(small_config)
    for optimizer in (
        algorithm.actor_optimizer,
        algorithm.critic_optimizer,
        algorithm.target_critic_optimizer,
    ):
        for group in optimizer.param_groups:
            group["lr"] = 0.0
    control = copy.deepcopy(algorithm)
    metrics = algorithm.update(batch, batch, diagnostic_batch=batch)
    control.update(batch, batch)
    assert metrics["stability_actual_delta"] == 0.0
    assert metrics["actor_policy_std_mean"] == pytest.approx(0.1)
    torch.testing.assert_close(
        algorithm._policy_rngs["training"].get_state(), control._policy_rngs["training"].get_state()
    )
    torch.testing.assert_close(
        algorithm._policy_rngs["collection"].get_state(),
        control._policy_rngs["collection"].get_state(),
    )


def test_checkpoint_restores_all_sampling_streams_and_optimizer(small_config, batch):
    algorithm = make_algorithm(small_config)
    algorithm.update(batch, batch)
    algorithm.sample_policy_action(batch.observations, stream="collection")
    saved = copy.deepcopy(algorithm.state_dict())
    restored = make_algorithm(small_config)
    restored.load_state_dict(saved)
    for stream in ("training", "collection", "diagnostic"):
        torch.testing.assert_close(
            algorithm.sample_policy_action(batch.observations, stream=stream),
            restored.sample_policy_action(batch.observations, stream=stream),
            rtol=0,
            atol=0,
        )
    expected = algorithm.update(batch, batch)
    actual = restored.update(batch, batch)
    assert actual == expected
    for a, b in zip(algorithm.actor.parameters(), restored.actor.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    saved.pop("policy_rng_states")
    with pytest.raises(ValueError, match="policy_rng_states"):
        restored.load_state_dict(saved)


def test_collection_is_stochastic_and_evaluation_is_repeatable_and_isolated(small_config):
    config = stochastic_config(small_config, warmup_steps=0, max_episode_steps=3)
    trainer = Trainer(config).build()
    observation = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    algorithm = trainer.algorithm
    before = algorithm._policy_rngs["training"].get_state().clone()
    actions = np.array([trainer._select_action(observation, 1) for _ in range(64)])
    assert actions.std() > 0.01
    assert abs(actions).max() <= 2
    collection_state = algorithm._policy_rngs["collection"].get_state().clone()
    assert evaluate_policy(algorithm.actor, config) == evaluate_policy(algorithm.actor, config)
    torch.testing.assert_close(algorithm._policy_rngs["training"].get_state(), before)
    torch.testing.assert_close(algorithm._policy_rngs["collection"].get_state(), collection_state)


@pytest.mark.parametrize(
    "changes",
    [
        {"actor_initial_std": 0.0},
        {"actor_initial_std": float("nan")},
        {"actor_log_std_min": 3.0},
        {"actor_log_std_max": -6.0},
        {"actor_disagreement_penalty": 0.0},
        {"actor_sampling_seed": -1},
    ],
)
def test_invalid_stochastic_config_rejected(small_config, changes):
    with pytest.raises(ValueError):
        stochastic_config(small_config, **changes).validate()


def test_external_noise_and_incompatible_resume_are_rejected(small_config):
    with pytest.raises(ValueError, match="external action noise"):
        replace(
            small_config,
            exploration_noise={
                "type": "gaussian",
                "std_fraction_of_action_scale": 0.1,
                "clip_to_action_bounds": True,
            },
        ).validate()
    trainer = Trainer(stochastic_config(small_config))
    with pytest.raises(ValueError, match="algorithm_variant"):
        trainer._validate_resume_config({**small_config.to_dict(), "algorithm_variant": "legacy"})
