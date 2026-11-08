from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from three_network_ddpg.algorithm import (
    _cosine,
    actor_objective_values,
    semi_gradient_bellman_loss,
    symmetric_objective_values,
)
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.replay_buffer import ReplayBatch


def test_symmetric_objective_matches_board_equations(batch: ReplayBatch) -> None:
    q_c = torch.tensor([0.2, -0.1, 0.4, 0.7], requires_grad=True)
    q_t = torch.tensor([-0.3, 0.5, 0.1, 0.2], requires_grad=True)
    q_c_next = torch.tensor([0.6, 0.2, -0.2, 0.8], requires_grad=True)
    q_t_next = torch.tensor([0.1, 0.9, 0.3, -0.4], requires_grad=True)
    gamma = 0.93

    values = symmetric_objective_values(
        batch,
        q_c,
        q_t,
        q_c_next,
        q_t_next,
        gamma=gamma,
    )

    reward = batch.rewards.flatten()
    mask = batch.bootstrap_mask.flatten()
    expected_d = reward + mask * gamma * q_t_next - q_c
    expected_d_prime = reward + mask * gamma * q_c_next - q_t
    expected_first = 0.5 * torch.mean(expected_d.square())
    expected_second = 0.5 * torch.mean(expected_d_prime.square())
    torch.testing.assert_close(values.residual_d, expected_d)
    torch.testing.assert_close(values.residual_d_prime, expected_d_prime)
    torch.testing.assert_close(values.d_component, expected_first)
    torch.testing.assert_close(values.d_prime_component, expected_second)
    torch.testing.assert_close(values.total, expected_first + expected_second)


def test_symmetric_objective_has_full_cross_bootstrap_gradients(
    batch: ReplayBatch,
) -> None:
    q_c = torch.tensor([0.2, -0.1, 0.4, 0.7], requires_grad=True)
    q_t = torch.tensor([-0.3, 0.5, 0.1, 0.2], requires_grad=True)
    q_c_next = torch.tensor([0.6, 0.2, -0.2, 0.8], requires_grad=True)
    q_t_next = torch.tensor([0.1, 0.9, 0.3, -0.4], requires_grad=True)
    gamma = 0.93
    values = symmetric_objective_values(
        batch,
        q_c,
        q_t,
        q_c_next,
        q_t_next,
        gamma=gamma,
    )
    gradients = torch.autograd.grad(
        values.total,
        (q_c, q_t, q_c_next, q_t_next),
    )
    count = q_c.numel()
    mask = batch.bootstrap_mask.flatten()
    torch.testing.assert_close(gradients[0], -values.residual_d.detach() / count)
    torch.testing.assert_close(gradients[1], -values.residual_d_prime.detach() / count)
    torch.testing.assert_close(
        gradients[2],
        mask * gamma * values.residual_d_prime.detach() / count,
    )
    torch.testing.assert_close(
        gradients[3],
        mask * gamma * values.residual_d.detach() / count,
    )


def test_actor_objective_is_the_mean_of_both_q_networks() -> None:
    q_c = torch.tensor([1.0, 3.0, -2.0], requires_grad=True)
    q_t = torch.tensor([2.0, -1.0, 4.0], requires_grad=True)
    values = actor_objective_values(q_c, q_t)
    expected = 0.5 * (q_c + q_t).mean()
    torch.testing.assert_close(values.drive, expected)
    torch.testing.assert_close(values.loss, -expected)
    gradients = torch.autograd.grad(values.drive, (q_c, q_t))
    expected_gradient = torch.full_like(q_c, 0.5 / q_c.numel())
    torch.testing.assert_close(gradients[0], expected_gradient)
    torch.testing.assert_close(gradients[1], expected_gradient)


def test_conservative_actor_penalizes_q_disagreement() -> None:
    q_c = torch.tensor([3.0, 1.0], requires_grad=True)
    q_t = torch.tensor([1.0, 1.0], requires_grad=True)
    values = actor_objective_values(q_c, q_t, disagreement_penalty=0.5)
    torch.testing.assert_close(values.mean_q, torch.tensor(1.5))
    torch.testing.assert_close(values.disagreement_penalty, torch.tensor(0.5))
    torch.testing.assert_close(values.drive, torch.tensor(1.0))


def test_semi_gradient_bellman_loss_detaches_bootstrap(batch: ReplayBatch) -> None:
    q_current = torch.tensor([0.2, -0.1, 0.4, 0.7], requires_grad=True)
    q_bootstrap = torch.tensor([0.1, 0.9, 0.3, -0.4], requires_grad=True)
    loss = semi_gradient_bellman_loss(
        batch,
        q_current,
        q_bootstrap,
        gamma=0.93,
    )
    current_gradient, bootstrap_gradient = torch.autograd.grad(
        loss,
        (q_current, q_bootstrap),
        allow_unused=True,
    )
    assert current_gradient is not None
    assert bootstrap_gradient is None


def test_zero_gradient_cosine_is_finite_and_marked_invalid() -> None:
    value, valid = _cosine((torch.zeros(3),), (torch.ones(3),))
    assert value == 0.0
    assert valid == 0.0

    value, valid = _cosine((torch.tensor([1.0, 0.0]),), (torch.tensor([1.0, 0.0]),))
    assert value == pytest.approx(1.0)
    assert valid == 1.0


def test_config_requires_three_distinct_network_initialization_seeds() -> None:
    with pytest.raises(ValueError, match="must differ"):
        ExperimentConfig.from_mapping({"network_initialization_seeds": [7, 7, 9]})
    with pytest.raises(ValueError, match="exactly three"):
        ExperimentConfig.from_mapping({"network_initialization_seeds": [7, 8]})


def test_config_rejects_negative_stability_frequency() -> None:
    with pytest.raises(ValueError, match="stability_diagnostic_frequency"):
        ExperimentConfig.from_mapping({"stability_diagnostic_frequency": -1})


def test_config_validates_conservative_actor_and_saturation_guard() -> None:
    with pytest.raises(ValueError, match="actor_disagreement_penalty"):
        replace(ExperimentConfig(), actor_disagreement_penalty=-0.1).validate()
    with pytest.raises(ValueError, match="actor_saturation_stop_threshold"):
        replace(ExperimentConfig(), actor_saturation_stop_threshold=1.1).validate()


def test_config_identifies_the_new_algorithm_variant() -> None:
    config = ExperimentConfig()
    assert config.algorithm_variant == "symmetric_semi_gradient_conservative_actor_v2"
    with pytest.raises(ValueError, match="algorithm_variant"):
        replace(config, algorithm_variant="legacy").validate()
