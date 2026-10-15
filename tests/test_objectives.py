from __future__ import annotations

import pytest
import torch

from three_network_ddpg.algorithm import objective_values
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.replay_buffer import ReplayBatch


def test_objective_terms_match_independent_direct_calculation(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    q_c = torch.tensor([0.3, -0.2, 0.7, 0.1], requires_grad=True)
    q_t = torch.tensor([0.4, -0.1, 0.2, 0.8], requires_grad=True)
    q_c_next = torch.tensor([0.2, 0.6, -0.4, 0.5], requires_grad=True)
    q_t_next = torch.tensor([0.1, 0.9, -0.2, 0.3], requires_grad=True)
    q_t_replay = torch.tensor([0.6, 0.7, 0.8, -0.1], requires_grad=True)

    values = objective_values(batch, q_c, q_t, q_c_next, q_t_next, q_t_replay, small_config)
    reward = batch.rewards[:, 0]
    mask = batch.bootstrap_mask[:, 0]
    expected_critic_td = ((reward + small_config.gamma * mask * q_t_replay - q_c) ** 2).sum() / 8
    expected_critic_agreement = (
        small_config.critic_agreement_coefficient * ((q_t - q_c) ** 2).sum() / 8
    )
    expected_target_td = ((reward + small_config.gamma * mask * q_t_replay - q_c) ** 2).sum() / 8
    expected_target_consistency = (
        small_config.target_consistency_coefficient * ((q_t_next - q_c_next) ** 2).sum() / 8
    )
    expected_target_value = small_config.target_value_coefficient * q_t_next.sum() / 4

    torch.testing.assert_close(values.critic_td, expected_critic_td)
    torch.testing.assert_close(values.critic_agreement, expected_critic_agreement)
    torch.testing.assert_close(values.critic_total, expected_critic_td + expected_critic_agreement)
    torch.testing.assert_close(values.target_td, expected_target_td)
    torch.testing.assert_close(values.target_consistency, expected_target_consistency)
    torch.testing.assert_close(values.target_value, expected_target_value)
    torch.testing.assert_close(
        values.target_total,
        expected_target_td + expected_target_consistency + expected_target_value,
    )


def test_all_objective_reductions_are_batch_means(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    zeros = torch.zeros(4)
    ones = torch.ones(4)
    values = objective_values(batch, zeros, zeros, zeros, ones, zeros, small_config)
    expected = 0.5 * torch.mean(batch.rewards.flatten() ** 2)
    torch.testing.assert_close(values.critic_td, expected)
    torch.testing.assert_close(values.target_td, expected)
    assert values.target_consistency.item() == pytest.approx(
        small_config.target_consistency_coefficient / 2
    )
