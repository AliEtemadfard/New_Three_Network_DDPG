from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from three_network_ddpg.algorithm import (
    effective_critic_value_coefficient,
    effective_target_consistency_coefficient,
    learning_rate_stability_diagnostics,
    objective_values,
)
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.replay_buffer import ReplayBatch


def test_objective_terms_match_independent_direct_calculation(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    config = replace(
        small_config,
        critic_value_coefficient=0.06,
        target_value_coefficient=0.07,
    )
    q_c = torch.tensor([0.3, -0.2, 0.7, 0.1], requires_grad=True)
    q_t = torch.tensor([0.4, -0.1, 0.2, 0.8], requires_grad=True)
    q_c_next = torch.tensor([0.2, 0.6, -0.4, 0.5], requires_grad=True)
    q_t_next = torch.tensor([0.1, 0.9, -0.2, 0.3], requires_grad=True)

    values = objective_values(batch, q_c, q_t, q_c_next, q_t_next, config)
    reward = batch.rewards[:, 0]
    mask = batch.bootstrap_mask[:, 0]
    expected_critic_td = ((reward + small_config.gamma * mask * q_t_next - q_c) ** 2).sum() / 8
    # REMOVED CRITIC AGREEMENT TERM:
    # expected_critic_agreement = (
    #     small_config.critic_agreement_coefficient * ((q_t - q_c) ** 2).sum() / 8
    # )
    expected_critic_value = config.critic_value_coefficient * torch.sqrt(torch.mean(q_c**2))
    expected_target_td = ((reward + small_config.gamma * mask * q_t_next - q_c) ** 2).sum() / 8
    expected_target_consistency = (
        config.target_consistency_coefficient * ((q_t_next - q_c_next) ** 2).sum() / 8
    )
    expected_target_value = config.target_value_coefficient * q_t_next.mean()

    torch.testing.assert_close(values.critic_td, expected_critic_td)
    # REMOVED CRITIC AGREEMENT TERM:
    # torch.testing.assert_close(values.critic_agreement, expected_critic_agreement)
    torch.testing.assert_close(values.critic_value, expected_critic_value)
    torch.testing.assert_close(
        values.critic_total,
        expected_critic_td + expected_critic_value,
    )
    torch.testing.assert_close(values.target_td, expected_target_td)
    torch.testing.assert_close(values.target_consistency, expected_target_consistency)
    torch.testing.assert_close(values.target_value, expected_target_value)
    torch.testing.assert_close(
        values.target_total,
        expected_target_td + expected_target_consistency + expected_target_value,
    )


def test_squared_objective_reductions_are_batch_means(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    config = replace(
        small_config,
        critic_value_coefficient=0.06,
        target_value_coefficient=0.07,
    )
    zeros = torch.zeros(4)
    ones = torch.ones(4)
    values = objective_values(batch, zeros, ones, zeros, ones, config)
    expected = 0.5 * torch.mean(
        (batch.rewards.flatten() + small_config.gamma * batch.bootstrap_mask.flatten() * ones) ** 2
    )
    torch.testing.assert_close(values.critic_td, expected)
    assert values.critic_value.item() == pytest.approx(0.0)
    torch.testing.assert_close(values.target_td, expected)
    assert values.target_consistency.item() == pytest.approx(
        config.target_consistency_coefficient / 2
    )
    assert values.target_value.item() == pytest.approx(config.target_value_coefficient)


def test_objective_gradients_match_direct_semigradients(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    config = replace(
        small_config,
        critic_value_coefficient=0.06,
        target_value_coefficient=0.07,
    )
    q_c = torch.tensor([0.3, -0.2, 0.7, 0.1], requires_grad=True)
    q_t = torch.tensor([0.4, -0.1, 0.2, 0.8], requires_grad=True)
    q_c_next = torch.tensor([0.2, 0.6, -0.4, 0.5], requires_grad=True)
    q_t_next = torch.tensor([0.1, 0.9, -0.2, 0.3], requires_grad=True)
    values = objective_values(batch, q_c, q_t, q_c_next, q_t_next, config)

    critic_gradient = torch.autograd.grad(values.critic_total, q_c, retain_graph=True)[0]
    target_current_gradient, target_next_gradient = torch.autograd.grad(
        values.target_total,
        (q_t, q_t_next),
        allow_unused=True,
    )

    reward = batch.rewards.flatten()
    mask = batch.bootstrap_mask.flatten()
    residual = reward + small_config.gamma * mask * q_t_next.detach() - q_c.detach()
    batch_size = q_c.numel()
    # REMOVED CRITIC AGREEMENT TERM:
    # The previous gradient also subtracted
    # alpha * (q_t.detach() - q_c.detach()) / batch_size.
    expected_critic_gradient = -residual / batch_size
    expected_critic_gradient += (
        config.critic_value_coefficient
        * q_c.detach()
        / (torch.sqrt(torch.tensor(batch_size)) * torch.sqrt(torch.sum(q_c.detach() ** 2)))
    )
    expected_target_next_gradient = (
        small_config.gamma * mask * residual
        + config.target_consistency_coefficient * (q_t_next.detach() - q_c_next.detach())
        + config.target_value_coefficient
    ) / batch_size

    torch.testing.assert_close(critic_gradient, expected_critic_gradient)
    assert target_current_gradient is None
    torch.testing.assert_close(target_next_gradient, expected_target_next_gradient)


def test_beta_component_reaches_only_target_next_values(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    config = replace(small_config, target_value_coefficient=0.08)
    outputs = tuple(torch.zeros(4, requires_grad=True) for _ in range(4))
    values = objective_values(batch, *outputs, config)

    gradients = torch.autograd.grad(values.target_value, outputs, allow_unused=True)

    assert gradients[:3] == (None, None, None)
    torch.testing.assert_close(gradients[3], torch.full((4,), 0.08 / 4))


def test_beta_c_component_is_root_mean_q_squared_with_safe_zero_gradient(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    config = replace(small_config, critic_value_coefficient=0.08)
    q_c = torch.tensor([-2.0, 0.0, 1.0, 3.0], requires_grad=True)
    other_outputs = tuple(torch.zeros(4, requires_grad=True) for _ in range(3))
    values = objective_values(batch, q_c, *other_outputs, config)

    norm = torch.sqrt(torch.sum(q_c.detach() ** 2))
    root_batch_size = torch.sqrt(torch.tensor(q_c.numel()))
    expected = config.critic_value_coefficient * norm / root_batch_size
    gradient = torch.autograd.grad(values.critic_value, q_c)[0]

    torch.testing.assert_close(values.critic_value, expected)
    torch.testing.assert_close(
        gradient,
        config.critic_value_coefficient * q_c.detach() / (root_batch_size * norm),
    )

    zero_q = torch.zeros(4, requires_grad=True)
    zero_values = objective_values(batch, zero_q, *other_outputs, config)
    zero_gradient = torch.autograd.grad(zero_values.critic_value, zero_q)[0]
    torch.testing.assert_close(zero_gradient, torch.zeros_like(zero_q))


def test_removed_critic_agreement_coefficient_is_a_no_op(
    small_config: ExperimentConfig,
    batch: ReplayBatch,
) -> None:
    q_c = torch.tensor([0.3, -0.2, 0.7, 0.1])
    q_t = torch.tensor([0.4, -0.1, 0.2, 0.8])
    q_c_next = torch.tensor([0.2, 0.6, -0.4, 0.5])
    q_t_next = torch.tensor([0.1, 0.9, -0.2, 0.3])
    without_agreement = objective_values(
        batch,
        q_c,
        q_t,
        q_c_next,
        q_t_next,
        replace(small_config, critic_agreement_coefficient=0.0),
    )
    with_legacy_value = objective_values(
        batch,
        q_c,
        q_t,
        q_c_next,
        q_t_next,
        replace(small_config, critic_agreement_coefficient=999.0),
    )

    torch.testing.assert_close(with_legacy_value.critic_total, without_agreement.critic_total)
    assert not hasattr(with_legacy_value, "critic_agreement")


def test_beta_c_component_is_invariant_to_repeated_batch_size(
    small_config: ExperimentConfig, batch: ReplayBatch
) -> None:
    config = replace(small_config, critic_value_coefficient=0.08)
    q_c = torch.tensor([-2.0, 0.0, 1.0, 3.0])
    other_outputs = tuple(torch.zeros(4) for _ in range(3))
    original = objective_values(batch, q_c, *other_outputs, config)

    doubled_batch = ReplayBatch(
        *(
            torch.cat((value, value), dim=0)
            for value in (
                batch.observations,
                batch.actions,
                batch.rewards,
                batch.next_observations,
                batch.terminated,
                batch.truncated,
                batch.bootstrap_mask,
            )
        )
    )
    doubled = objective_values(
        doubled_batch,
        q_c.repeat(2),
        *(output.repeat(2) for output in other_outputs),
        config,
    )

    torch.testing.assert_close(doubled.critic_value, original.critic_value)


def test_adaptive_beta_c_decays_linearly_from_warmup_to_final_step(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        total_environment_steps=100,
        warmup_steps=20,
        critic_value_coefficient=0.08,
        critic_value_coefficient_schedule="linear_to_zero",
    )

    assert effective_critic_value_coefficient(config, 0) == pytest.approx(0.08)
    assert effective_critic_value_coefficient(config, 20) == pytest.approx(0.08)
    assert effective_critic_value_coefficient(config, 60) == pytest.approx(0.04)
    assert effective_critic_value_coefficient(config, 100) == pytest.approx(0.0)
    assert effective_critic_value_coefficient(config, 120) == pytest.approx(0.0)


def test_constant_beta_c_does_not_change_with_environment_step(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        total_environment_steps=500_000,
        critic_value_coefficient=1e-5,
        critic_value_coefficient_schedule="constant",
    )

    for environment_step in (0, 25_000, 250_000, 500_000, 750_000):
        assert effective_critic_value_coefficient(
            config,
            environment_step,
        ) == pytest.approx(1e-5)


def test_adaptive_beta_c_matches_500k_horizon_then_holds_positive_floor(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        total_environment_steps=200,
        warmup_steps=20,
        critic_value_coefficient=0.08,
        critic_value_coefficient_schedule="linear_to_floor",
        critic_value_coefficient_floor=0.01,
        critic_value_decay_end_step=100,
    )

    assert effective_critic_value_coefficient(config, 0) == pytest.approx(0.08)
    assert effective_critic_value_coefficient(config, 20) == pytest.approx(0.08)
    assert effective_critic_value_coefficient(config, 60) == pytest.approx(0.04)
    assert effective_critic_value_coefficient(config, 100) == pytest.approx(0.01)
    assert effective_critic_value_coefficient(config, 150) == pytest.approx(0.01)
    assert effective_critic_value_coefficient(config, 200) == pytest.approx(0.01)


def test_objective_accepts_effective_adaptive_beta_c(
    small_config: ExperimentConfig,
    batch: ReplayBatch,
) -> None:
    config = replace(small_config, critic_value_coefficient=0.08)
    q_c = torch.tensor([-2.0, 0.0, 1.0, 3.0])
    other_outputs = tuple(torch.zeros(4) for _ in range(3))

    values = objective_values(
        batch,
        q_c,
        *other_outputs,
        config,
        critic_value_coefficient=0.02,
    )

    assert values.critic_value.item() == pytest.approx(0.02 * torch.sqrt(torch.mean(q_c**2)).item())


def test_adaptive_target_consistency_interpolates_from_initial_value_to_floor(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        total_environment_steps=100,
        warmup_steps=20,
        target_consistency_coefficient=0.2,
        target_consistency_coefficient_schedule="linear_to_floor",
        target_consistency_coefficient_floor=0.02,
        target_consistency_decay_end_step=100,
    )

    assert effective_target_consistency_coefficient(config, 0) == pytest.approx(0.2)
    assert effective_target_consistency_coefficient(config, 20) == pytest.approx(0.2)
    assert effective_target_consistency_coefficient(config, 60) == pytest.approx(0.11)
    assert effective_target_consistency_coefficient(config, 100) == pytest.approx(0.02)
    assert effective_target_consistency_coefficient(config, 150) == pytest.approx(0.02)


def test_objective_accepts_effective_target_consistency_coefficient(
    small_config: ExperimentConfig,
    batch: ReplayBatch,
) -> None:
    zeros = torch.zeros(4)
    ones = torch.ones(4)
    values = objective_values(
        batch,
        zeros,
        ones,
        zeros,
        ones,
        small_config,
        target_consistency_coefficient=0.02,
    )

    assert values.target_consistency.item() == pytest.approx(0.01)


def test_learning_rate_stability_diagnostic_matches_scalar_board_inequality() -> None:
    critic_parameter = torch.nn.Parameter(torch.tensor(2.0))
    target_parameter = torch.nn.Parameter(torch.tensor(3.0))
    actor_parameter = torch.nn.Parameter(torch.tensor(4.0))
    lyapunov = (
        0.5 * critic_parameter.square() + target_parameter.square() + 1.5 * actor_parameter.square()
    )
    critic_objective = 0.5 * critic_parameter.square()
    target_objective = 0.5 * target_parameter.square()
    actor_drive = 0.5 * actor_parameter.square()

    diagnostic = learning_rate_stability_diagnostics(
        lyapunov=lyapunov,
        critic_objective=critic_objective,
        target_objective=target_objective,
        actor_drive=actor_drive,
        critic_parameters=(critic_parameter,),
        target_parameters=(target_parameter,),
        actor_parameters=(actor_parameter,),
        critic_learning_rate=0.2,
        target_learning_rate=0.2,
        actor_learning_rate=0.1,
    )

    assert diagnostic.critic_term == pytest.approx(4.0)
    assert diagnostic.target_term == pytest.approx(18.0)
    assert diagnostic.descent_term == pytest.approx(22.0)
    assert diagnostic.actor_term == pytest.approx(48.0)
    assert diagnostic.required_shared_alpha == pytest.approx(48.0 / 22.0)
    assert diagnostic.required_shared_alpha_valid is True
    assert diagnostic.critic_alpha == pytest.approx(2.0)
    assert diagnostic.target_alpha == pytest.approx(2.0)
    assert diagnostic.inequality_value == pytest.approx(4.0)
    assert diagnostic.to_metrics()["lr_stability_condition_satisfied"] == 0.0


def test_learning_rate_stability_diagnostic_detects_satisfied_condition() -> None:
    critic_parameter = torch.nn.Parameter(torch.tensor(2.0))
    target_parameter = torch.nn.Parameter(torch.tensor(3.0))
    actor_parameter = torch.nn.Parameter(torch.tensor(4.0))
    diagnostic = learning_rate_stability_diagnostics(
        lyapunov=(
            0.5 * critic_parameter.square()
            + target_parameter.square()
            + 1.5 * actor_parameter.square()
        ),
        critic_objective=0.5 * critic_parameter.square(),
        target_objective=0.5 * target_parameter.square(),
        actor_drive=0.5 * actor_parameter.square(),
        critic_parameters=(critic_parameter,),
        target_parameters=(target_parameter,),
        actor_parameters=(actor_parameter,),
        critic_learning_rate=0.3,
        target_learning_rate=0.3,
        actor_learning_rate=0.1,
    )

    assert diagnostic.inequality_value == pytest.approx(-18.0)
    assert diagnostic.to_metrics()["lr_stability_margin"] == pytest.approx(18.0)
    assert diagnostic.to_metrics()["lr_stability_condition_satisfied"] == 1.0


def test_negative_beta_c_is_rejected() -> None:
    with pytest.raises(ValueError, match="beta_c"):
        ExperimentConfig.from_mapping({"critic_value_coefficient": -0.01})


def test_beta_c_floor_must_not_exceed_initial_value() -> None:
    with pytest.raises(ValueError, match="floor cannot exceed"):
        ExperimentConfig.from_mapping(
            {
                "critic_value_coefficient": 0.01,
                "critic_value_coefficient_schedule": "linear_to_floor",
                "critic_value_coefficient_floor": 0.02,
            }
        )


def test_unknown_beta_c_schedule_is_rejected() -> None:
    with pytest.raises(ValueError, match="critic_value_coefficient_schedule"):
        ExperimentConfig.from_mapping({"critic_value_coefficient_schedule": "cosine"})


def test_target_consistency_floor_must_not_exceed_initial_value() -> None:
    with pytest.raises(ValueError, match="floor cannot exceed"):
        ExperimentConfig.from_mapping(
            {
                "target_consistency_coefficient": 0.1,
                "target_consistency_coefficient_schedule": "linear_to_floor",
                "target_consistency_coefficient_floor": 0.2,
            }
        )


def test_unknown_target_consistency_schedule_is_rejected() -> None:
    with pytest.raises(ValueError, match="target_consistency_coefficient_schedule"):
        ExperimentConfig.from_mapping({"target_consistency_coefficient_schedule": "cosine"})


def test_adaptive_target_consistency_requires_training_after_warmup() -> None:
    with pytest.raises(ValueError, match="warmup_steps < target_consistency_decay_end_step"):
        ExperimentConfig.from_mapping(
            {
                "total_environment_steps": 10,
                "warmup_steps": 10,
                "target_consistency_coefficient_schedule": "linear_to_zero",
            }
        )


def test_adaptive_beta_c_requires_training_after_warmup() -> None:
    with pytest.raises(ValueError, match="warmup_steps < critic_value_decay_end_step"):
        ExperimentConfig.from_mapping(
            {
                "total_environment_steps": 10,
                "warmup_steps": 10,
                "critic_value_coefficient_schedule": "linear_to_zero",
            }
        )


def test_negative_beta_is_rejected() -> None:
    with pytest.raises(ValueError, match="beta"):
        ExperimentConfig.from_mapping({"target_value_coefficient": -0.01})


def test_negative_lr_ratio_diagnostic_frequency_is_rejected() -> None:
    with pytest.raises(ValueError, match="lr_ratio_diagnostic_frequency"):
        ExperimentConfig.from_mapping({"lr_ratio_diagnostic_frequency": -1})
