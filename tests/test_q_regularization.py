from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from three_network_ddpg.algorithm import (
    ThreeNetworkAlgorithm,
    actor_objective_values,
    effective_q_regularizer_coefficient,
    rms_q,
)
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.replay_buffer import ReplayBatch
from three_network_ddpg.trainer import Trainer

VARIANT = "symmetric_semi_gradient_conservative_q_rms_v1"


def test_rms_gradient_matches_equation_is_batch_invariant_and_finite_at_zero() -> None:
    q = torch.tensor([3.0, -4.0], dtype=torch.float64, requires_grad=True)
    value = rms_q(q)
    torch.testing.assert_close(value, (q.square().mean()).sqrt())
    torch.testing.assert_close(torch.autograd.grad(value, q)[0], q.detach() / (2 * value.detach()))
    torch.testing.assert_close(rms_q(q.repeat(3)), value)
    zeros = torch.zeros(4, requires_grad=True)
    torch.testing.assert_close(torch.autograd.grad(rms_q(zeros), zeros)[0], torch.zeros(4))
    assert torch.autograd.gradcheck(rms_q, (q,))


@pytest.mark.parametrize(
    ("step", "expected"), [(0, 0.01), (25_000, 0.01), (262_500, 0.005), (500_000, 0), (600_000, 0)]
)
def test_schedule_matches_verified_successful_reference(step: int, expected: float) -> None:
    config = replace(
        ExperimentConfig(evaluation_episodes=5),
        algorithm_variant=VARIANT,
        total_environment_steps=500_000,
        q_regularizer_coefficient=0.01,
        q_regularizer_schedule="linear_to_zero",
        q_regularizer_decay_end_step=500_000,
    )
    config.validate()
    assert effective_q_regularizer_coefficient(config, step) == pytest.approx(expected)


def test_positive_floor_and_explicit_horizon_are_preserved() -> None:
    config = replace(
        ExperimentConfig(evaluation_episodes=5),
        algorithm_variant=VARIANT,
        total_environment_steps=500_000,
        q_regularizer_coefficient=0.01,
        q_regularizer_schedule="linear_to_floor",
        q_regularizer_floor=0.001,
        q_regularizer_decay_end_step=400_000,
    )
    config.validate()
    assert effective_q_regularizer_coefficient(config, 400_000) == pytest.approx(0.001)
    assert effective_q_regularizer_coefficient(config, 500_000) == pytest.approx(0.001)
    longer = replace(config, total_environment_steps=1_000_000)
    assert effective_q_regularizer_coefficient(config, 200_000) == (
        effective_q_regularizer_coefficient(longer, 200_000)
    )


@pytest.mark.parametrize("penalty", [0.0, 0.5])
def test_actor_goals_match_mean_and_minimum_and_keep_qs_fixed(penalty: float) -> None:
    qc = torch.tensor([1.0, 4.0, 2.0], requires_grad=True)
    qt = torch.tensor([3.0, 2.0, 2.0], requires_grad=True)
    objective = actor_objective_values(qc, qt, disagreement_penalty=penalty)
    expected = torch.minimum(qc, qt).mean() if penalty == 0.5 else (0.5 * (qc + qt)).mean()
    torch.testing.assert_close(objective.drive, expected)
    gradients = torch.autograd.grad(objective.drive, (qc, qt), retain_graph=True)
    for actual, wanted in zip(gradients, torch.autograd.grad(expected, (qc, qt)), strict=True):
        torch.testing.assert_close(actual, wanted)


def test_optimizer_q_gradients_include_only_own_rms_and_actor_is_unaffected(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, monkeypatch
) -> None:
    algorithm.config = replace(
        algorithm.config, algorithm_variant=VARIANT, q_regularizer_coefficient=0.3
    )
    manual = copy.deepcopy(algorithm)
    baseline = copy.deepcopy(algorithm)
    baseline.config = replace(baseline.config, q_regularizer_coefficient=0)
    co = manual._shared_objective(batch, actor_requires_grad=False)
    to = manual._shared_objective(batch, actor_requires_grad=False)
    cb, tb = manual._q_losses(batch, co, batch, to)
    expected = {
        "critic": torch.autograd.grad(
            cb + 0.3 * rms_q(co.q_critic_current), tuple(manual.critic.parameters())
        ),
        "target_critic": torch.autograd.grad(
            tb + 0.3 * rms_q(to.q_target_current), tuple(manual.target_critic.parameters())
        ),
    }
    captured = {}
    for name in expected:
        network = getattr(algorithm, name)
        optimizer = getattr(algorithm, name + "_optimizer")
        original = optimizer.step

        def capture(*args, name=name, network=network, original=original, **kwargs):
            captured[name] = [p.grad.detach().clone() for p in network.parameters()]
            return original(*args, **kwargs)

        monkeypatch.setattr(optimizer, "step", capture)
    metrics = algorithm.update(batch, batch, diagnostic_batch=batch)
    baseline.update(batch, batch)
    for name, wanted in expected.items():
        for actual, reference in zip(captured[name], wanted, strict=True):
            torch.testing.assert_close(actual, reference)
    for actual, old in zip(algorithm.actor.parameters(), baseline.actor.parameters(), strict=True):
        assert torch.equal(actual, old)
    for prefix, loss in [("critic", "critic_loss"), ("target", "target_critic_loss")]:
        assert metrics[loss] == pytest.approx(
            metrics[prefix + "_bellman_component"] + metrics[prefix + "_q_regularizer_component"]
        )
    for suffix in ["before", "after"]:
        assert metrics["stability_objective_" + suffix] == pytest.approx(
            metrics["stability_bellman_objective_" + suffix]
            + metrics["stability_q_regularizer_component_" + suffix]
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("q_regularizer_coefficient", -0.1),
        ("q_regularizer_coefficient", float("nan")),
        ("q_regularizer_floor", float("inf")),
        ("q_regularizer_schedule", "unknown"),
        ("q_regularizer_decay_end_step", 1),
        ("q_regularizer_decay_end_step", 2.5),
    ],
)
def test_invalid_rms_settings_are_rejected(field: str, value: object) -> None:
    config = (
        replace(
            ExperimentConfig(evaluation_episodes=5),
            algorithm_variant=VARIANT,
            q_regularizer_coefficient=0.01,
            q_regularizer_schedule="linear_to_zero",
            **{field: value},
        )
        if field not in {"q_regularizer_coefficient", "q_regularizer_schedule"}
        else (
            replace(
                ExperimentConfig(evaluation_episodes=5), algorithm_variant=VARIANT, **{field: value}
            )
        )
    )
    with pytest.raises(ValueError, match="regulariz|decay"):
        config.validate()


def test_old_variant_cannot_silently_enable_rms_and_resume_schedule_is_checked() -> None:
    with pytest.raises(ValueError, match="algorithm_variant"):
        replace(ExperimentConfig(evaluation_episodes=5), q_regularizer_coefficient=0.01).validate()
    config = replace(
        ExperimentConfig(evaluation_episodes=5),
        algorithm_variant=VARIANT,
        q_regularizer_coefficient=0.01,
        q_regularizer_schedule="linear_to_zero",
    )
    with pytest.raises(ValueError, match="total_environment_steps"):
        Trainer(replace(config, total_environment_steps=2_000_000))._validate_resume_config(
            config.to_dict()
        )
    config = replace(config, q_regularizer_decay_end_step=500_000)
    Trainer(replace(config, total_environment_steps=2_000_000))._validate_resume_config(
        config.to_dict()
    )
