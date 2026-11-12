from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from three_network_ddpg.algorithm import (
    ThreeNetworkAlgorithm,
    mean_residual_actor_objective_values,
)
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.replay_buffer import ReplayBatch
from three_network_ddpg.trainer import Trainer

VARIANT = "symmetric_semi_gradient_mean_residual_actor_v1"


@pytest.fixture
def residual_algorithm(algorithm: ThreeNetworkAlgorithm) -> ThreeNetworkAlgorithm:
    algorithm.config = replace(
        algorithm.config, algorithm_variant=VARIANT, actor_disagreement_penalty=0.0
    )
    algorithm.config.validate()
    return algorithm


@pytest.mark.parametrize("gamma", [0.0, 0.93])
def test_signed_residual_objective_has_only_discounted_next_q_gradients(
    batch: ReplayBatch, gamma: float
) -> None:
    values = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True)
        for v in (
            [2.0, -1.0, 4.0, 0.5],
            [-3.0, 2.0, 1.0, 0.3],
            [0.5, -2.0, 3.0, -0.4],
            [-1.0, 0.8, 2.0, 0.1],
        )
    ]
    qc, qt, qc_next, qt_next = values
    result = mean_residual_actor_objective_values(batch, *values, torch.empty(0), gamma=gamma)
    mask = batch.bootstrap_mask.flatten()
    reward = batch.rewards.flatten()
    d = reward + gamma * mask * qt_next - qc
    dp = reward + gamma * mask * qc_next - qt
    torch.testing.assert_close(result.drive, ((d + dp) / 2).mean())
    torch.testing.assert_close(result.loss, -result.drive)
    gradients = torch.autograd.grad(result.drive, values, allow_unused=True)
    assert gradients[0] is None and gradients[1] is None
    expected = (gamma * mask / (2 * len(mask))).to(torch.float64)
    torch.testing.assert_close(gradients[2], expected)
    torch.testing.assert_close(gradients[3], expected)
    # Truncation still bootstraps; a true terminal contributes no Actor gradient.
    assert gradients[2][1] == 0.0
    assert gradients[2][2] == pytest.approx(gamma / (2 * len(mask)))


def test_actual_actor_optimizer_receives_both_next_q_chain_rule_terms(
    residual_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, monkeypatch
) -> None:
    algorithm = residual_algorithm
    actor_params = tuple(algorithm.actor.parameters())
    actions = algorithm.actor(batch.next_observations)
    qc = algorithm.critic(batch.next_observations, actions).flatten()
    qt = algorithm.target_critic(batch.next_observations, actions).flatten()
    discount = algorithm.config.gamma * batch.bootstrap_mask.flatten()
    gc = torch.autograd.grad((0.5 * discount * qc).mean(), actor_params, retain_graph=True)
    gt = torch.autograd.grad((0.5 * discount * qt).mean(), actor_params)
    assert any(torch.count_nonzero(g) for g in gc)
    assert any(torch.count_nonzero(g) for g in gt)
    expected = [-(c + t) for c, t in zip(gc, gt, strict=True)]
    original_step = algorithm.actor_optimizer.step
    captured = []

    def capture_step(*args, **kwargs):
        captured.extend(p.grad.detach().clone() for p in actor_params)
        return original_step(*args, **kwargs)

    monkeypatch.setattr(algorithm.actor_optimizer, "step", capture_step)
    q_before = [
        p.detach().clone()
        for n in (algorithm.critic, algorithm.target_critic)
        for p in n.parameters()
    ]
    actor_before = [p.detach().clone() for p in actor_params]
    metrics = algorithm.update(batch, batch, update_critic=False, update_target_critic=False)
    for actual, wanted in zip(captured, expected, strict=True):
        torch.testing.assert_close(actual, wanted, atol=1e-7, rtol=1e-5)
    # Adam descends -J: its first step has positive alignment with ascent of J.
    assert (
        sum(
            ((p.detach() - old) * -g).sum()
            for p, old, g in zip(actor_params, actor_before, expected, strict=True)
        )
        > 0
    )
    for old, p in zip(
        q_before,
        (p for n in (algorithm.critic, algorithm.target_critic) for p in n.parameters()),
        strict=True,
    ):
        assert torch.equal(old, p)
        assert p.grad is None
    assert metrics["actor_residual_mean"] == pytest.approx(
        (metrics["actor_d_mean"] + metrics["actor_d_prime_mean"]) / 2
    )
    assert metrics["actor_loss"] == -metrics["actor_residual_mean"]
    assert "actor_q_average_mean" not in metrics


def test_replay_reward_and_current_q_offsets_do_not_change_actor_gradient(
    residual_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    algorithm = residual_algorithm
    changed = replace(batch, rewards=batch.rewards + 100, actions=batch.actions + 0.7)
    first = algorithm._actor_objective(batch)
    second = algorithm._actor_objective(changed)
    assert first.drive != second.drive
    params = tuple(algorithm.actor.parameters())
    for a, b in zip(
        torch.autograd.grad(first.drive, params),
        torch.autograd.grad(second.drive, params),
        strict=True,
    ):
        torch.testing.assert_close(a, b)


def test_residual_variant_preserves_q_updates_and_never_samples_entropy(
    residual_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, monkeypatch
) -> None:
    algorithm = residual_algorithm
    baseline = copy.deepcopy(algorithm)
    baseline.config = replace(
        baseline.config,
        algorithm_variant="symmetric_semi_gradient_conservative_actor_v2",
        actor_disagreement_penalty=0.5,
    )

    def forbidden(*args):
        raise AssertionError("Entropy must be disabled for the residual Actor")

    monkeypatch.setattr(algorithm, "_sample_q_entropy_actions", forbidden)
    metrics = algorithm.update(batch, batch, diagnostic_batch=batch)
    baseline.update(batch, batch, diagnostic_batch=batch)
    for name in ("critic", "target_critic"):
        for actual, old_rule in zip(
            getattr(algorithm, name).parameters(), getattr(baseline, name).parameters(), strict=True
        ):
            assert torch.equal(actual, old_rule)
    assert metrics["critic_loss"] == metrics["critic_bellman_component"]
    assert metrics["target_critic_loss"] == metrics["target_bellman_component"]
    assert "critic_q_entropy" not in metrics


def test_residual_variant_rejects_disagreement_entropy_and_old_resume_config(
    residual_algorithm: ThreeNetworkAlgorithm,
) -> None:
    config = residual_algorithm.config
    with pytest.raises(ValueError, match="actor_disagreement_penalty"):
        replace(config, actor_disagreement_penalty=0.5).validate()
    with pytest.raises(ValueError, match="entropy"):
        replace(config, critic_q_entropy_coefficient=0.01).validate()
    with pytest.raises(ValueError, match="algorithm_variant"):
        Trainer(config)._validate_resume_config(ExperimentConfig().to_dict())
