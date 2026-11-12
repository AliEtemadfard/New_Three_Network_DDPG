from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.evaluation import evaluate_policy
from three_network_ddpg.networks import Critic, SquashedGaussianActor
from three_network_ddpg.trainer import Trainer

VARIANT = "symmetric_semi_gradient_policy_entropy_v1"


def config_c(config, **changes):
    return replace(
        config,
        algorithm_variant=VARIANT,
        exploration_noise={
            "type": "gaussian",
            "std_fraction_of_action_scale": 0.0,
            "clip_to_action_bounds": True,
        },
        **changes,
    )


def algorithm_c(config):
    c = config_c(config)
    c.validate()
    return ThreeNetworkAlgorithm(
        SquashedGaussianActor(2, np.array([-2.0]), np.array([2.0]), (8,)),
        Critic(2, 1, (8,)),
        Critic(2, 1, (8,)),
        c,
    )


def test_actor_gradient_matches_min_q_minus_alpha_log_probability(small_config, batch):
    alg = algorithm_c(small_config)
    rng = alg._policy_rngs["training"]
    state = rng.get_state()
    objective = alg._actor_objective(batch)
    actual = torch.autograd.grad(objective.drive, tuple(alg.actor.parameters()))
    rng.set_state(state)
    a, lp = alg.actor.rsample(batch.observations, alg._policy_noise(batch.observations, "training"))
    expected = (
        torch.minimum(
            alg.critic(batch.observations, a), alg.target_critic(batch.observations, a)
        ).flatten()
        - 0.1 * lp
    ).mean()
    torch.testing.assert_close(objective.drive, expected)
    wanted = torch.autograd.grad(expected, tuple(alg.actor.parameters()))
    for a, b in zip(actual, wanted, strict=True):
        torch.testing.assert_close(a, b)
    assert alg.log_alpha.grad is None
    assert all(p.grad is None for q in (alg.critic, alg.target_critic) for p in q.parameters())


def test_soft_cross_targets_keep_masks_and_detach_actor_other_q_and_alpha(small_config, batch):
    alg = algorithm_c(small_config)
    eps = torch.ones_like(batch.actions) * 0.3
    objective = alg._shared_objective(batch, actor_requires_grad=False, policy_noise=eps)
    with torch.no_grad():
        a, lp = alg.actor.rsample(batch.next_observations, eps)
        yc = batch.rewards.flatten() + 0.99 * batch.bootstrap_mask.flatten() * (
            alg.target_critic(batch.next_observations, a).flatten() - 0.1 * lp
        )
        yt = batch.rewards.flatten() + 0.99 * batch.bootstrap_mask.flatten() * (
            alg.critic(batch.next_observations, a).flatten() - 0.1 * lp
        )
    lc, lt = alg._q_losses(batch, objective, batch, objective)
    expected = 0.5 * (
        (yc - objective.q_critic_current).square()
        + (yt - objective.q_target_current).square()
    ).mean()
    torch.testing.assert_close(lc, expected)
    torch.testing.assert_close(lt, expected)
    # Flat vectors: no accidental [batch, batch] broadcasting.
    assert objective.bootstrap_entropy.shape == (4,)
    other = tuple(alg.actor.parameters()) + tuple(alg.target_critic.parameters()) + (alg.log_alpha,)
    assert all(g is None for g in torch.autograd.grad(lc, other, allow_unused=True))
    torch.testing.assert_close(objective.residual_d, yc - objective.q_critic_current)


@pytest.mark.parametrize(("lp_value", "increase"), [(50.0, True), (-50.0, False)])
def test_auto_temperature_direction_and_no_updates_when_actor_skipped(
    small_config, batch, monkeypatch, lp_value, increase
):
    alg = algorithm_c(small_config)
    original = alg.actor.rsample

    def fixed_entropy(s, noise):
        a, lp = original(s, noise)
        return a, torch.full_like(lp, lp_value)

    monkeypatch.setattr(alg.actor, "rsample", fixed_entropy)
    before = alg.entropy_alpha().item()
    alg.update(batch, batch, update_actor=False)
    assert alg.entropy_alpha().item() == before
    alg.update(batch, batch)
    assert (alg.entropy_alpha().item() > before) == increase


def test_diagnostics_fix_alpha_and_noise_while_alpha_changes(small_config, batch):
    alg = algorithm_c(small_config)
    for opt in [alg.actor_optimizer, alg.critic_optimizer, alg.target_critic_optimizer]:
        for g in opt.param_groups:
            g["lr"] = 0.0
    m = alg.update(batch, batch, diagnostic_batch=batch)
    assert m["policy_entropy_alpha"] != m["policy_entropy_alpha_after"]
    assert m["stability_actual_delta"] == 0.0


def test_temperature_checkpoint_roundtrip_restores_next_update(small_config, batch):
    alg = algorithm_c(small_config)
    alg.update(batch, batch)
    state = copy.deepcopy(alg.state_dict())
    restored = algorithm_c(small_config)
    restored.load_state_dict(state)
    assert alg.update(batch, batch) == restored.update(batch, batch)
    state.pop("alpha_optimizer")
    with pytest.raises(ValueError, match="alpha_optimizer"):
        restored.load_state_dict(state)


def test_dual_evaluations_and_best_checkpoint_survive_resume(small_config, tmp_path, monkeypatch):
    c = config_c(
        small_config,
        total_environment_steps=8,
        warmup_steps=2,
        batch_size=4,
        max_episode_steps=3,
        evaluation_frequency=4,
        metrics_frequency=2,
        progress_frequency=8,
        checkpoint_frequency=4,
        save_best_checkpoint=True,
        output_root=str(tmp_path),
        device="cpu",
        stability_diagnostic_frequency=4,
    )
    trainer = Trainer(c).build()
    # A worse final evaluation must not overwrite the best weights/metadata.
    scores = iter([[10.0], [5.0]])
    monkeypatch.setattr(trainer, "evaluate", lambda: next(scores))
    result = trainer.train(show_progress=False)
    assert result.summary["status"] == "complete"
    assert result.summary["best_evaluation_step"] == 4
    assert result.summary["best_evaluation_return_mean"] == 10.0
    assert len(result.summary["final_stochastic_evaluation_returns"]) == 1
    best = torch.load(result.run_directory / "checkpoints/best.pt", weights_only=False)
    assert best["environment_step"] == 4
    assert "log_alpha" in best["algorithm"]
    later = Trainer(replace(c, total_environment_steps=12)).build()
    monkeypatch.setattr(later, "evaluate", lambda: [1.0])
    resumed = later.resume(result.run_directory, show_progress=False)
    assert resumed.summary["best_evaluation_step"] == 4
    assert (
        torch.load(result.run_directory / "checkpoints/best.pt", weights_only=False)[
            "environment_step"
        ]
        == 4
    )
    # Explicit stochastic evaluation is reproducible and cannot consume training RNGs.
    before = {k: v.get_state() for k, v in later.algorithm._policy_rngs.items()}
    x = evaluate_policy(later.algorithm.actor, later.config, stochastic=True, sampling_seed=6001)
    assert x == evaluate_policy(
        later.algorithm.actor, later.config, stochastic=True, sampling_seed=6001
    )
    for k, v in before.items():
        torch.testing.assert_close(v, later.algorithm._policy_rngs[k].get_state())


@pytest.mark.parametrize(
    "change",
    [
        {"policy_entropy_initial_alpha": 0.0},
        {"policy_entropy_learning_rate": float("nan")},
        {"policy_entropy_target": float("inf")},
        {"stochastic_evaluation_seed": -1},
    ],
)
def test_invalid_entropy_config_rejected(small_config, change):
    with pytest.raises(ValueError):
        config_c(small_config, **change).validate()
