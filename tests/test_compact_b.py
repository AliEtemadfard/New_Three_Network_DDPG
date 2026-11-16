from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.networks import Critic, SquashedGaussianActor
from three_network_ddpg.trainer import Trainer


def b_config(small_config, **changes):
    return replace(
        small_config,
        algorithm_variant="symmetric_semi_gradient_stochastic_actor_v1",
        exploration_noise={
            "type": "gaussian",
            "std_fraction_of_action_scale": 0.0,
            "clip_to_action_bounds": True,
        },
        **changes,
    )


def make_b(small_config):
    return ThreeNetworkAlgorithm(
        SquashedGaussianActor(2, np.array([-1.0]), np.array([1.0]), (8,)),
        Critic(2, 1, (8,)),
        Critic(2, 1, (8,)),
        b_config(small_config),
    )


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, list | tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("clipping", [None, 0.1])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compact_and_full_b_have_identical_weights_adam_and_rngs(
    small_config, batch, clipping, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    full = make_b(
        replace(
            small_config,
            gradient_clipping=clipping,
            device=device,
        )
    )
    for network in (full.actor, full.critic, full.target_critic):
        network.to(device)
    batch = replace(batch, **{name: value.to(device) for name, value in vars(batch).items()})
    compact = copy.deepcopy(full)
    for step in range(12):
        diagnostic = batch if step % 4 == 0 else None
        full.update(batch, batch, diagnostic_batch=diagnostic)
        compact.update(batch, batch, diagnostic_batch=diagnostic, collect_metrics=False)
        assert_same(full.state_dict(), compact.state_dict())


def test_compact_keeps_required_q_forwards_and_checks_nonfinite(small_config, batch):
    alg = make_b(small_config)
    calls = []
    hooks = [
        q.register_forward_pre_hook(lambda module, args: calls.append(1))
        for q in [alg.critic, alg.target_critic]
    ]
    alg.update(batch, batch)
    assert len(calls) == 10
    calls.clear()
    alg.update(batch, batch, collect_metrics=False)
    assert len(calls) == 10
    for hook in hooks:
        hook.remove()
    before = copy.deepcopy(alg.state_dict())
    bad = replace(batch, rewards=torch.full_like(batch.rewards, float("nan")))
    metrics = alg.update(bad, bad, collect_metrics=False)
    assert math.isnan(metrics["critic_loss"])
    for key in [
        "actor",
        "critic",
        "target_critic",
        "actor_optimizer",
        "critic_optimizer",
        "target_critic_optimizer",
    ]:
        assert_same(before[key], alg.state_dict()[key])


def test_trainer_reporting_optimization_preserves_b_trajectory(small_config, tmp_path, monkeypatch):
    import three_network_ddpg.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "generate_figures", lambda *args: [])
    c = b_config(
        small_config,
        total_environment_steps=12,
        warmup_steps=2,
        batch_size=4,
        max_episode_steps=3,
        evaluation_frequency=6,
        metrics_frequency=4,
        progress_frequency=12,
        checkpoint_frequency=6,
        stability_diagnostic_frequency=6,
        device="cpu",
        output_root=str(tmp_path / "full"),
    )
    full = Trainer(c).build()
    r1 = full.train(show_progress=False)
    fast = Trainer(
        replace(
            c,
            compact_training_metrics=True,
            intermediate_figures=False,
            output_root=str(tmp_path / "compact"),
        )
    ).build()
    r2 = fast.train(show_progress=False)
    assert_same(full.algorithm.state_dict(), fast.algorithm.state_dict())
    assert_same(full.replay_buffer.rng_state(), fast.replay_buffer.rng_state())
    assert_same(full._action_rng.bit_generator.state, fast._action_rng.bit_generator.state)
    assert r1.summary["final_evaluation_returns"] == r2.summary["final_evaluation_returns"]
