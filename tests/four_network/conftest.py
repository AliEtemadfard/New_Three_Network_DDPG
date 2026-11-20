from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from four_network_actor_critic import ExperimentConfig, Trainer
from three_network_ddpg.replay_buffer import ReplayBatch


@pytest.fixture
def four_config():
    return replace(
        ExperimentConfig(),
        environment_id="Pendulum-v1",
        device="cpu",
        hidden_layers=(8,),
        batch_size=4,
        replay_capacity=32,
        evaluation_episodes=1,
        evaluation_seeds=(101,),
        max_episode_steps=5,
        total_environment_steps=16,
        warmup_steps=4,
        evaluation_frequency=8,
        metrics_frequency=4,
        checkpoint_frequency=8,
        stability_diagnostic_frequency=0,
        actor_saturation_stop_threshold=None,
        # This fixture checks raw optimizer directions independently of clipping.
        gradient_clipping=None,
    )


@pytest.fixture
def four_trainer(four_config):
    return Trainer(four_config).build()


@pytest.fixture
def four_batches():
    def batch(offset):
        s = torch.tensor([[0.2, -0.1, 0.4], [0.5, 0.3, -0.2], [-0.4, 0.7, 0.8], [0.1, 0.9, -0.6]])
        s = s + offset
        terminated = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
        truncated = torch.tensor([[0.0], [0.0], [1.0], [0.0]])
        return ReplayBatch(
            s,
            torch.tensor([[0.1], [-0.3], [0.8], [-0.5]]) + offset,
            torch.tensor([[1.0], [-0.5], [0.2], [1.5]]) + offset,
            s + 0.15,
            terminated,
            truncated,
            1 - terminated,
        )

    return batch(0), batch(0.7)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, tuple | list):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_nested_equal(a, b)
    else:
        assert left == right
