from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.networks import Critic, SquashedGaussianActor
from three_network_ddpg.replay_buffer import ReplayBatch


@pytest.fixture
def small_config() -> ExperimentConfig:
    return replace(
        ExperimentConfig(),
        environment_id="Pendulum-v1",
        evaluation_seeds=(101,),
        evaluation_episodes=1,
        hidden_layers=(8,),
        batch_size=4,
        replay_capacity=32,
        compact_training_metrics=False,
        save_best_checkpoint=False,
    )


@pytest.fixture
def batch() -> ReplayBatch:
    observations = torch.tensor(
        [[0.2, -0.1], [0.5, 0.3], [-0.4, 0.7], [0.1, 0.9]], dtype=torch.float32
    )
    actions = torch.tensor([[0.1], [-0.3], [0.8], [-0.5]], dtype=torch.float32)
    next_observations = observations + 0.15
    rewards = torch.tensor([[1.0], [-0.5], [0.2], [1.5]], dtype=torch.float32)
    terminated = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
    truncated = torch.tensor([[0.0], [0.0], [1.0], [0.0]])
    return ReplayBatch(
        observations,
        actions,
        rewards,
        next_observations,
        terminated,
        truncated,
        1.0 - terminated,
    )


@pytest.fixture
def algorithm(small_config: ExperimentConfig) -> ThreeNetworkAlgorithm:
    torch.manual_seed(7)
    actor = SquashedGaussianActor(2, np.array([-1.0]), np.array([1.0]), small_config.hidden_layers)
    critic = Critic(2, 1, small_config.hidden_layers)
    torch.manual_seed(11)
    target_critic = Critic(2, 1, small_config.hidden_layers)
    return ThreeNetworkAlgorithm(actor, critic, target_critic, small_config)
