from __future__ import annotations

import numpy as np
import torch

from three_network_ddpg.replay_buffer import ReplayBuffer


def _one_transition_buffer(*, terminated: bool, truncated: bool) -> ReplayBuffer:
    replay = ReplayBuffer(1, 2, 1, torch.device("cpu"), 4, bootstrap_on_truncation=True)
    replay.add(
        np.array([1.0, 2.0]),
        np.array([0.25]),
        3.0,
        np.array([4.0, 5.0]),
        np.array([-0.75]),
        terminated,
        truncated,
    )
    return replay


def test_replay_preserves_next_observation_action_pair() -> None:
    batch = _one_transition_buffer(terminated=False, truncated=False).sample(1)
    torch.testing.assert_close(batch.next_observations, torch.tensor([[4.0, 5.0]]))
    torch.testing.assert_close(batch.next_actions, torch.tensor([[-0.75]]))


def test_termination_blocks_bootstrap() -> None:
    batch = _one_transition_buffer(terminated=True, truncated=False).sample(1)
    assert batch.bootstrap_mask.item() == 0.0


def test_truncation_keeps_bootstrap() -> None:
    batch = _one_transition_buffer(terminated=False, truncated=True).sample(1)
    assert batch.bootstrap_mask.item() == 1.0
