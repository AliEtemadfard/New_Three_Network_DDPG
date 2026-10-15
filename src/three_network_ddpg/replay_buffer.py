"""Compact replay storage for (s, a, r, s', a') transitions."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ReplayBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    next_actions: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    bootstrap_mask: torch.Tensor


class ReplayBuffer:
    """Fixed-size NumPy ring buffer with an isolated sampling RNG."""

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        action_dim: int,
        device: torch.device,
        seed: int,
        bootstrap_on_truncation: bool,
    ) -> None:
        self.capacity = capacity
        self.device = device
        self.bootstrap_on_truncation = bootstrap_on_truncation
        self._rng = np.random.default_rng(seed)
        self._position = 0
        self._size = 0
        self.observations = np.empty((capacity, observation_dim), dtype=np.float32)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.next_observations = np.empty((capacity, observation_dim), dtype=np.float32)
        self.next_actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.truncated = np.empty((capacity, 1), dtype=np.float32)

    def __len__(self) -> int:
        return self._size

    def rng_state(self) -> dict[str, Any]:
        """Return only the sampler RNG state, never replay contents."""
        return copy.deepcopy(self._rng.bit_generator.state)

    def load_rng_state(self, state: dict[str, Any]) -> None:
        self._rng.bit_generator.state = copy.deepcopy(state)

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        next_action: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        index = self._position
        self.observations[index] = np.asarray(observation, dtype=np.float32).reshape(-1)
        self.actions[index] = np.asarray(action, dtype=np.float32).reshape(-1)
        self.rewards[index, 0] = reward
        self.next_observations[index] = np.asarray(next_observation, dtype=np.float32).reshape(-1)
        self.next_actions[index] = np.asarray(next_action, dtype=np.float32).reshape(-1)
        self.terminated[index, 0] = terminated
        self.truncated[index, 0] = truncated
        self._position = (index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        if self._size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from {self._size}")
        indices = self._rng.integers(0, self._size, size=batch_size)

        def tensor(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(values[indices], device=self.device)

        terminated = tensor(self.terminated)
        truncated = tensor(self.truncated)
        if self.bootstrap_on_truncation:
            bootstrap_mask = 1.0 - terminated
        else:
            bootstrap_mask = 1.0 - torch.maximum(terminated, truncated)
        return ReplayBatch(
            observations=tensor(self.observations),
            actions=tensor(self.actions),
            rewards=tensor(self.rewards),
            next_observations=tensor(self.next_observations),
            next_actions=tensor(self.next_actions),
            terminated=terminated,
            truncated=truncated,
            bootstrap_mask=bootstrap_mask,
        )
