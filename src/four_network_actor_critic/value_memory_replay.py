"""Scalar bootstrap references stored per transition, with no target network."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from three_network_ddpg.replay_buffer import ReplayBatch

from .replay import PersistentReplayBuffer


@dataclass(frozen=True)
class ValueMemoryBatch(ReplayBatch):
    reference_values: torch.Tensor
    reference_steps: torch.Tensor
    indices: np.ndarray
    generations: np.ndarray
    owner: ValueMemoryReplayBuffer

    def validate_memory(self):
        if not np.array_equal(self.owner.generations[self.indices], self.generations):
            raise ValueError("Sampled replay slots were overwritten before their update")
        if not np.array_equal(
            self.owner.reference_steps[self.indices], self.reference_steps.detach().cpu().numpy()
        ):
            raise ValueError("Sampled value-memory references are stale; resample the batch")

    def commit_memory(self, values: torch.Tensor, update_round: int):
        self.validate_memory()
        array = values.detach().cpu().numpy().reshape(-1)
        if array.shape != self.indices.shape or not np.isfinite(array).all():
            raise ValueError("Invalid bootstrap memory proposal")
        unique, first = np.unique(self.indices, return_index=True)
        self.owner.reference_values[unique] = array[first]
        self.owner.reference_steps[unique] = update_round


class ValueMemoryReplayBuffer(PersistentReplayBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_values = np.zeros(self.capacity, dtype=np.float32)
        self.reference_steps = np.zeros(self.capacity, dtype=np.int64)
        self.generations = np.zeros(self.capacity, dtype=np.int64)
        self.insertions = 0

    def add(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
        truncated,
        *,
        source="unknown",
        reference_value=0.0,
        update_round=0,
    ):
        if not np.isfinite(reference_value) or type(update_round) is not int or update_round < 0:
            raise ValueError("Invalid initial value-memory reference")
        index = self._position
        super().add(
            observation, action, reward, next_observation, terminated, truncated, source=source
        )
        self.insertions += 1
        self.generations[index] = self.insertions
        self.reference_values[index] = 0.0 if terminated else reference_value
        self.reference_steps[index] = update_round

    def sample(self, batch_size: int) -> ValueMemoryBatch:
        if len(self) < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from {len(self)}")
        indices = self._rng.integers(0, len(self), size=batch_size)

        def tensor(values):
            return torch.as_tensor(values[indices], device=self.device)

        terminated = tensor(self.terminated)
        return ValueMemoryBatch(
            observations=tensor(self.observations),
            actions=tensor(self.actions),
            rewards=tensor(self.rewards),
            next_observations=tensor(self.next_observations),
            terminated=terminated,
            truncated=tensor(self.truncated),
            bootstrap_mask=1.0 - terminated,
            reference_values=tensor(self.reference_values),
            reference_steps=tensor(self.reference_steps),
            indices=indices.copy(),
            generations=self.generations[indices].copy(),
            owner=self,
        )

    def sample_diagnostic(self, batch_size: int) -> ValueMemoryBatch:
        training_rng = self._rng
        try:
            self._rng = self._diagnostic_rng
            return self.sample(batch_size)
        finally:
            self._rng = training_rng

    def state_dict(self):
        state = super().state_dict()
        state["value_memory"] = dict(
            version=1,
            insertions=self.insertions,
            reference_values=self.reference_values[: len(self)].copy(),
            reference_steps=self.reference_steps[: len(self)].copy(),
            generations=self.generations[: len(self)].copy(),
        )
        return state

    def load_state_dict(self, state):
        memory = state.get("value_memory", {})
        size = state["size"]
        if memory.get("version") != 1:
            raise ValueError("Checkpoint lacks value-memory replay state")
        for name, dtype in (
            ("reference_values", np.float32),
            ("reference_steps", np.int64),
            ("generations", np.int64),
        ):
            array = np.asarray(memory.get(name))
            if array.shape != (size,) or array.dtype != dtype or (not np.isfinite(array).all()):
                raise ValueError(f"Invalid value-memory array: {name}")
        if (
            type(memory.get("insertions")) is not int
            or memory["insertions"] < size
            or np.any(memory["reference_steps"] < 0)
            or np.any(memory["generations"] <= 0)
            or np.any(memory["generations"] > memory["insertions"])
        ):
            raise ValueError("Invalid value-memory generation/round counters")
        super().load_state_dict(state)
        for name in ("reference_values", "reference_steps", "generations"):
            getattr(self, name)[:size] = memory[name]
        self.insertions = memory["insertions"]
