"""Replay persistence for explicit four-network continuation."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from three_network_ddpg.replay_buffer import ReplayBatch, ReplayBuffer


class PersistentReplayBuffer(ReplayBuffer):
    """Reuse sampling/mask behavior while saving occupied ring storage and RNG."""

    _fields = ("observations", "actions", "rewards", "next_observations", "terminated", "truncated")
    source_codes = {"unknown": -1, "warmup": 0, "actor": 1, "target_actor": 2}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.collection_sources = np.full(self.capacity, -1, dtype=np.int8)
        self._diagnostic_rng = np.random.default_rng(0)
        self._diagnostic_rng.bit_generator.state = self.rng_state()
        self._diagnostic_rng.bit_generator.advance(2**64)

    def sample_diagnostic(self, batch_size: int) -> ReplayBatch:
        """Use the existing batch/mask logic with a separate, persisted sampler."""
        training_rng = self._rng
        try:
            self._rng = self._diagnostic_rng
            return super().sample(batch_size)
        finally:
            self._rng = training_rng

    def add(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
        truncated,
        *,
        source: str = "unknown",
    ) -> None:
        if source not in self.source_codes:
            raise ValueError(f"Invalid collection source: {source}")
        index = self._position
        super().add(observation, action, reward, next_observation, terminated, truncated)
        self.collection_sources[index] = self.source_codes[source]

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "position": self._position,
            "size": self._size,
            "bootstrap_on_truncation": self.bootstrap_on_truncation,
            "rng": self.rng_state(),
            "diagnostic_rng": copy.deepcopy(self._diagnostic_rng.bit_generator.state),
            "arrays": {name: getattr(self, name)[: self._size].copy() for name in self._fields},
            "collection_sources": self.collection_sources[: self._size].copy(),
            "collection_source_codes": dict(self.source_codes),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        size, position = (state["size"], state["position"])
        if (
            state["capacity"] != self.capacity
            or state["bootstrap_on_truncation"] != self.bootstrap_on_truncation
        ):
            raise ValueError("Replay capacity/mask settings differ from checkpoint")
        if not (0 <= size <= self.capacity and 0 <= position < self.capacity):
            raise ValueError("Invalid replay ring indices")
        if size < self.capacity and position != size:
            raise ValueError("Invalid partially occupied replay ring")
        for name in self._fields:
            array = np.asarray(state["arrays"][name])
            expected = getattr(self, name)[:size]
            if array.shape != expected.shape or array.dtype != expected.dtype:
                raise ValueError(f"Invalid replay array: {name}")
        sources = np.asarray(state.get("collection_sources", np.full(size, -1, dtype=np.int8)))
        if (
            sources.shape != (size,)
            or sources.dtype != np.int8
            or (not np.isin(sources, list(self.source_codes.values())).all())
        ):
            raise ValueError("Invalid replay collection_sources")
        if state.get("collection_source_codes", self.source_codes) != self.source_codes:
            raise ValueError("Incompatible replay source codes")
        for name in self._fields:
            getattr(self, name)[:size] = state["arrays"][name]
        self.collection_sources[:size] = sources
        self._size, self._position = (size, position)
        self.load_rng_state(copy.deepcopy(state["rng"]))
        if "diagnostic_rng" in state:
            self._diagnostic_rng.bit_generator.state = copy.deepcopy(state["diagnostic_rng"])
