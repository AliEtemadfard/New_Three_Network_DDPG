"""Shared bounded actor and scalar action-value network building blocks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


def _mlp(input_dim: int, hidden_layers: Sequence[int], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_layers:
        layers.extend((nn.Linear(previous, width), nn.ReLU()))
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Maps a flat observation to a bounded continuous action."""

    def __init__(
        self,
        observation_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        hidden_layers: Sequence[int],
    ) -> None:
        super().__init__()
        action_low = np.asarray(action_low, dtype=np.float32).reshape(-1)
        action_high = np.asarray(action_high, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(action_low)) or not np.all(np.isfinite(action_high)):
            raise ValueError("Actor requires finite action bounds")
        self.network = _mlp(observation_dim, hidden_layers, action_low.size)
        self.register_buffer("action_scale", torch.from_numpy((action_high - action_low) / 2.0))
        self.register_buffer("action_bias", torch.from_numpy((action_high + action_low) / 2.0))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        normalized_action = torch.tanh(self.network(observations))
        return normalized_action * self.action_scale + self.action_bias


class Critic(nn.Module):
    """Maps a flat observation-action pair to one scalar Q value."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_layers: Sequence[int]) -> None:
        super().__init__()
        self.network = _mlp(observation_dim + action_dim, hidden_layers, 1)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((observations, actions), dim=-1))


def gradient_norm(parameters: Sequence[torch.nn.Parameter] | object) -> float:
    squared = 0.0
    for parameter in parameters:  # type: ignore[union-attr]
        if parameter.grad is not None:
            squared += float(parameter.grad.detach().square().sum().cpu())
    return squared**0.5
