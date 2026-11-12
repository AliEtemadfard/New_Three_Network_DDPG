"""Shared bounded actor and scalar action-value network building blocks."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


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


class SquashedGaussianActor(Actor):
    """State-dependent Gaussian; forward is deterministic, rsample is pathwise."""

    def __init__(
        self,
        observation_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        hidden_layers: Sequence[int],
        *,
        initial_std: float = 0.1,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ) -> None:
        super().__init__(observation_dim, action_low, action_high, hidden_layers)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        # Keep the baseline mean head's initialization; add a state-dependent std head.
        mean_head = self.network[-1]
        self.log_std_head = nn.Linear(mean_head.in_features, self.action_scale.numel())
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, math.log(initial_std))

    def distribution_parameters(
        self, observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.network[:-1](observations)
        mean = self.network[-1](hidden)
        log_std = self.log_std_head(hidden).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        mean, _ = self.distribution_parameters(observations)
        return mean.tanh() * self.action_scale + self.action_bias

    def rsample(
        self, observations: torch.Tensor, noise: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a differentiable bounded action and its density in action units."""
        mean, log_std = self.distribution_parameters(observations)
        pre_tanh = mean + log_std.exp() * noise
        action = pre_tanh.tanh() * self.action_scale + self.action_bias
        normal_log_prob = -0.5 * (noise.square() + 2 * log_std + math.log(2 * math.pi))
        log_jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
        log_prob = (normal_log_prob - log_jacobian - self.action_scale.log()).sum(dim=-1)
        return action, log_prob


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
