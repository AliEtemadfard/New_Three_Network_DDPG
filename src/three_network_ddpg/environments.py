"""Environment creation and continuous-space validation."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from four_network_actor_critic.config import ExperimentConfig


@dataclass(frozen=True)
class EnvironmentSpec:
    observation_dim: int
    action_dim: int
    action_low: np.ndarray
    action_high: np.ndarray


def make_environment(
    config: ExperimentConfig, *, evaluation: bool = False, render_mode: str | None = None
) -> gym.Env:
    kwargs = {}
    if config.max_episode_steps is not None:
        kwargs["max_episode_steps"] = config.max_episode_steps
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    env = gym.make(config.environment_id, **kwargs)
    if not evaluation:
        env.action_space.seed(config.training_seed)
    return env


def inspect_environment(env: gym.Env) -> EnvironmentSpec:
    if not isinstance(env.observation_space, gym.spaces.Box):
        raise TypeError("Only Box observation spaces are supported")
    if not isinstance(env.action_space, gym.spaces.Box):
        raise TypeError("Only continuous Box action spaces are supported")
    if len(env.observation_space.shape) != 1 or len(env.action_space.shape) != 1:
        raise ValueError("The reference networks require flat observations and actions")
    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        raise ValueError("Finite action bounds are required for tanh action scaling")
    return EnvironmentSpec(
        observation_dim=int(np.prod(env.observation_space.shape)),
        action_dim=int(np.prod(env.action_space.shape)),
        action_low=low,
        action_high=high,
    )
