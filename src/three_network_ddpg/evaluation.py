"""Deterministic, side-effect-isolated policy evaluation."""

from __future__ import annotations

import numpy as np
import torch

from .config import ExperimentConfig
from .environments import make_environment
from .networks import Actor


def evaluate_policy(
    actor: Actor,
    config: ExperimentConfig,
    *,
    seeds: tuple[int, ...] | None = None,
) -> list[float]:
    """Return one undiscounted episode return per explicit seed."""
    evaluation_seeds = config.evaluation_seeds if seeds is None else seeds
    was_training = actor.training
    actor.eval()
    returns: list[float] = []
    try:
        with torch.inference_mode():
            for seed in evaluation_seeds:
                env = make_environment(config, evaluation=True)
                try:
                    observation, _ = env.reset(seed=seed)
                    episode_return = 0.0
                    finished = False
                    while not finished:
                        observation_tensor = torch.as_tensor(
                            np.asarray(observation, dtype=np.float32).reshape(1, -1),
                            device=actor.action_scale.device,
                        )
                        action = actor(observation_tensor).squeeze(0).cpu().numpy()
                        observation, reward, terminated, truncated, _ = env.step(action)
                        episode_return += float(reward)
                        finished = bool(terminated or truncated)
                    returns.append(episode_return)
                finally:
                    env.close()
    finally:
        actor.train(was_training)
    return returns


def summarize_returns(returns: list[float]) -> tuple[float, float]:
    values = np.asarray(returns, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=0))
