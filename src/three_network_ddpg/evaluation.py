"""Deterministic, side-effect-isolated policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import ExperimentConfig
from .environments import make_environment
from .networks import Actor, SquashedGaussianActor


@dataclass(frozen=True)
class PolicyPreview:
    """In-memory frames and outcome for one deterministic preview episode."""

    frames: tuple[np.ndarray, ...]
    episode_return: float
    environment_steps: int
    terminated: bool
    truncated: bool
    suggested_fps: int


def evaluate_policy(
    actor: Actor,
    config: ExperimentConfig,
    *,
    seeds: tuple[int, ...] | None = None,
    stochastic: bool = False,
    sampling_seed: int = 6_001,
) -> list[float]:
    """Return one undiscounted episode return per explicit seed."""
    evaluation_seeds = config.evaluation_seeds if seeds is None else seeds
    if stochastic and not isinstance(actor, SquashedGaussianActor):
        raise ValueError("Stochastic evaluation requires a SquashedGaussianActor")
    # Local RNG: evaluation cannot advance training/collection/diagnostic streams.
    generator = torch.Generator(device="cpu").manual_seed(sampling_seed)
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
                        if stochastic:
                            noise = torch.randn(
                                (1, actor.action_scale.numel()),
                                generator=generator,
                                dtype=observation_tensor.dtype,
                            ).to(observation_tensor.device)
                            action = (
                                actor.rsample(observation_tensor, noise)[0].squeeze(0).cpu().numpy()
                            )
                        else:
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


def preview_policy_episode(
    actor: Actor,
    config: ExperimentConfig,
    *,
    seed: int,
    max_steps: int,
    frame_stride: int,
) -> PolicyPreview:
    """Render one deterministic episode to memory without saving a video."""
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive")

    env = make_environment(config, evaluation=True, render_mode="rgb_array")
    was_training = actor.training
    actor.eval()
    frames: list[np.ndarray] = []
    episode_return = 0.0
    terminated = False
    truncated = False
    environment_steps = 0
    try:
        observation, _ = env.reset(seed=seed)
        initial_frame = env.render()
        if initial_frame is None:
            raise RuntimeError("The selected environment did not return an RGB render frame")
        frames.append(np.asarray(initial_frame).copy())
        with torch.inference_mode():
            for environment_steps in range(1, max_steps + 1):
                observation_tensor = torch.as_tensor(
                    np.asarray(observation, dtype=np.float32).reshape(1, -1),
                    device=actor.action_scale.device,
                )
                action = actor(observation_tensor).squeeze(0).cpu().numpy()
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
                finished = bool(terminated or truncated)
                if environment_steps % frame_stride == 0 or finished:
                    frame = env.render()
                    if frame is None:
                        raise RuntimeError(
                            "The selected environment stopped returning RGB render frames"
                        )
                    frames.append(np.asarray(frame).copy())
                if finished:
                    break
    finally:
        env.close()
        actor.train(was_training)

    return PolicyPreview(
        frames=tuple(frames),
        episode_return=episode_return,
        environment_steps=environment_steps,
        terminated=bool(terminated),
        truncated=bool(truncated),
        suggested_fps=int(env.metadata.get("render_fps", 30)),
    )
