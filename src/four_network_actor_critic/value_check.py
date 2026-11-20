"""Read-only frozen-policy Monte Carlo diagnostic for value-memory checkpoints."""

from __future__ import annotations

import numpy as np
import torch

from three_network_ddpg.environments import make_environment

from .value_memory_ddpg import CRITICS, POLICIES


def check_deterministic_values(trainer, *, seeds=(14001, 14002, 14003, 14004)):
    """Own-policy Q versus finite-episode discounted rewards, without collection noise.

    No Q tail is used. A truncated episode leaves an unknown discounted tail,
    whose weight is reported; episode samples are diagnostics, not training labels.
    """
    from .value_memory_ddpg import ValueMemoryDDPG

    algorithm, _ = trainer._require_build()
    if not isinstance(algorithm, ValueMemoryDDPG):
        raise ValueError("Deterministic value calibration requires a value-memory run")
    if not seeds or len(set(seeds)) != len(seeds) or trainer.config.training_seed in seeds:
        raise ValueError("Use unique held-out seeds excluding the training seed")
    result = {}
    with torch.inference_mode():
        for pn, qn in zip(POLICIES, CRITICS, strict=True):
            policy, critic = (getattr(algorithm, pn), getattr(algorithm, qn))
            was_training = policy.training
            episodes = []
            policy.eval()
            try:
                for seed in seeds:
                    env = make_environment(trainer.config, evaluation=True)
                    try:
                        obs, _ = env.reset(seed=seed)
                        steps, raw, discounted, discount = (0, 0.0, 0.0, 1.0)
                        while True:
                            s = torch.as_tensor(
                                np.asarray(obs, dtype=np.float32).reshape(1, -1),
                                device=policy.action_scale.device,
                            )
                            action = policy(s)
                            if steps == 0:
                                predicted = float(critic(s, action).item())
                            obs, reward, terminated, truncated, _ = env.step(
                                action[0].cpu().numpy()
                            )
                            raw += float(reward)
                            discounted += discount * float(reward)
                            discount *= trainer.config.gamma
                            steps += 1
                            if terminated or truncated:
                                break
                        episodes.append(
                            dict(
                                seed=seed,
                                steps=steps,
                                return_sum=raw,
                                discounted_mc=discounted,
                                q=predicted,
                                terminated=bool(terminated),
                                truncated=bool(truncated),
                                omitted_tail_weight=0.0 if terminated else discount,
                            )
                        )
                    finally:
                        env.close()
            finally:
                policy.train(was_training)
            errors = np.array([e["q"] - e["discounted_mc"] for e in episodes])
            result[pn] = dict(
                episodes=episodes,
                q_bias=float(errors.mean()),
                q_sample_rmse=float(np.sqrt((errors**2).mean())),
                return_mean=float(np.mean([e["return_sum"] for e in episodes])),
            )
    return result
