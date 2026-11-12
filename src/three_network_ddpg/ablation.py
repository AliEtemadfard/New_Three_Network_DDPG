"""Controlled baseline / Q-entropy / RMS-Q search on the current shared loss."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .grid_search import GridSearchPlan, build_explicit_grid_plan

SHARED_Q_LEARNING_RATES = (2.5e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4)
MODES = ("baseline", "q_entropy", "q_rms")
VARIANTS = {
    "baseline": "symmetric_semi_gradient_stochastic_actor_v1",
    "q_entropy": "shared_full_residual_stochastic_q_entropy_v1",
    "q_rms": "shared_full_residual_stochastic_q_rms_v1",
}


def build_loss_ablation_plan(
    *,
    search_name: str,
    base_experiment: Mapping[str, Any],
    shared_q_learning_rates: Sequence[float] = SHARED_Q_LEARNING_RATES,
    training_seeds: Sequence[int] = (1,),
    q_entropy_coefficient: float = 0.01,
    q_regularizer_coefficient: float = 0.01,
) -> GridSearchPlan:
    """Build exactly three modes times six Q rates, with a fixed Actor LR.

    Entropy matches the prior candidate-action implementation: K=16, tau=1.
    RMS-Q holds beta through warmup then decays to zero at the run horizon.
    Network/policy/replay seeds are paired across modes and rates. Seed 1
    retains the reference streams; additional training seeds get new streams.
    """
    rates = tuple(float(rate) for rate in shared_q_learning_rates)
    if (
        len(rates) != 6
        or len(set(rates)) != 6
        or any(not math.isfinite(rate) or rate <= 0 for rate in rates)
    ):
        raise ValueError("Provide exactly six unique, finite, positive Q learning rates")
    for name, coefficient in (
        ("q_entropy_coefficient", q_entropy_coefficient),
        ("q_regularizer_coefficient", q_regularizer_coefficient),
    ):
        if not math.isfinite(coefficient) or coefficient <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not training_seeds or any(type(seed) is not int or seed < 0 for seed in training_seeds):
        raise ValueError("training_seeds must contain non-negative integers")
    base = dict(base_experiment)
    base.update(
        q_objective="shared_full_residual_v1",
        actor_disagreement_penalty=0.5,
        exploration_noise={
            "type": "gaussian",
            "std_fraction_of_action_scale": 0.0,
            "clip_to_action_bounds": True,
        },
        q_entropy_temperature=1.0,
        q_entropy_num_actions=16,
    )
    overrides = []
    horizon = int(base["total_environment_steps"])
    for mode in MODES:
        for rate in rates:
            overrides.append(
                {
                    "algorithm_variant": VARIANTS[mode],
                    "critic_learning_rate": rate,
                    "target_critic_learning_rate": rate,
                    "critic_q_entropy_coefficient": q_entropy_coefficient
                    if mode == "q_entropy"
                    else 0,
                    "target_q_entropy_coefficient": q_entropy_coefficient
                    if mode == "q_entropy"
                    else 0,
                    "q_regularizer_coefficient": q_regularizer_coefficient
                    if mode == "q_rms"
                    else 0,
                    "q_regularizer_schedule": "linear_to_zero" if mode == "q_rms" else "constant",
                    "q_regularizer_floor": 0.0,
                    "q_regularizer_decay_end_step": horizon if mode == "q_rms" else None,
                }
            )
    plan = build_explicit_grid_plan(
        search_name=search_name,
        base_experiment=base,
        trial_overrides=overrides,
        training_seeds=training_seeds,
    )
    trials = []
    for trial in plan.trials:
        config = trial.config
        offset = 0 if config.training_seed == 1 else 10_000 * (config.training_seed + 1)
        config = replace(
            config,
            network_initialization_seeds=tuple(
                s + offset for s in config.network_initialization_seeds
            ),
            actor_sampling_seed=config.actor_sampling_seed + offset,
            q_entropy_seed=config.q_entropy_seed + offset,
        )
        config.validate()
        trials.append(replace(trial, config=config))
    return replace(plan, trials=tuple(trials))
