from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.exploration import AdaptiveParameterNoise
from three_network_ddpg.networks import Actor
from three_network_ddpg.trainer import Trainer


def _settings(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "type": "adaptive_parameter",
        "initial_std": 0.01,
        "desired_action_std_fraction": 10.0,
        "adaptation_coefficient": 2.0,
        "minimum_std": 1e-5,
        "maximum_std": 0.5,
        "observation_sample_size": 8,
    }
    values.update(overrides)
    return values


def _hybrid_settings(**overrides: object) -> dict[str, object]:
    values = _settings(
        type="gaussian_then_bounded_adaptive_parameter",
        initial_std=0.002,
        desired_action_std_fraction=0.02,
        maximum_std=0.02,
    )
    values.update(
        {
            "switch_step": 3,
            "gaussian_std_fraction_of_action_scale": 0.1,
            "clip_to_action_bounds": True,
            "resample_attempts": 8,
            "minimum_action_distance_fraction": 0.01,
            "maximum_action_distance_fraction": 0.03,
        }
    )
    values.update(overrides)
    return values


def _scheduled_gaussian_settings(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "type": "scheduled_gaussian",
        "schedule": [
            {"start_step": 0, "std_fraction_of_action_scale": 0.1},
            {"start_step": 3, "std_fraction_of_action_scale": 0.2},
            {"start_step": 5, "std_fraction_of_action_scale": 0.1},
        ],
        "clip_to_action_bounds": True,
    }
    values.update(overrides)
    return values


def test_adaptive_parameter_noise_is_episode_coherent_and_keeps_actor_clean() -> None:
    torch.manual_seed(3)
    actor = Actor(2, np.array([-1.0]), np.array([1.0]), (8,))
    controller = AdaptiveParameterNoise(actor, _settings(), seed=11)
    observation = np.array([0.25, -0.5], dtype=np.float32)
    clean_parameters = [parameter.detach().clone() for parameter in actor.parameters()]

    first = controller.select_action(observation)
    second = controller.select_action(observation)

    np.testing.assert_array_equal(first, second)
    assert np.all(first >= -1.0) and np.all(first <= 1.0)
    assert all(
        torch.equal(before, after)
        for before, after in zip(clean_parameters, actor.parameters(), strict=True)
    )
    with torch.inference_mode():
        clean_action = actor(torch.from_numpy(observation).unsqueeze(0)).squeeze(0).numpy()
    assert not np.array_equal(first, clean_action)

    controller.end_episode()
    assert controller.last_action_distance is not None
    assert controller.parameter_std == pytest.approx(0.02)
    assert controller.active is False


def test_adaptive_parameter_noise_state_round_trip_preserves_next_perturbation() -> None:
    torch.manual_seed(4)
    actor = Actor(2, np.array([-1.0]), np.array([1.0]), (8,))
    first = AdaptiveParameterNoise(actor, _settings(), seed=17)
    observation = np.array([0.1, 0.2], dtype=np.float32)
    first.select_action(observation)
    first.end_episode()
    state = first.state_dict()

    second = AdaptiveParameterNoise(actor, _settings(), seed=999)
    second.load_state_dict(state)

    np.testing.assert_array_equal(
        first.select_action(observation),
        second.select_action(observation),
    )
    assert first.metrics() == second.metrics()


def test_trainer_uses_parameter_noise_only_after_random_warmup(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        warmup_steps=1,
        exploration_noise=_settings(desired_action_std_fraction=0.1),
    )
    trainer = Trainer(config).build()
    assert trainer._parameter_noise is not None
    assert trainer.environment_spec is not None
    observation = np.zeros(trainer.environment_spec.observation_dim, dtype=np.float32)

    trainer._select_action(observation, 0)
    assert trainer._parameter_noise.active is False
    trainer._select_action(observation, 1)
    assert trainer._parameter_noise.active is True


def test_bounded_parameter_noise_resamples_before_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(5)
    actor = Actor(2, np.array([-1.0]), np.array([1.0]), (8,))
    controller = AdaptiveParameterNoise(actor, _hybrid_settings(), seed=19)
    distances = iter([0.2, 0.02])
    monkeypatch.setattr(controller, "_action_distance", lambda _observations: next(distances))

    controller.select_action(np.array([0.2, -0.1], dtype=np.float32))

    assert controller.last_resample_attempts == 2
    assert controller.last_calibration_action_distance == pytest.approx(0.02)


def test_trainer_switches_from_gaussian_to_bounded_parameter_noise(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        total_environment_steps=6,
        warmup_steps=1,
        exploration_noise=_hybrid_settings(),
    )
    trainer = Trainer(config).build()
    assert trainer._parameter_noise is not None
    assert trainer.environment_spec is not None
    observation = np.zeros(trainer.environment_spec.observation_dim, dtype=np.float32)

    trainer._select_action(observation, 0)
    assert trainer._parameter_noise.active is False
    trainer._select_action(observation, 1)
    trainer._select_action(observation, 2)
    assert trainer._parameter_noise.active is False
    assert len(trainer._parameter_noise._calibration_observations) == 2
    trainer._select_action(observation, 3)
    assert trainer._parameter_noise.active is True
    assert trainer._parameter_noise.last_calibration_action_distance is not None


def test_trainer_applies_scheduled_gaussian_boundaries_and_metrics(
    small_config: ExperimentConfig,
) -> None:
    config = replace(
        small_config,
        total_environment_steps=6,
        warmup_steps=1,
        exploration_noise=_scheduled_gaussian_settings(),
    )
    trainer = Trainer(config).build()
    assert trainer.environment_spec is not None
    observation = np.zeros(trainer.environment_spec.observation_dim, dtype=np.float32)

    expected = {1: 0.1, 2: 0.1, 3: 0.2, 4: 0.2, 5: 0.1}
    for collection_index, expected_std in expected.items():
        action = trainer._select_action(observation, collection_index)
        metrics = trainer._exploration_metrics()
        assert metrics["exploration_gaussian_std_fraction"] == pytest.approx(expected_std)
        assert 0.0 <= metrics["exploration_gaussian_action_distance"]
        assert 0.0 <= metrics["exploration_gaussian_clip_fraction"] <= 1.0
        assert np.all(action >= trainer.environment_spec.action_low)
        assert np.all(action <= trainer.environment_spec.action_high)


def test_scheduled_gaussian_matches_constant_gaussian_before_reheat(
    small_config: ExperimentConfig,
) -> None:
    constant = Trainer(
        replace(
            small_config,
            warmup_steps=1,
            exploration_noise={
                "type": "gaussian",
                "std_fraction_of_action_scale": 0.1,
                "clip_to_action_bounds": True,
            },
        )
    ).build()
    scheduled = Trainer(
        replace(
            small_config,
            total_environment_steps=6,
            warmup_steps=1,
            exploration_noise=_scheduled_gaussian_settings(),
        )
    ).build()
    assert constant.environment_spec is not None
    observation = np.zeros(constant.environment_spec.observation_dim, dtype=np.float32)

    for collection_index in (1, 2):
        np.testing.assert_array_equal(
            constant._select_action(observation, collection_index),
            scheduled._select_action(observation, collection_index),
        )


@pytest.mark.parametrize(
    "noise",
    [
        {"type": "unknown"},
        _settings(initial_std=0.0),
        _settings(adaptation_coefficient=1.0),
        _settings(observation_sample_size=0),
        _settings(minimum_std=0.02, initial_std=0.01),
        _hybrid_settings(switch_step=25_000),
        _hybrid_settings(resample_attempts=0),
        _hybrid_settings(minimum_action_distance_fraction=0.03),
        _hybrid_settings(maximum_action_distance_fraction=0.01),
        _scheduled_gaussian_settings(schedule=[]),
        _scheduled_gaussian_settings(
            schedule=[{"start_step": 1, "std_fraction_of_action_scale": 0.1}]
        ),
        _scheduled_gaussian_settings(
            schedule=[
                {"start_step": 0, "std_fraction_of_action_scale": 0.1},
                {"start_step": 3, "std_fraction_of_action_scale": 0.2},
                {"start_step": 3, "std_fraction_of_action_scale": 0.1},
            ]
        ),
        _scheduled_gaussian_settings(
            schedule=[{"start_step": 0, "std_fraction_of_action_scale": -0.1}]
        ),
    ],
)
def test_invalid_exploration_noise_is_rejected(noise: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(ExperimentConfig(), exploration_noise=noise).validate()
