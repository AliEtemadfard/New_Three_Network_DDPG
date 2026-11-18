from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from four_network_actor_critic import ExperimentConfig, Trainer
from four_network_actor_critic.replay import PersistentReplayBuffer
from four_network_actor_critic.trainer import load_run_config

from .conftest import assert_nested_equal


@pytest.mark.parametrize(
    "changes",
    [
        {"network_initialization_seeds": (1, 2, 3)},
        {"network_initialization_seeds": (1, 2, 3, 3)},
        {"target_actor_learning_rate": 0},
        {"target_actor_learning_rate": float("nan")},
        {"target_actor_update_frequency": 0},
        {"target_actor_sampling_seed": 5002},
        {"target_actor_initial_std": 0},
        {"target_actor_log_std_min": 3},
        {"actor_objective": "next_state"},
        {"algorithm_variant": "symmetric_semi_gradient_stochastic_actor_v1"},
        {"q_objective": "shared_full_residual_v1"},
    ],
)
def test_invalid_or_incompatible_config_rejected(four_config, changes):
    with pytest.raises(ValueError):
        replace(four_config, **changes).validate()


def test_config_roundtrip_has_explicit_four_network_identity(four_config):
    restored = ExperimentConfig.from_mapping(four_config.to_dict())
    assert restored == four_config
    assert len(restored.network_initialization_seeds) == 4
    with pytest.raises(TypeError):
        ExperimentConfig.from_mapping({**four_config.to_dict(), "policy_entropy_alpha": 0.1})


@pytest.mark.parametrize("name", [".", "..", "nested/run"])
def test_experiment_name_stays_one_directory(four_config, name):
    with pytest.raises(ValueError, match="path segment"):
        replace(four_config, experiment_name=name).validate()


def test_four_initializations_are_repeatable_and_policies_are_not_copies(four_config):
    a, b = Trainer(four_config).build().algorithm, Trainer(four_config).build().algorithm
    assert_nested_equal(a.state_dict(), b.state_dict())
    assert not torch.equal(a.actor.network[-1].weight, a.target_actor.network[-1].weight)
    assert not torch.equal(a.critic.network[-1].weight, a.target_critic.network[-1].weight)


def test_training_outputs_schedules_and_explicit_continuation(four_config, tmp_path, monkeypatch):
    config = replace(four_config, output_root=str(tmp_path), target_actor_update_frequency=2)
    trainer = Trainer(config).build()
    collection_policies = []
    sample = trainer.algorithm.sample_policy_action

    def observed_sample(*args, **kwargs):
        if kwargs.get("stream") == "collection":
            collection_policies.append(kwargs.get("policy", "actor"))
        return sample(*args, **kwargs)

    monkeypatch.setattr(trainer.algorithm, "sample_policy_action", observed_sample)
    result = trainer.train(show_progress=False)
    summary = result.summary
    assert summary["status"] == "completed"
    assert summary["environment_step"] == 16
    assert summary["actor_updates"] == summary["critic_updates"] == 12
    assert summary["target_critic_updates"] == 12
    assert summary["target_actor_updates"] == 6
    assert summary["last_evaluation_step"] == 16
    assert summary["collection_policy"] == "actor"
    assert collection_policies and set(collection_policies) == {"actor"}
    assert summary["replay_size"] == 16
    assert len(result.figure_paths) == 7
    assert all(path.stat().st_size > 0 for path in result.figure_paths)
    with result.metrics_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [int(r["environment_step"]) for r in rows] == [0, 4, 8, 12, 16]
    assert all(
        r["target_actor_evaluation_return_mean"] for r in rows if r["evaluation_return_mean"]
    )
    assert (result.run_directory / "checkpoints/best.pt").is_file()
    assert load_run_config(result.run_directory, device="cpu") == config
    with pytest.raises(RuntimeError, match="newly built"):
        trainer.train(show_progress=False)
    payload = torch.load(result.run_directory / "checkpoints/last.pt", weights_only=False)
    assert len(payload["algorithm"]["optimizers"]) == 4
    assert payload["replay"]["size"] == 16
    continued = (
        Trainer(replace(config, total_environment_steps=20))
        .build()
        .resume(result.run_directory, show_progress=False)
    )
    assert continued.summary["environment_step"] == 20
    assert continued.summary["actor_updates"] == 16
    assert continued.summary["target_actor_updates"] == 8
    assert continued.summary["replay_size"] == 20
    assert continued.summary["resume_count"] == 1
    assert not continued.summary["environment_state_saved"]
    with result.metrics_path.open(newline="", encoding="utf-8") as file:
        steps = [int(r["environment_step"]) for r in csv.DictReader(file)]
    assert len(steps) == len(set(steps))
    assert steps[-1] == 20


def test_training_full_and_compact_paths_match(four_config, tmp_path):
    config = replace(four_config, output_root=str(tmp_path), stability_diagnostic_frequency=4)
    a = Trainer(config).build()
    a.train(show_progress=False)
    b = Trainer(replace(config, compact_training_metrics=False)).build()
    b.train(show_progress=False)
    assert_nested_equal(a.algorithm.state_dict(), b.algorithm.state_dict())
    assert a.replay_buffer.rng_state() == b.replay_buffer.rng_state()


@pytest.mark.parametrize("filled", [3, 10])
def test_replay_checkpoint_preserves_ring_and_next_samples(filled):
    a = PersistentReplayBuffer(6, 3, 1, torch.device("cpu"), 7, True)
    for i in range(filled):
        s = np.full(3, i, dtype=np.float32)
        a.add(s, np.array([i], dtype=np.float32), i, s + 1, i % 2 == 0, i % 3 == 0)
    b = PersistentReplayBuffer(6, 3, 1, torch.device("cpu"), 999, True)
    b.load_state_dict(a.state_dict())
    for _ in range(3):
        left, right = a.sample(2), b.sample(2)
        for name in left.__dataclass_fields__:
            torch.testing.assert_close(getattr(left, name), getattr(right, name), rtol=0, atol=0)
    for replay in (a, b):
        replay.add(np.zeros(3), np.zeros(1), 0, np.ones(3), False, True)
    for name in a._fields:
        np.testing.assert_array_equal(getattr(a, name)[: len(a)], getattr(b, name)[: len(b)])


def test_resume_rejects_changed_objective_and_nonlast_checkpoint(four_config, tmp_path):
    config = replace(four_config, output_root=str(tmp_path))
    run = Trainer(config).build().train(show_progress=False).run_directory
    with pytest.raises(ValueError, match="differs"):
        Trainer(replace(config, total_environment_steps=20, gamma=0.9)).build().resume(run)
    with pytest.raises(ValueError, match="last.pt"):
        Trainer(replace(config, total_environment_steps=20)).build().resume(
            run, checkpoint="checkpoints/best.pt"
        )


def test_notebook_is_disabled_and_cells_compile():
    root = Path(__file__).resolve().parents[2]
    nb = json.loads((root / "notebooks/four_network_experiment.ipynb").read_text("utf-8"))
    code = []
    for i, cell in enumerate(nb["cells"]):
        assert not cell.get("outputs")
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"cell-{i}", "exec")
            code.append(source)
    assert "RUN_TRAINING = False" in "\n".join(code)
    assert "RUN_TRAINING = True" not in "\n".join(code)


def test_interrupt_saves_a_resumable_four_network_checkpoint(four_config, tmp_path, monkeypatch):
    import four_network_actor_critic.trainer as module

    make = module.make_environment

    def environment(config):
        env = make(config)
        step = env.step
        count = 0

        def interrupted_step(action):
            nonlocal count
            count += 1
            if count == 7:
                raise KeyboardInterrupt
            return step(action)

        env.step = interrupted_step
        return env

    monkeypatch.setattr(module, "make_environment", environment)
    config = replace(four_config, output_root=str(tmp_path))
    result = Trainer(config).build().train(show_progress=False)
    assert result.summary["status"] == "interrupted"
    assert result.summary["environment_step"] == 6
    assert result.summary["actor_updates"] == result.summary["target_actor_updates"] == 2
    payload = torch.load(result.run_directory / "checkpoints/last.pt", weights_only=False)
    assert payload["replay"]["size"] == 6
    assert payload["run_state"]["environment_step"] == 6
