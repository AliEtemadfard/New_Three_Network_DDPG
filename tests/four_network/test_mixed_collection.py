from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from four_network_actor_critic import ExperimentConfig, Trainer
from four_network_actor_critic.replay import PersistentReplayBuffer

from .conftest import assert_nested_equal
from .test_single_policy_bootstrap import (
    test_reference_formula_matches_actual_four_optimizer_directions as check_gradients,
)
from .test_single_policy_bootstrap import (
    test_target_actor_perturbation_cannot_change_either_backup as check_backups,
)


@pytest.fixture
def mixed_config(four_config):
    return replace(
        four_config,
        algorithm_variant="four_network_single_policy_bootstrap_min_q_v1",
        q_objective="main_policy_cross_bootstrap_semi_gradient_v1",
        collection_policy="step_mixture_50_50",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"collection_policy": "episode_mixture"},
        {"collection_selection_seed": -1},
        {"collection_selection_seed": True},
        {"collection_selection_seed": 5002},
        {"collection_selection_seed": 6003},
    ],
)
def test_invalid_selector_settings_rejected(mixed_config, changes):
    with pytest.raises(ValueError):
        replace(mixed_config, **changes).validate()


def test_mixture_requires_the_successful_main_policy_backup(four_config):
    with pytest.raises(ValueError, match="main-policy bootstrap"):
        replace(four_config, collection_policy="step_mixture_50_50").validate()


def test_behavior_mode_cannot_change_four_gradient_formulas(
    mixed_config, four_batches, monkeypatch
):
    check_gradients(mixed_config, four_batches)
    check_backups(mixed_config, four_batches, monkeypatch)


def test_identical_batch_updates_and_all_rngs_independent_of_collection_mode(
    mixed_config, four_batches
):
    a = Trainer(mixed_config).build().algorithm
    b = Trainer(replace(mixed_config, collection_policy="actor")).build().algorithm
    for _ in range(3):
        a.update(*four_batches, diagnostic_batch=four_batches[0])
        b.update(*four_batches, diagnostic_batch=four_batches[0])
    assert_nested_equal(a.state_dict(), b.state_dict())


def test_actual_actions_origins_counters_and_resume_selector(mixed_config, tmp_path, monkeypatch):
    import four_network_actor_critic.trainer as module

    monkeypatch.setattr(module, "generate_figures", lambda run: ())
    cfg = replace(mixed_config, output_root=str(tmp_path))
    trainer = Trainer(cfg).build()
    sample = trainer.algorithm.sample_policy_action

    def action(obs, **kwargs):
        if kwargs.get("stream") == "collection":
            return torch.full((len(obs), 1), 0.25 if kwargs["policy"] == "actor" else -0.75)
        return sample(obs, **kwargs)

    monkeypatch.setattr(trainer.algorithm, "sample_policy_action", action)
    result = trainer.train(show_progress=False)
    replay = trainer.replay_buffer
    selector = np.random.default_rng(cfg.collection_selection_seed)
    expected = np.where(selector.random(12) < 0.5, 1, 2).astype(np.int8)
    np.testing.assert_array_equal(replay.collection_sources[:16], np.r_[np.zeros(4), expected])
    np.testing.assert_array_equal(replay.actions[4:16, 0], np.where(expected == 1, 0.25, -0.75))
    assert len(replay) == result.summary["environment_step"] == 16
    assert result.summary["collection_warmup_steps"] == 4
    assert result.summary["collection_actor_steps"] == int(sum(expected == 1))
    assert result.summary["collection_target_actor_steps"] == int(sum(expected == 2))
    assert result.summary["collection_target_actor_fraction"] == float(np.mean(expected == 2))
    assert result.summary["critic_bootstrap_policy"] == "actor"
    assert result.summary["target_critic_bootstrap_policy"] == "actor"
    for name in ("critic", "target_critic", "actor", "target_actor"):
        assert result.summary[f"{name}_updates"] == 12
    with result.metrics_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        step = int(row["environment_step"])
        assert (
            sum(
                int(row[k])
                for k in (
                    "collection_warmup_steps",
                    "collection_actor_steps",
                    "collection_target_actor_steps",
                )
            )
            == step
        )
    payload = torch.load(result.run_directory / "checkpoints/last.pt", weights_only=False)
    pending = "actor" if selector.random() < 0.5 else "target_actor"
    assert payload["pending_collection_source"] == pending
    assert payload["collection_rng"] == selector.bit_generator.state
    continued = Trainer(replace(cfg, total_environment_steps=20)).build()
    continued.resume(result.run_directory, show_progress=False)
    # The prefetched source is executed first after resume, not skipped/redrawn.
    expected_tail = [1 if pending == "actor" else 2]
    expected_tail += list(np.where(selector.random(3) < 0.5, 1, 2))
    np.testing.assert_array_equal(continued.replay_buffer.collection_sources[16:20], expected_tail)
    assert len(continued.replay_buffer) == 20


@pytest.mark.parametrize("filled", [3, 10])
def test_origin_tags_align_after_wraparound_and_legacy_load(filled):
    a = PersistentReplayBuffer(6, 3, 1, torch.device("cpu"), 7, True)
    sources = ("warmup", "actor", "target_actor")
    for i in range(filled):
        a.add(
            np.full(3, i), np.array([i]), i, np.full(3, i + 1), False, False, source=sources[i % 3]
        )
    saved = a.state_dict()
    b = PersistentReplayBuffer(6, 3, 1, torch.device("cpu"), 0, True)
    b.load_state_dict(saved)
    np.testing.assert_array_equal(a.collection_sources[: len(a)], b.collection_sources[: len(b)])
    for slot in range(len(a)):
        i = int(a.rewards[slot, 0])
        assert a.collection_sources[slot] == a.source_codes[sources[i % 3]]
    for _ in range(3):
        left, right = a.sample(2), b.sample(2)
        for name in left.__dataclass_fields__:
            torch.testing.assert_close(getattr(left, name), getattr(right, name), rtol=0, atol=0)
    legacy = copy.deepcopy(saved)
    legacy.pop("collection_sources")
    legacy.pop("collection_source_codes")
    b.load_state_dict(legacy)
    assert (b.collection_sources[: len(b)] == -1).all()
    corrupted = copy.deepcopy(saved)
    corrupted["collection_sources"][0] = 9
    with pytest.raises(ValueError, match="collection_sources"):
        b.load_state_dict(corrupted)


def test_mixture_full_compact_training_matches(mixed_config, tmp_path, monkeypatch):
    import four_network_actor_critic.trainer as module

    monkeypatch.setattr(module, "generate_figures", lambda run: ())
    cfg = replace(mixed_config, output_root=str(tmp_path), stability_diagnostic_frequency=4)
    a, b = Trainer(cfg).build(), Trainer(replace(cfg, compact_training_metrics=False)).build()
    a.train(show_progress=False)
    b.train(show_progress=False)
    assert_nested_equal(a.algorithm.state_dict(), b.algorithm.state_dict())
    assert a.replay_buffer.rng_state() == b.replay_buffer.rng_state()
    np.testing.assert_array_equal(a.replay_buffer.actions[:16], b.replay_buffer.actions[:16])
    np.testing.assert_array_equal(
        a.replay_buffer.collection_sources[:16], b.replay_buffer.collection_sources[:16]
    )
    assert a._collection_rng.bit_generator.state == b._collection_rng.bit_generator.state


def test_resume_cannot_silently_change_behavior_mode(mixed_config, tmp_path, monkeypatch):
    import four_network_actor_critic.trainer as module

    monkeypatch.setattr(module, "generate_figures", lambda run: ())
    cfg = replace(mixed_config, output_root=str(tmp_path))
    for source, destination in (
        (cfg, replace(cfg, collection_policy="actor")),
        (replace(cfg, collection_policy="actor"), cfg),
    ):
        run = Trainer(source).build().train(show_progress=False).run_directory
        loader = Trainer(replace(destination, total_environment_steps=20)).build()
        before = loader.algorithm.state_dict()
        with pytest.raises(ValueError, match="collection_policy"):
            loader.resume(run, show_progress=False)
        assert_nested_equal(before, loader.algorithm.state_dict())
        assert len(loader.replay_buffer) == 0


def test_legacy_main_only_checkpoint_loads_without_new_config_keys(
    mixed_config, tmp_path, monkeypatch
):
    import four_network_actor_critic.trainer as module

    monkeypatch.setattr(module, "generate_figures", lambda run: ())
    cfg = replace(mixed_config, collection_policy="actor", output_root=str(tmp_path))
    run = Trainer(cfg).build().train(show_progress=False).run_directory
    path = run / "checkpoints/last.pt"
    payload = torch.load(path, weights_only=False)
    payload["config"]["device"] = "cuda"
    payload["config"]["resolved_device"] = "cuda"
    for key in ("collection_policy", "collection_selection_seed"):
        payload["config"].pop(key)
    for key in ("collection_rng", "pending_collection_source"):
        payload.pop(key)
    for key in (
        "collection_warmup_steps",
        "collection_actor_steps",
        "collection_target_actor_steps",
    ):
        payload["run_state"].pop(key)
    payload["replay"].pop("collection_sources")
    payload["replay"].pop("collection_source_codes")
    torch.save(payload, path)
    result = (
        Trainer(replace(cfg, total_environment_steps=20)).build().resume(run, show_progress=False)
    )
    assert result.summary["collection_actor_steps"] == 16
    assert result.summary["collection_target_actor_steps"] == 0


def test_fresh_notebook_and_controlled_preset():
    root = Path(__file__).resolve().parents[2]
    cfg = ExperimentConfig.from_mapping(
        json.loads(
            (root / "configs/four_network/halfcheetah_mixed_collection.json").read_text("utf-8")
        )
    )
    control = ExperimentConfig.from_mapping(
        json.loads(
            (root / "configs/four_network/halfcheetah_single_policy_bootstrap.json").read_text(
                "utf-8"
            )
        )
    )
    allowed = {
        "collection_policy",
        "collection_selection_seed",
        "experiment_name",
        "total_environment_steps",
        "output_root",
    }
    left, right = asdict(cfg), asdict(control)
    assert all(v == right[k] for k, v in left.items() if k not in allowed)
    assert cfg.total_environment_steps == 100_000
    assert cfg.collection_policy == "step_mixture_50_50"
    assert cfg.target_critic_bootstrap_policy == "actor"
    assert cfg.experiment_name != control.experiment_name
    nb = json.loads((root / "notebooks/four_network_mixed_collection.ipynb").read_text("utf-8"))
    code = []
    for i, cell in enumerate(nb["cells"]):
        assert not cell.get("outputs")
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"cell-{i}", "exec")
            code.append(source)
    source = "\n".join(code)
    assert "RUN_TRAINING = False" in source
    assert "RUN_TRAINING = True" not in source
    assert ".resume(" not in source
    assert "halfcheetah_mixed_collection.json" in source
