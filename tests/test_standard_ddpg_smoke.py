from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import torch

from three_network_ddpg.standard_ddpg import (
    DDPGConfig,
    DDPGTrainer,
    load_ddpg_run_config,
)


def test_spinning_up_update_schedule_is_reproduced() -> None:
    trainer = DDPGTrainer(DDPGConfig())
    assert trainer._update_plan(999, 1_000, 1_000) == ()
    assert trainer._update_plan(1_000, 1_001, 1_000) == ((True, True, True),) * 50
    assert trainer._update_plan(1_001, 1_002, 1_000) == ()


def test_tiny_standard_ddpg_run_checkpoint_resume_and_figures(tmp_path) -> None:
    config = replace(
        DDPGConfig(),
        experiment_name="ddpg-smoke",
        environment_id="Pendulum-v1",
        training_seed=1,
        evaluation_seeds=(101,),
        evaluation_episodes=1,
        total_environment_steps=8,
        warmup_steps=2,
        update_after=0,
        update_every=1,
        gradient_updates_per_cycle=1,
        batch_size=4,
        replay_capacity=32,
        hidden_layers=(8,),
        evaluation_frequency=4,
        metrics_frequency=2,
        progress_frequency=2,
        checkpoint_frequency=2,
        max_episode_steps=3,
        device="cpu",
        output_root=str(tmp_path / "outputs"),
    )
    result = DDPGTrainer(config).build().train(show_progress=False)

    assert result.summary["status"] == "complete"
    assert {path.name for path in result.figure_paths} == {
        "objective_components.png",
        "network_objectives.png",
        "evaluation_return.png",
        "q_output_comparison.png",
        "q_prime_plus_q.png",
        "q_prime_next_plus_q_next.png",
    }
    checkpoint = result.run_directory / "checkpoints" / "last.pt"
    assert list((result.run_directory / "checkpoints").glob("*.pt")) == [checkpoint]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert set(payload["algorithm"]) == {
        "actor",
        "critic",
        "target_actor",
        "target_critic",
        "actor_optimizer",
        "critic_optimizer",
    }
    assert payload["replay_buffer_saved"] is False

    loaded_config = load_ddpg_run_config(result.run_directory, device="cpu")
    loaded = DDPGTrainer(loaded_config).build()
    info = loaded.load_checkpoint(result.run_directory)
    assert info["environment_step"] == 8
    with result.metrics_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows[-1]["evaluation_return_mean"] != ""
    assert rows[-1]["target_critic_loss"] == ""


def test_standard_ddpg_notebook_executes_tiny_training_cell(tmp_path) -> None:
    notebook_path = Path("notebooks/ddpg_experiment.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {}
    exec(compile("".join(notebook["cells"][1]["source"]), str(notebook_path), "exec"), namespace)
    experiment = namespace["EXPERIMENT"]
    assert isinstance(experiment, dict)
    experiment.update(
        {
            "experiment_name": "ddpg-notebook-smoke",
            "environment_id": "Pendulum-v1",
            "evaluation_seeds": [101],
            "evaluation_episodes": 1,
            "total_environment_steps": 8,
            "warmup_steps": 2,
            "update_after": 0,
            "update_every": 1,
            "gradient_updates_per_cycle": 1,
            "batch_size": 4,
            "replay_capacity": 32,
            "hidden_layers": [8],
            "evaluation_frequency": 4,
            "metrics_frequency": 2,
            "progress_frequency": 2,
            "checkpoint_frequency": 2,
            "max_episode_steps": 3,
            "device": "cpu",
            "output_root": str(tmp_path / "notebook-outputs"),
        }
    )
    namespace["RUN_TRAINING"] = True
    for index in (3, 5):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"{notebook_path}:cell-{index}", "exec"), namespace)

    result = namespace["result"]
    assert result.summary["status"] == "complete"  # type: ignore[union-attr]
