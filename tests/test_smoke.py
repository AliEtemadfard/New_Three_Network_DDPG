from __future__ import annotations

import csv
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.persistence import load_run_config
from three_network_ddpg.trainer import (
    Trainer,
    _intermediate_figure_steps,
    clone_optimizer_state,
)


def test_intermediate_figures_are_refreshed_at_steps_over_ten() -> None:
    assert _intermediate_figure_steps(1_000) == frozenset(range(100, 1_000, 100))


def _assert_numpy_rng_equal(before: tuple[object, ...], after: tuple[object, ...]) -> None:
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def _assert_nested_equal(before: object, after: object) -> None:
    if isinstance(before, torch.Tensor):
        assert isinstance(after, torch.Tensor)
        assert torch.equal(before, after)
    elif isinstance(before, dict):
        assert isinstance(after, dict)
        assert before.keys() == after.keys()
        for key in before:
            _assert_nested_equal(before[key], after[key])
    elif isinstance(before, list | tuple):
        assert isinstance(after, type(before))
        assert len(before) == len(after)
        for before_item, after_item in zip(before, after, strict=True):
            _assert_nested_equal(before_item, after_item)
    else:
        assert before == after


def test_tiny_training_run_creates_compact_artifacts_and_isolated_evaluation(
    tmp_path, small_config: ExperimentConfig
) -> None:
    config = replace(
        small_config,
        experiment_name="mechanical-smoke",
        total_environment_steps=8,
        warmup_steps=2,
        evaluation_frequency=4,
        metrics_frequency=2,
        progress_frequency=2,
        checkpoint_frequency=2,
        max_episode_steps=3,
        critic_value_coefficient=0.01,
        critic_value_coefficient_schedule="linear_to_zero",
        target_consistency_coefficient=0.1,
        target_consistency_coefficient_schedule="linear_to_floor",
        target_consistency_coefficient_floor=0.02,
        target_consistency_decay_end_step=8,
        lr_ratio_diagnostic_frequency=2,
        exploration_noise={
            "type": "adaptive_parameter",
            "initial_std": 0.01,
            "desired_action_std_fraction": 0.1,
            "adaptation_coefficient": 1.01,
            "minimum_std": 1e-5,
            "maximum_std": 0.5,
            "observation_sample_size": 8,
        },
        output_root=str(tmp_path / "outputs"),
        save_checkpoint=True,
    )
    trainer = Trainer(config).build()
    result = trainer.train(show_progress=False)

    assert result.summary["status"] == "complete"
    assert (result.run_directory / "config.json").is_file()
    assert (result.run_directory / "summary.json").is_file()
    assert (result.run_directory / "metrics.csv").is_file()
    checkpoint = result.run_directory / "checkpoints" / "last.pt"
    assert checkpoint.is_file()
    assert list((result.run_directory / "checkpoints").glob("*.pt")) == [checkpoint]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["environment_step"] == 8
    assert payload["replay_buffer_saved"] is False
    assert payload["parameter_noise_state"] is not None

    preview_config = load_run_config(result.run_directory, device="cpu")
    preview_trainer = Trainer(preview_config).build()
    checkpoint_info = preview_trainer.load_checkpoint(result.run_directory)
    assert checkpoint_info["checkpoint_path"] == checkpoint.resolve()
    assert checkpoint_info["environment_step"] == 8
    assert preview_trainer.algorithm is not None
    assert trainer.algorithm is not None
    assert all(
        torch.equal(saved.detach().cpu(), loaded.detach().cpu())
        for saved, loaded in zip(
            trainer.algorithm.actor.parameters(),
            preview_trainer.algorithm.actor.parameters(),
            strict=True,
        )
    )
    assert {path.name for path in result.figure_paths} == {
        "objective_components.png",
        "network_objectives.png",
        "evaluation_return.png",
        "q_output_comparison.png",
        "q_differences.png",
        "q_temporal_differences.png",
        "exploration_noise.png",
    }
    with result.metrics_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows
    assert rows[-1]["environment_step"] == "8"
    assert rows[-1]["evaluation_return_mean"] != ""
    assert float(rows[-1]["critic_value_coefficient_effective"]) == 0.0
    assert float(rows[-1]["target_consistency_coefficient_effective"]) == 0.02
    assert rows[-1]["lr_stability_lyapunov"] != ""
    assert rows[-1]["lr_stability_actor_term"] != ""
    assert rows[-1]["lr_stability_critic_term"] != ""
    assert rows[-1]["lr_stability_target_term"] != ""
    assert rows[-1]["lr_stability_inequality_value"] != ""
    assert rows[-1]["lr_stability_condition_satisfied"] in {"0.0", "1.0"}
    assert rows[-1]["exploration_parameter_noise_std"] != ""
    assert rows[-1]["exploration_action_distance_target"] == "0.1"

    assert trainer.algorithm is not None
    assert trainer.replay_buffer is not None
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state().clone()
    replay_size = len(trainer.replay_buffer)
    parameters = [parameter.detach().clone() for parameter in trainer.algorithm.actor.parameters()]
    optimizer_state = clone_optimizer_state(trainer.algorithm.actor_optimizer)
    trainer.evaluate(seeds=(909,))
    assert random.getstate() == python_rng
    _assert_numpy_rng_equal(numpy_rng, np.random.get_state())
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert len(trainer.replay_buffer) == replay_size
    assert all(
        torch.equal(before, after.detach())
        for before, after in zip(parameters, trainer.algorithm.actor.parameters(), strict=True)
    )
    _assert_nested_equal(optimizer_state, trainer.algorithm.actor_optimizer.state_dict())


def test_resume_appends_metrics_and_reuses_only_last_checkpoint(
    tmp_path, small_config: ExperimentConfig, capsys
) -> None:
    initial_config = replace(
        small_config,
        experiment_name="resume-smoke",
        total_environment_steps=6,
        warmup_steps=2,
        evaluation_frequency=3,
        metrics_frequency=2,
        progress_frequency=2,
        checkpoint_frequency=2,
        max_episode_steps=3,
        output_root=str(tmp_path / "outputs"),
        save_checkpoint=True,
    )
    first = Trainer(initial_config).build().train(show_progress=True)
    with first.metrics_path.open(newline="", encoding="utf-8") as file:
        initial_rows = list(csv.DictReader(file))

    resumed_config = replace(initial_config, total_environment_steps=10)
    resumed_trainer = Trainer(resumed_config).build()
    resumed = resumed_trainer.resume(show_progress=True)

    assert resumed.run_directory == first.run_directory
    assert resumed.summary["status"] == "complete"
    assert resumed.summary["resume_count"] == 1
    assert resumed.summary["replay_buffer_restored"] is False
    with resumed.metrics_path.open(newline="", encoding="utf-8") as file:
        resumed_rows = list(csv.DictReader(file))
    assert len(resumed_rows) > len(initial_rows)
    assert resumed_rows[-1]["environment_step"] == "10"
    checkpoint_files = list((resumed.run_directory / "checkpoints").glob("*.pt"))
    assert [path.name for path in checkpoint_files] == ["last.pt"]
    payload = torch.load(checkpoint_files[0], map_location="cpu", weights_only=False)
    assert payload["environment_step"] == 10
    assert payload["resume_count"] == 1
    progress = capsys.readouterr().out
    assert "step 10/10" in progress
    assert "ETA" in progress


def test_main_notebook_executes_through_evaluation_with_tiny_config(tmp_path) -> None:
    notebook_path = Path("notebooks/main_experiment.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    config_source = "".join(notebook["cells"][2]["source"])
    namespace: dict[str, object] = {}
    exec(compile(config_source, "main_experiment.ipynb:cell-2", "exec"), namespace)
    experiment = namespace["EXPERIMENT"]
    assert isinstance(experiment, dict)
    experiment.update(
        {
            "experiment_name": "notebook-smoke",
            "environment_id": "Pendulum-v1",
            "evaluation_seeds": [101],
            "total_environment_steps": 8,
            "warmup_steps": 2,
            "batch_size": 4,
            "replay_capacity": 32,
            "hidden_layers": [8],
            "evaluation_frequency": 4,
            "evaluation_episodes": 1,
            "metrics_frequency": 2,
            "progress_frequency": 2,
            "checkpoint_frequency": 2,
            "max_episode_steps": 3,
            "device": "cpu",
            "output_root": str(tmp_path / "notebook-outputs"),
        }
    )
    namespace["RUN_TRAINING"] = True

    for index in (4, 6, 8, 12):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"main_experiment.ipynb:cell-{index}", "exec"), namespace)

    result = namespace["result"]
    assert result.summary["status"] == "complete"  # type: ignore[union-attr]
    package = namespace["three_network_ddpg"]
    assert str(Path(package.__file__).resolve()).startswith(str(Path.cwd().resolve()))  # type: ignore[union-attr]


def test_notebook_relative_paths_resolve_from_project_root(monkeypatch) -> None:
    project_root = Path.cwd().resolve()
    notebook = json.loads(
        (project_root / "notebooks" / "main_experiment.ipynb").read_text(encoding="utf-8")
    )
    config_source = "".join(notebook["cells"][2]["source"])
    monkeypatch.chdir(project_root / "notebooks")

    namespace: dict[str, object] = {}
    exec(compile(config_source, "main_experiment.ipynb:cell-2", "exec"), namespace)

    resolver = namespace["resolve_project_path"]
    assert callable(resolver)
    assert resolver(r"outputs\example-run") == project_root / "outputs" / "example-run"
