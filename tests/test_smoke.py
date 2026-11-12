from __future__ import annotations

import csv
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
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


@pytest.mark.parametrize("actor_variant", ["conservative", "entropy", "mean_residual"])
def test_tiny_training_run_creates_compact_artifacts_and_isolated_evaluation(
    tmp_path, small_config: ExperimentConfig, actor_variant: str
) -> None:
    entropy_enabled = actor_variant == "entropy"
    residual_actor = actor_variant == "mean_residual"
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
        stability_diagnostic_frequency=4,
        output_root=str(tmp_path / "outputs"),
        save_checkpoint=True,
        **(
            {
                "algorithm_variant": "symmetric_semi_gradient_q_action_entropy_v1",
                "critic_q_entropy_coefficient": 0.01,
                "target_q_entropy_coefficient": 0.01,
                "q_entropy_num_actions": 4,
            }
            if entropy_enabled
            else {
                "algorithm_variant": "symmetric_semi_gradient_mean_residual_actor_v1",
                "actor_disagreement_penalty": 0.0,
            }
            if residual_actor
            else {}
        ),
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
    expected_figures = {
        "symmetric_objective_terms.png",
        "symmetric_residuals.png",
        "critic_batch_q_outputs.png",
        "target_batch_q_outputs.png",
        "actor_mean_q_objective.png",
        "gradient_norms.png",
        "stability_inequality.png",
        "stability_actual_vs_predicted.png",
        "stability_alignment_and_ratios.png",
        "evaluation_return.png",
    }
    if entropy_enabled:
        expected_figures.add("q_action_entropy.png")
    if residual_actor:
        expected_figures.remove("actor_mean_q_objective.png")
        expected_figures.add("actor_mean_residual_objective.png")
    assert {path.name for path in result.figure_paths} == expected_figures
    with result.metrics_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows
    assert rows[-1]["environment_step"] == "8"
    assert rows[-1]["evaluation_return_mean"] != ""
    assert rows[-1]["critic_d_component"] != ""
    assert rows[-1]["critic_d_prime_component"] != ""
    assert rows[-1]["target_d_component"] != ""
    assert rows[-1]["target_d_prime_component"] != ""
    assert rows[-1]["target_critic_loss"] != ""
    if residual_actor:
        assert rows[-1]["actor_q_average_mean"] == ""
        assert rows[-1]["actor_q_critic_next_mean"] != ""
        assert rows[-1]["actor_q_target_next_mean"] != ""
        assert float(rows[-1]["actor_residual_mean"]) == pytest.approx(
            0.5 * (float(rows[-1]["actor_d_mean"]) + float(rows[-1]["actor_d_prime_mean"]))
        )
    else:
        assert rows[-1]["actor_q_average_mean"] != ""
    assert rows[-1]["actor_action_abs_mean"] != ""
    assert rows[-1]["actor_action_saturation_fraction"] != ""
    assert rows[-1]["actor_action_dimension_std_min"] != ""
    assert rows[-1]["stability_predicted_sgd_delta"] != ""
    assert rows[-1]["stability_predicted_adam_delta"] != ""
    assert rows[-1]["stability_actual_delta"] != ""
    assert rows[-1]["stability_sgd_condition_satisfied"] in {"0.0", "1.0"}
    assert rows[-1]["stability_actor_cosine_valid"] in {"0.0", "1.0"}
    row_by_step = {row["environment_step"]: row for row in rows}
    assert row_by_step["6"]["stability_actual_delta"] == ""
    if entropy_enabled:
        assert float(rows[-1]["critic_q_entropy"]) > 0.0
        assert float(rows[-1]["target_q_entropy_component"]) < 0.0
        assert "q_entropy_rng_state" in payload["algorithm"]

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


def test_saturation_guard_stops_cleanly(tmp_path, small_config: ExperimentConfig) -> None:
    config = replace(
        small_config,
        experiment_name="saturation-guard-smoke",
        total_environment_steps=20,
        warmup_steps=2,
        evaluation_frequency=4,
        metrics_frequency=2,
        checkpoint_frequency=2,
        max_episode_steps=3,
        actor_saturation_stop_threshold=0.9,
        actor_saturation_stop_patience=1,
        actor_saturation_stop_minimum_step=1,
        output_root=str(tmp_path / "outputs"),
    )
    trainer = Trainer(config).build()
    assert trainer.algorithm is not None
    with torch.no_grad():
        trainer.algorithm.actor.network[-1].weight.zero_()
        trainer.algorithm.actor.network[-1].bias.fill_(20.0)

    result = trainer.train(show_progress=False)

    assert result.summary["status"] == "actor_saturated"
    assert result.summary["environment_steps"] == 4
    assert "Actor saturation early stop" in result.summary["failure"]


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
