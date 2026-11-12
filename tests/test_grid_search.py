from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from three_network_ddpg.grid_search import (
    _evaluation_metrics,
    build_explicit_grid_plan,
    read_grid_leaderboard,
    refresh_grid_reports,
    run_grid_search,
)


def test_scores_use_actual_evaluations_instead_of_carried_forward_values(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"evaluation_frequency": 10, "total_environment_steps": 100}), encoding="utf-8"
    )
    metrics = tmp_path / "metrics.csv"
    with metrics.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["environment_step", "evaluation_return_mean"])
        writer.writeheader()
        for step in range(10, 32):
            writer.writerow({"environment_step": step, "evaluation_return_mean": step // 10})
    score = _evaluation_metrics(metrics, last_k=2)
    assert score["score_last_k"] == 2.5
    assert score["final_evaluation_return"] == 3
    assert score["evaluation_auc"] == 2


def test_explicit_grid_plan_rejects_duplicate_and_runner_managed_overrides(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unique combinations"):
        build_explicit_grid_plan(
            search_name="duplicate-curated-grid",
            base_experiment=_base_experiment(tmp_path),
            trial_overrides=[{"actor_update_frequency": 1}] * 2,
            training_seeds=[1],
        )

    with pytest.raises(ValueError, match="runner-managed fields"):
        build_explicit_grid_plan(
            search_name="reserved-curated-grid",
            base_experiment=_base_experiment(tmp_path),
            trial_overrides=[{"training_seed": 2}],
            training_seeds=[1],
        )


def _base_experiment(tmp_path: Path) -> dict[str, object]:
    return {
        "environment_id": "Pendulum-v1",
        "evaluation_seeds": [101],
        "evaluation_episodes": 1,
        "total_environment_steps": 10,
        "warmup_steps": 0,
        "batch_size": 2,
        "replay_capacity": 20,
        "actor_update_frequency": 3,
        "critic_update_frequency": 1,
        "target_critic_update_frequency": 1,
        "metrics_frequency": 1,
        "progress_frequency": 1,
        "evaluation_frequency": 5,
        "checkpoint_frequency": 5,
        "device": "cpu",
        "output_root": str(tmp_path),
    }


def test_reports_rank_only_combinations_with_every_seed_complete(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    for trial in plan.trials:
        if trial.combo_id == "combo-004" and trial.config.training_seed == 2:
            continue
        run_directory = (
            Path(trial.config.output_root) / trial.config.experiment_name / "run-for-test"
        )
        run_directory.mkdir(parents=True)
        score = 100.0 * int(trial.combo_id.split("-")[1]) + trial.config.training_seed
        (run_directory / "summary.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "environment_steps": 10,
                    "runtime_seconds": 1.0,
                    "failure": None,
                }
            ),
            encoding="utf-8",
        )
        with (run_directory / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=("environment_step", "evaluation_return_mean"),
            )
            writer.writeheader()
            writer.writerow({"environment_step": 5, "evaluation_return_mean": score - 10})
            writer.writerow({"environment_step": 10, "evaluation_return_mean": score})

    refresh_grid_reports(plan, last_k_evaluations=2)
    leaderboard = read_grid_leaderboard(plan.search_directory)

    assert leaderboard[0]["combo_id"] == "combo-003"
    assert leaderboard[0]["rank"] == "1"
    incomplete = next(row for row in leaderboard if row["combo_id"] == "combo-004")
    assert incomplete["rank"] == ""
    assert incomplete["status"] == "1/2 complete"


def test_runner_executes_trials_sequentially_and_skips_completed_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = build_explicit_grid_plan(
        search_name="runner-test",
        base_experiment=_base_experiment(tmp_path),
        trial_overrides=[{"actor_learning_rate": 5e-6}, {"actor_learning_rate": 1e-5}],
        training_seeds=[1],
    )
    calls: list[str] = []

    class FakeTrainer:
        def __init__(self, config) -> None:
            self.config = config

        def build(self):
            return self

        def train(self, *, show_progress: bool):
            calls.append(self.config.experiment_name)
            run_directory = Path(self.config.output_root) / self.config.experiment_name / "fake-run"
            run_directory.mkdir(parents=True)
            (run_directory / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "environment_steps": 10,
                        "runtime_seconds": 1.0,
                        "failure": None,
                    }
                ),
                encoding="utf-8",
            )
            with (run_directory / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=("environment_step", "evaluation_return_mean"),
                )
                writer.writeheader()
                writer.writerow({"environment_step": 10, "evaluation_return_mean": 1.0})
            return SimpleNamespace(run_directory=run_directory)

    monkeypatch.setattr("three_network_ddpg.grid_search.Trainer", FakeTrainer)

    first = run_grid_search(plan, show_training_progress=False)
    second = run_grid_search(plan, show_training_progress=False)

    assert calls == ["combo-001_seed-1", "combo-002_seed-1"]
    assert first.complete_trials == 2
    assert first.skipped_trials == 0
    assert second.complete_trials == 2
    assert second.skipped_trials == 2


def test_existing_manifest_rejects_a_changed_grid(tmp_path: Path, monkeypatch) -> None:
    first_plan = build_explicit_grid_plan(
        search_name="immutable-plan",
        base_experiment=_base_experiment(tmp_path),
        trial_overrides=[{"actor_learning_rate": 1e-5}],
        training_seeds=[1],
    )

    class FailingTrainer:
        def __init__(self, config) -> None:
            self.config = config

        def build(self):
            raise RuntimeError("stop after manifest creation")

    monkeypatch.setattr("three_network_ddpg.grid_search.Trainer", FailingTrainer)
    run_grid_search(first_plan, continue_on_error=True, show_training_progress=False)

    changed = dict(_base_experiment(tmp_path))
    changed["total_environment_steps"] = 20
    changed_plan = build_explicit_grid_plan(
        search_name="immutable-plan",
        base_experiment=changed,
        trial_overrides=[{"actor_learning_rate": 1e-5}],
        training_seeds=[1],
    )
    with pytest.raises(ValueError, match="Use a new search_name"):
        run_grid_search(changed_plan, show_training_progress=False)


def _plan(tmp_path):
    return build_explicit_grid_plan(
        search_name="report-test",
        base_experiment=_base_experiment(tmp_path),
        trial_overrides=[{"actor_learning_rate": lr} for lr in (1e-6, 2e-6, 3e-6, 4e-6)],
        training_seeds=[1, 2],
    )
