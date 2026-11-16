from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from three_network_ddpg import plotting
from three_network_ddpg.metrics import METRIC_FIELDS, MetricsWriter
from three_network_ddpg.plotting import generate_comparison_figures, generate_figures


def _make_run(
    root: Path,
    name: str,
    environment_id: str,
    returns: tuple[float, float],
    q_values: tuple[tuple[float, float], tuple[float, float]],
) -> Path:
    run = root / name
    run.mkdir()
    (run / "config.json").write_text(
        json.dumps({"environment_id": environment_id}), encoding="utf-8"
    )
    with MetricsWriter(run / "metrics.csv") as writer:
        for index, (evaluation_return, (critic_q, target_q)) in enumerate(
            zip(returns, q_values, strict=True), start=1
        ):
            writer.append(
                {
                    "environment_step": index * 100,
                    "evaluation_return_mean": evaluation_return,
                    "evaluation_return_std": 1.0,
                    "critic_reward_mean": 0.25,
                    "target_reward_mean": 0.35,
                    "critic_q_critic_current_mean": critic_q,
                    "critic_q_target_current_mean": target_q,
                    "critic_q_critic_next_mean": critic_q + 1.0,
                    "critic_q_target_next_mean": target_q + 2.0,
                    "target_q_critic_current_mean": critic_q + 0.1,
                    "target_q_target_current_mean": target_q + 0.1,
                    "target_q_critic_next_mean": critic_q + 1.1,
                    "target_q_target_next_mean": target_q + 2.1,
                    "actor_loss": -0.5,
                    "actor_q_critic_mean": critic_q,
                    "actor_q_target_mean": target_q,
                    "actor_q_average_mean": 0.5 * (critic_q + target_q),
                    "actor_q_gap_abs_mean": abs(critic_q - target_q),
                    "critic_loss": 0.25,
                    "target_critic_loss": 0.3,
                    "critic_d_component": 0.1,
                    "critic_d_prime_component": 0.15,
                    "target_d_component": 0.12,
                    "target_d_prime_component": 0.18,
                    "critic_d_mean": 0.2,
                    "critic_d_prime_mean": -0.1,
                    "target_d_mean": 0.15,
                    "target_d_prime_mean": -0.05,
                    "critic_d_rms": 0.4,
                    "critic_d_prime_rms": 0.5,
                    "target_d_rms": 0.45,
                    "target_d_prime_rms": 0.55,
                    "critic_gradient_norm": 1.0,
                    "target_critic_gradient_norm": 1.2,
                    "actor_gradient_norm": 0.8,
                    "stability_objective_before": 1.0,
                    "stability_objective_after": 0.9,
                    "stability_predicted_sgd_delta": -0.08,
                    "stability_sgd_margin": 0.08,
                    "stability_sgd_condition_satisfied": 1.0,
                    "stability_predicted_adam_delta": -0.09,
                    "stability_actual_delta": -0.1,
                    "status": "running",
                }
            )
    return run


def test_per_run_figures_include_new_objective_q_and_stability_plots(tmp_path: Path) -> None:
    run = _make_run(
        tmp_path,
        "ours-seed-1",
        "TestEnv-v0",
        (1.0, 2.0),
        ((0.5, 0.7), (0.8, 0.75)),
    )

    figures = generate_figures(run / "metrics.csv", run / "figures")

    expected = {
        "symmetric_objective_terms.png",
        "symmetric_residuals.png",
        "critic_batch_q_outputs.png",
        "target_batch_q_outputs.png",
        "actor_minimum_q_objective.png",
        "gradient_norms.png",
        "stability_inequality.png",
        "stability_actual_vs_predicted.png",
        "stability_alignment_and_ratios.png",
        "evaluation_return.png",
    }
    assert {path.name for path in figures} == expected
    assert all(path.stat().st_size > 0 for path in figures)


def test_linear_combination_helper_uses_new_batch_specific_q_fields() -> None:
    rows = [
        {
            "environment_step": "100",
            "critic_reward_mean": "0.5",
            "critic_q_critic_current_mean": "-2.5",
            "critic_q_target_next_mean": "2.0",
        },
        {
            "environment_step": "200",
            "critic_reward_mean": "-1.0",
            "critic_q_critic_current_mean": "3.0",
            "critic_q_target_next_mean": "8.0",
        },
    ]

    steps, residual_means = plotting._linear_combination_series(
        rows,
        (
            ("critic_reward_mean", 1.0),
            ("critic_q_target_next_mean", 1.0),
            ("critic_q_critic_current_mean", -1.0),
        ),
    )

    assert steps == [100.0, 200.0]
    assert residual_means == [5.0, 4.0]


def test_metrics_writer_adds_new_fields_to_an_existing_csv(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    old_fields = tuple(
        field
        for field in METRIC_FIELDS
        if not field.startswith("stability_")
        and field
        not in {
            "critic_reward_mean",
            "target_reward_mean",
            "actor_q_average_mean",
        }
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=old_fields)
        writer.writeheader()
        writer.writerow({"environment_step": 100, "critic_loss": 2.0})

    with MetricsWriter(path, append=True) as writer:
        writer.append({"environment_step": 200, "critic_reward_mean": 1.5, "critic_loss": 3.0})

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
        assert tuple(rows[0]) == METRIC_FIELDS
    assert rows[0]["critic_reward_mean"] == ""
    assert rows[0]["target_reward_mean"] == ""
    assert rows[0]["actor_q_average_mean"] == ""
    assert rows[0]["stability_predicted_sgd_delta"] == ""
    assert rows[1]["critic_reward_mean"] == "1.5"


def test_comparison_aggregates_runs_by_algorithm_label(tmp_path: Path) -> None:
    ours_1 = _make_run(tmp_path, "ours-seed-1", "TestEnv-v0", (1.0, 2.0), ((0.1, 0.2), (0.2, 0.3)))
    ours_2 = _make_run(tmp_path, "ours-seed-2", "TestEnv-v0", (1.5, 2.5), ((0.1, 0.2), (0.2, 0.3)))
    ddpg = _make_run(tmp_path, "ddpg-seed-1", "TestEnv-v0", (0.5, 1.0), ((0.1, 0.2), (0.2, 0.3)))

    figures = generate_comparison_figures(
        {"Three-network DDPG": [ours_1, ours_2], "DDPG": [ddpg]},
        tmp_path / "comparison",
    )

    assert [path.name for path in figures] == ["comparison_evaluation_return_mean.png"]
    assert figures[0].stat().st_size > 0


def test_comparison_rejects_different_environments(tmp_path: Path) -> None:
    first = _make_run(tmp_path, "first", "EnvA-v0", (1.0, 2.0), ((0.1, 0.2), (0.2, 0.3)))
    second = _make_run(tmp_path, "second", "EnvB-v0", (1.0, 2.0), ((0.1, 0.2), (0.2, 0.3)))

    with pytest.raises(ValueError, match="different environments"):
        generate_comparison_figures(
            {"First": [first], "Second": [second]},
            tmp_path / "comparison",
        )
