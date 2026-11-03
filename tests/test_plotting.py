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
                    "reward_mean": 0.25,
                    "q_current_mean": critic_q,
                    "q_target_current_mean": target_q,
                    "q_current_next_mean": critic_q + 1.0,
                    "q_target_next_mean": target_q + 2.0,
                    "actor_loss": -0.5,
                    "critic_loss": 0.25,
                    "critic_td_component": 0.25,
                    "status": "running",
                }
            )
    return run


def test_per_run_figures_include_overlaid_q_outputs(tmp_path: Path) -> None:
    run = _make_run(
        tmp_path,
        "ours-seed-1",
        "TestEnv-v0",
        (1.0, 2.0),
        ((0.5, 0.7), (0.8, 0.75)),
    )

    figures = generate_figures(run / "metrics.csv", run / "figures")

    q_figure = run / "figures" / "q_output_comparison.png"
    assert q_figure in figures
    assert q_figure.stat().st_size > 0
    difference_figure = run / "figures" / "q_differences.png"
    temporal_figure = run / "figures" / "q_temporal_differences.png"
    assert difference_figure in figures
    assert temporal_figure in figures
    assert difference_figure.stat().st_size > 0
    assert temporal_figure.stat().st_size > 0


def test_q_diagnostic_series_match_the_requested_signed_formulas() -> None:
    rows = [
        {
            "environment_step": "100",
            "reward_mean": "0.5",
            "q_current_mean": "-2.5",
            "q_target_current_mean": "1.25",
            "q_current_next_mean": "-1.0",
            "q_target_next_mean": "2.0",
        },
        {
            "environment_step": "200",
            "reward_mean": "-1.0",
            "q_current_mean": "3.0",
            "q_target_current_mean": "4.5",
            "q_current_next_mean": "5.0",
            "q_target_next_mean": "8.0",
        },
    ]

    steps, current_deltas = plotting._linear_combination_series(
        rows,
        (("q_target_current_mean", 1.0), ("q_current_mean", -1.0)),
    )
    _, next_deltas = plotting._linear_combination_series(
        rows,
        (("q_target_next_mean", 1.0), ("q_current_next_mean", -1.0)),
    )
    _, critic_deltas = plotting._linear_combination_series(
        rows,
        (
            ("reward_mean", 1.0),
            ("q_current_next_mean", 1.0),
            ("q_current_mean", -1.0),
        ),
    )
    _, target_deltas = plotting._linear_combination_series(
        rows,
        (
            ("reward_mean", 1.0),
            ("q_target_next_mean", 1.0),
            ("q_target_current_mean", -1.0),
        ),
    )

    assert steps == [100.0, 200.0]
    assert current_deltas == [3.75, 1.5]
    assert next_deltas == [3.0, 3.0]
    assert critic_deltas == [2.0, 1.0]
    assert target_deltas == [1.25, 2.5]


def test_metrics_writer_adds_new_fields_to_an_existing_csv(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    old_fields = tuple(
        field
        for field in METRIC_FIELDS
        if not field.startswith("lr_stability_")
        and field
        not in {
            "reward_mean",
            "target_consistency_coefficient_effective",
            "target_value_component",
        }
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=old_fields)
        writer.writeheader()
        writer.writerow({"environment_step": 100, "q_current_mean": 2.0})

    with MetricsWriter(path, append=True) as writer:
        writer.append({"environment_step": 200, "reward_mean": 1.5, "q_current_mean": 3.0})

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
        assert tuple(rows[0]) == METRIC_FIELDS
    assert rows[0]["reward_mean"] == ""
    assert rows[0]["target_consistency_coefficient_effective"] == ""
    assert rows[0]["target_value_component"] == ""
    assert rows[0]["lr_stability_inequality_value"] == ""
    assert rows[1]["reward_mean"] == "1.5"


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
