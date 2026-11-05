"""Publication-readable plots regenerated directly from metrics.csv."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean, pstdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .metrics import read_metrics


def _series(rows: list[dict[str, str]], field: str) -> tuple[list[float], list[float]]:
    steps: list[float] = []
    values: list[float] = []
    for row in rows:
        raw = row.get(field, "")
        if raw == "":
            continue
        value = float(raw)
        if math.isfinite(value):
            steps.append(float(row["environment_step"]))
            values.append(value)
    return steps, values


def _finish(figure: plt.Figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def _paired_series(
    rows: list[dict[str, str]], first_field: str, second_field: str
) -> tuple[list[float], list[float], list[float]]:
    steps: list[float] = []
    first_values: list[float] = []
    second_values: list[float] = []
    for row in rows:
        first_raw = row.get(first_field, "")
        second_raw = row.get(second_field, "")
        if first_raw == "" or second_raw == "":
            continue
        first = float(first_raw)
        second = float(second_raw)
        if math.isfinite(first) and math.isfinite(second):
            steps.append(float(row["environment_step"]))
            first_values.append(first)
            second_values.append(second)
    return steps, first_values, second_values


def _linear_combination_series(
    rows: list[dict[str, str]], terms: tuple[tuple[str, float], ...]
) -> tuple[list[float], list[float]]:
    """Return an exact linear combination of scalar minibatch means per row."""
    steps: list[float] = []
    values: list[float] = []
    for row in rows:
        raw_values = [row.get(field, "") for field, _ in terms]
        if any(raw == "" for raw in raw_values):
            continue
        numeric_values = [float(raw) for raw in raw_values]
        if all(math.isfinite(value) for value in numeric_values):
            steps.append(float(row["environment_step"]))
            values.append(
                sum(
                    coefficient * value
                    for (_, coefficient), value in zip(terms, numeric_values, strict=True)
                )
            )
    return steps, values


def _metrics_path(run: str | Path) -> Path:
    path = Path(run).expanduser()
    return path / "metrics.csv" if path.is_dir() else path


def _environment_id(run: str | Path) -> str | None:
    path = Path(run).expanduser()
    config_path = path / "config.json" if path.is_dir() else path.parent / "config.json"
    if not config_path.is_file():
        return None
    with config_path.open(encoding="utf-8") as file:
        value = json.load(file).get("environment_id")
    return str(value) if value is not None else None


def _comparison_axis_labels(metric: str) -> tuple[str, str]:
    if metric == "evaluation_return_mean":
        return "Undiscounted episode return", "Deterministic evaluation return comparison"
    title = metric.replace("_", " ").title()
    return title, f"{title} comparison"


def generate_figures(metrics_csv: str | Path, figures_directory: str | Path) -> list[Path]:
    """Create all required figures without rerunning training."""
    rows = read_metrics(metrics_csv)
    if not rows:
        raise ValueError("metrics.csv contains no data rows")
    figures_directory = Path(figures_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)
    for obsolete_name in ("q_prime_plus_q.png", "q_prime_next_plus_q_next.png"):
        (figures_directory / obsolete_name).unlink(missing_ok=True)
    created: list[Path] = []

    component_candidates = (
        ("critic_td_component", "Critic: TD component"),
        # REMOVED CRITIC AGREEMENT TERM:
        # ("critic_agreement_component", "Critic: agreement component"),
        ("critic_value_component", "Critic: beta_c RMS-Q component"),
        ("target_td_component", "Target critic: TD component"),
        ("target_consistency_component", "Target critic: consistency component"),
        ("target_value_component", "Target critic: beta value component"),
    )
    component_fields = [
        (field, title) for field, title in component_candidates if _series(rows, field)[1]
    ]
    if not component_fields:
        raise ValueError("No objective-component metrics are present")
    figure, axes = plt.subplots(
        len(component_fields),
        1,
        figsize=(9, max(4, 3 * len(component_fields))),
        sharex=True,
        squeeze=False,
    )
    for axis, (field, title) in zip(axes.flat, component_fields, strict=True):
        steps, values = _series(rows, field)
        axis.plot(steps, values, label=field.replace("_", " "))
        axis.set_ylabel("Raw mean-reduced value")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
    axes.flat[-1].set_xlabel("Environment step")
    figure.suptitle("Objective components (independent raw scales)")
    created.append(_finish(figure, figures_directory / "objective_components.png"))

    objective_candidates = (
        ("actor_loss", "Actor objective"),
        ("critic_loss", "Critic loss"),
        ("target_critic_loss", "Target critic loss"),
    )
    objective_fields = [
        (field, title) for field, title in objective_candidates if _series(rows, field)[1]
    ]
    if not objective_fields:
        raise ValueError("No network-objective metrics are present")
    figure, axes = plt.subplots(
        len(objective_fields),
        1,
        figsize=(9, max(4, 3 * len(objective_fields))),
        sharex=True,
        squeeze=False,
    )
    for axis, (field, title) in zip(axes.flat, objective_fields, strict=True):
        steps, values = _series(rows, field)
        axis.plot(steps, values, label=field.replace("_", " "))
        axis.set_ylabel("Mean-reduced value")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes.flat[-1].set_xlabel("Environment step")
    figure.suptitle("Network objectives (independent raw scales)")
    created.append(_finish(figure, figures_directory / "network_objectives.png"))

    figure, axis = plt.subplots(figsize=(9, 5))
    steps, means = _series(rows, "evaluation_return_mean")
    _, standard_deviations = _series(rows, "evaluation_return_std")
    axis.plot(steps, means, marker="o", label="mean deterministic return")
    if len(standard_deviations) == len(means):
        lower = [mean - std for mean, std in zip(means, standard_deviations, strict=True)]
        upper = [mean + std for mean, std in zip(means, standard_deviations, strict=True)]
        axis.fill_between(steps, lower, upper, alpha=0.2, label="±1 population std")
    axis.set_xlabel("Environment step")
    axis.set_ylabel("Undiscounted episode return")
    axis.set_title("Deterministic evaluation return (not a convergence claim)")
    axis.grid(alpha=0.25)
    axis.legend()
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    created.append(_finish(figure, figures_directory / "evaluation_return.png"))

    steps, current_values, target_values = _paired_series(
        rows, "q_current_mean", "q_target_current_mean"
    )
    if steps:
        figure, (value_axis, gap_axis) = plt.subplots(
            2,
            1,
            figsize=(9, 7),
            sharex=True,
            gridspec_kw={"height_ratios": (2, 1)},
        )
        value_axis.plot(steps, current_values, label="Critic Q(s, a)")
        value_axis.plot(steps, target_values, label="Target critic Q(s, a)")
        value_axis.set_ylabel("Minibatch mean Q")
        value_axis.set_title("Critic and target-critic outputs on the same replay samples")
        value_axis.grid(alpha=0.25)
        value_axis.legend()
        value_axis.ticklabel_format(axis="y", style="plain", useOffset=False)

        gaps = [
            abs(current - target)
            for current, target in zip(current_values, target_values, strict=True)
        ]
        gap_axis.plot(steps, gaps, color="tab:red", label="Absolute mean-Q gap")
        gap_axis.set_xlabel("Environment step")
        gap_axis.set_ylabel("Absolute gap")
        gap_axis.grid(alpha=0.25)
        gap_axis.legend()
        gap_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        created.append(_finish(figure, figures_directory / "q_output_comparison.png"))

    current_delta_steps, current_deltas = _linear_combination_series(
        rows,
        (("q_target_current_mean", 1.0), ("q_current_mean", -1.0)),
    )
    next_delta_steps, next_deltas = _linear_combination_series(
        rows,
        (("q_target_next_mean", 1.0), ("q_current_next_mean", -1.0)),
    )
    if current_delta_steps and next_delta_steps:
        figure, (current_axis, next_axis) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        current_axis.plot(
            current_delta_steps,
            current_deltas,
            color="tab:purple",
            label=r"$\Delta = Q'(s,a)-Q(s,a)$",
        )
        current_axis.set_ylabel("Mean Q difference")
        current_axis.set_title("Current-step target-minus-online Q")
        current_axis.grid(alpha=0.25)
        current_axis.legend()
        current_axis.ticklabel_format(axis="y", style="plain", useOffset=False)

        next_axis.plot(
            next_delta_steps,
            next_deltas,
            color="tab:brown",
            label=r"$\Delta_{+}=Q'(s',\mu(s'))-Q(s',\mu(s'))$",
        )
        next_axis.set_xlabel("Environment step")
        next_axis.set_ylabel("Mean Q difference")
        next_axis.set_title("Next-step target-minus-online Q")
        next_axis.grid(alpha=0.25)
        next_axis.legend()
        next_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        figure.suptitle("Target-minus-online Q diagnostics (raw; no absolute value)")
        created.append(_finish(figure, figures_directory / "q_differences.png"))

    critic_delta_steps, critic_deltas = _linear_combination_series(
        rows,
        (
            ("reward_mean", 1.0),
            ("q_current_next_mean", 1.0),
            ("q_current_mean", -1.0),
        ),
    )
    target_delta_steps, target_deltas = _linear_combination_series(
        rows,
        (
            ("reward_mean", 1.0),
            ("q_target_next_mean", 1.0),
            ("q_target_current_mean", -1.0),
        ),
    )
    if critic_delta_steps and target_delta_steps:
        figure, (critic_axis, target_axis) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        critic_axis.plot(
            critic_delta_steps,
            critic_deltas,
            color="tab:blue",
            label=r"$\delta_c=r+Q(s',\mu(s'))-Q(s,a)$",
        )
        critic_axis.set_ylabel("Mean delta")
        critic_axis.set_title("Online critic temporal difference")
        critic_axis.grid(alpha=0.25)
        critic_axis.legend()
        critic_axis.ticklabel_format(axis="y", style="plain", useOffset=False)

        target_axis.plot(
            target_delta_steps,
            target_deltas,
            color="tab:orange",
            label=r"$\delta_t=r+Q'(s',\mu(s'))-Q'(s,a)$",
        )
        target_axis.set_xlabel("Environment step")
        target_axis.set_ylabel("Mean delta")
        target_axis.set_title("Target critic temporal difference")
        target_axis.grid(alpha=0.25)
        target_axis.legend()
        target_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        figure.suptitle("Reward-plus-next-minus-current Q diagnostics (no gamma or mask)")
        created.append(_finish(figure, figures_directory / "q_temporal_differences.png"))

    noise_steps, parameter_stds = _series(rows, "exploration_parameter_noise_std")
    if noise_steps:
        figure, (scale_axis, distance_axis) = plt.subplots(
            2,
            1,
            figsize=(9, 7),
            sharex=True,
        )
        scale_axis.plot(
            noise_steps,
            parameter_stds,
            color="tab:blue",
            label="parameter perturbation std",
        )
        scale_axis.set_ylabel("Parameter std")
        scale_axis.set_title("Adaptive parameter-noise scale")
        scale_axis.grid(alpha=0.25)
        scale_axis.legend()
        scale_axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)

        distance_steps, distances, targets = _paired_series(
            rows,
            "exploration_action_distance",
            "exploration_action_distance_target",
        )
        if distance_steps:
            distance_axis.plot(
                distance_steps,
                distances,
                color="tab:orange",
                label="measured normalized action distance",
            )
            distance_axis.plot(
                distance_steps,
                targets,
                color="tab:green",
                linestyle="--",
                label="target action distance",
            )
        calibration_steps, calibration_distances = _series(
            rows,
            "exploration_calibration_action_distance",
        )
        if calibration_steps:
            distance_axis.plot(
                calibration_steps,
                calibration_distances,
                color="tab:purple",
                alpha=0.8,
                label="accepted pre-episode calibration distance",
            )
        distance_axis.set_xlabel("Environment step")
        distance_axis.set_ylabel("RMS distance / action scale")
        distance_axis.set_title("Behavior-versus-reference actor distance")
        distance_axis.grid(alpha=0.25)
        if distance_steps or calibration_steps:
            distance_axis.legend()
        created.append(_finish(figure, figures_directory / "exploration_noise.png"))

    gaussian_steps, gaussian_stds = _series(rows, "exploration_gaussian_std_fraction")
    if gaussian_steps:
        figure, (scale_axis, behavior_axis) = plt.subplots(
            2,
            1,
            figsize=(9, 7),
            sharex=True,
        )
        scale_axis.plot(
            gaussian_steps,
            gaussian_stds,
            color="tab:blue",
            label="configured Gaussian std / action scale",
        )
        scale_axis.set_ylabel("Std fraction")
        scale_axis.set_title("Scheduled Gaussian exploration scale")
        scale_axis.grid(alpha=0.25)
        scale_axis.legend()

        distance_steps, distances = _series(
            rows,
            "exploration_gaussian_action_distance",
        )
        clip_steps, clip_fractions = _series(
            rows,
            "exploration_gaussian_clip_fraction",
        )
        if distance_steps:
            behavior_axis.plot(
                distance_steps,
                distances,
                color="tab:orange",
                label="applied action RMS / action scale",
            )
        if clip_steps:
            behavior_axis.plot(
                clip_steps,
                clip_fractions,
                color="tab:red",
                alpha=0.8,
                label="clipped action fraction",
            )
        behavior_axis.set_xlabel("Environment step")
        behavior_axis.set_ylabel("Fraction")
        behavior_axis.set_title("Applied Gaussian exploration and action clipping")
        behavior_axis.grid(alpha=0.25)
        behavior_axis.legend()
        created.append(_finish(figure, figures_directory / "gaussian_exploration_noise.png"))
    return created


def generate_comparison_figures(
    run_groups: Mapping[str, Sequence[str | Path]],
    output_directory: str | Path,
    *,
    metrics: Sequence[str] = ("evaluation_return_mean",),
    show_individual_runs: bool = True,
) -> list[Path]:
    """Compare scalar metrics across algorithms, aggregating repeated runs by label.

    Each mapping key is an algorithm label. Its value is one or more run directories
    (or direct metrics.csv paths), normally representing different training seeds.
    Aggregation uses exact environment-step matches and shows mean plus/minus one
    population standard deviation when multiple runs contribute at a step.
    """
    if not run_groups:
        raise ValueError("run_groups must contain at least one algorithm")
    if not metrics:
        raise ValueError("metrics must contain at least one metric name")

    normalized: dict[str, list[tuple[Path, list[dict[str, str]]]]] = {}
    environments: set[str] = set()
    for label, runs in run_groups.items():
        if not label.strip():
            raise ValueError("comparison labels must be non-empty")
        if isinstance(runs, str | Path):
            raise TypeError(f"Runs for {label!r} must be a sequence, for example [run_path]")
        resolved_runs: list[tuple[Path, list[dict[str, str]]]] = []
        for run in runs:
            metrics_path = _metrics_path(run)
            if not metrics_path.is_file():
                raise FileNotFoundError(f"Metrics file does not exist: {metrics_path}")
            rows = read_metrics(metrics_path)
            if not rows:
                raise ValueError(f"Metrics file contains no rows: {metrics_path}")
            resolved_runs.append((metrics_path, rows))
            environment = _environment_id(run)
            if environment is not None:
                environments.add(environment)
        if not resolved_runs:
            raise ValueError(f"Algorithm {label!r} has no run directories")
        normalized[label] = resolved_runs

    if len(environments) > 1:
        names = ", ".join(sorted(environments))
        raise ValueError(f"Cannot compare runs from different environments: {names}")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for metric in metrics:
        figure, axis = plt.subplots(figsize=(10, 6))
        plotted = False
        for group_index, (label, runs) in enumerate(normalized.items()):
            by_step: defaultdict[float, list[float]] = defaultdict(list)
            run_series: list[tuple[list[float], list[float]]] = []
            for _, rows in runs:
                steps, values = _series(rows, metric)
                if not values:
                    continue
                plotted = True
                run_series.append((steps, values))
                for step, value in zip(steps, values, strict=True):
                    by_step[step].append(value)

            if not run_series:
                plt.close(figure)
                raise ValueError(f"Metric {metric!r} is absent from every {label!r} run")
            color = f"C{group_index % 10}"
            if show_individual_runs and len(run_series) > 1:
                for steps, values in run_series:
                    axis.plot(steps, values, color=color, alpha=0.18, linewidth=1)

            aggregate_steps = sorted(by_step)
            means = [fmean(by_step[step]) for step in aggregate_steps]
            run_count = len(run_series)
            suffix = f" mean ({run_count} runs)" if run_count > 1 else ""
            axis.plot(
                aggregate_steps,
                means,
                color=color,
                linewidth=2,
                marker="o" if metric == "evaluation_return_mean" else None,
                label=f"{label}{suffix}",
            )
            if run_count > 1:
                deviations = [
                    pstdev(by_step[step]) if len(by_step[step]) > 1 else math.nan
                    for step in aggregate_steps
                ]
                lower = [mean - std for mean, std in zip(means, deviations, strict=True)]
                upper = [mean + std for mean, std in zip(means, deviations, strict=True)]
                axis.fill_between(
                    aggregate_steps,
                    lower,
                    upper,
                    color=color,
                    alpha=0.2,
                )

        if not plotted:
            plt.close(figure)
            raise ValueError(f"Metric {metric!r} is absent from every selected run")
        ylabel, title = _comparison_axis_labels(metric)
        axis.set_xlabel("Environment step")
        axis.set_ylabel(ylabel)
        axis.set_title(f"{title} (raw values; no smoothing)")
        axis.grid(alpha=0.25)
        axis.legend()
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        filename = f"comparison_{metric}.png"
        created.append(_finish(figure, output_directory / filename))
    return created
