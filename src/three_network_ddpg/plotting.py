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


def _generate_standard_ddpg_figures(
    rows: list[dict[str, str]], figures_directory: Path
) -> list[Path]:
    """Keep the conventional DDPG baseline plots separate from the new method."""
    created: list[Path] = []

    def plot_fields(
        filename: str,
        fields: tuple[tuple[str, str], ...],
        ylabel: str,
        title: str,
        *,
        zero: bool = False,
    ) -> None:
        figure, axis = plt.subplots(figsize=(10, 5))
        for field, label in fields:
            steps, values = _series(rows, field)
            if values:
                axis.plot(steps, values, label=label)
        if zero:
            axis.axhline(0.0, color="black", linewidth=1, alpha=0.45)
        axis.set_xlabel("Environment step")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
        created.append(_finish(figure, figures_directory / filename))

    plot_fields(
        "objective_components.png",
        (("critic_td_component", "Critic Bellman MSE"),),
        "Component",
        "Standard DDPG critic objective",
    )
    plot_fields(
        "network_objectives.png",
        (("critic_loss", "Critic loss"), ("actor_loss", "Actor loss")),
        "Loss",
        "Standard DDPG network objectives",
        zero=True,
    )
    plot_fields(
        "q_output_comparison.png",
        (
            ("q_current_mean", "Online Q current"),
            ("q_target_current_mean", "Target Q current"),
            ("q_current_next_mean", "Online Q next"),
            ("q_target_next_mean", "Target Q next"),
        ),
        "Mean Q",
        "Standard DDPG Q outputs",
        zero=True,
    )

    figure, axis = plt.subplots(figsize=(10, 5))
    steps, current_gap = _linear_combination_series(
        rows, (("q_target_current_mean", 1.0), ("q_current_mean", -1.0))
    )
    axis.plot(steps, current_gap, label="Target minus online Q (current)")
    steps, next_gap = _linear_combination_series(
        rows, (("q_target_next_mean", 1.0), ("q_current_next_mean", -1.0))
    )
    axis.plot(steps, next_gap, label="Target minus online Q (next)")
    axis.axhline(0.0, color="black", linewidth=1, alpha=0.45)
    axis.set(xlabel="Environment step", ylabel="Signed Q gap", title="Standard DDPG Q gaps")
    axis.grid(alpha=0.25)
    axis.legend()
    created.append(_finish(figure, figures_directory / "q_differences.png"))

    figure, axis = plt.subplots(figsize=(10, 5))
    steps, online_temporal = _linear_combination_series(
        rows,
        (("reward_mean", 1.0), ("q_current_next_mean", 1.0), ("q_current_mean", -1.0)),
    )
    axis.plot(steps, online_temporal, label="reward + online Q next - online Q current")
    steps, target_temporal = _linear_combination_series(
        rows,
        (("reward_mean", 1.0), ("q_target_next_mean", 1.0), ("q_target_current_mean", -1.0)),
    )
    axis.plot(steps, target_temporal, label="reward + target Q next - target Q current")
    axis.axhline(0.0, color="black", linewidth=1, alpha=0.45)
    axis.set(
        xlabel="Environment step",
        ylabel="Signed diagnostic",
        title="Standard DDPG temporal Q diagnostics",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    created.append(_finish(figure, figures_directory / "q_temporal_differences.png"))

    figure, axis = plt.subplots(figsize=(9, 5))
    steps, means = _series(rows, "evaluation_return_mean")
    _, deviations = _series(rows, "evaluation_return_std")
    axis.plot(steps, means, marker="o", label="Mean deterministic return")
    if len(deviations) == len(means):
        axis.fill_between(
            steps,
            [mean - std for mean, std in zip(means, deviations, strict=True)],
            [mean + std for mean, std in zip(means, deviations, strict=True)],
            alpha=0.2,
            label="+/- 1 population std",
        )
    axis.set(
        xlabel="Environment step",
        ylabel="Undiscounted episode return",
        title="Deterministic evaluation return",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    created.append(_finish(figure, figures_directory / "evaluation_return.png"))
    return created


def generate_figures(metrics_csv: str | Path, figures_directory: str | Path) -> list[Path]:
    """Plot the symmetric objectives, Q values, and held-out stability inequality."""
    rows = read_metrics(metrics_csv)
    if not rows:
        raise ValueError("metrics.csv contains no data rows")
    figures_directory = Path(figures_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)
    if _series(rows, "q_current_mean")[1] and not _series(rows, "critic_d_component")[1]:
        return _generate_standard_ddpg_figures(rows, figures_directory)
    for name in (
        "objective_components.png",
        "network_objectives.png",
        "q_output_comparison.png",
        "q_differences.png",
        "q_temporal_differences.png",
    ):
        (figures_directory / name).unlink(missing_ok=True)
    created: list[Path] = []

    def draw(
        axis: plt.Axes,
        fields: tuple[tuple[str, str], ...],
        ylabel: str,
        title: str,
        *,
        zero: bool = False,
    ) -> bool:
        plotted = False
        for field, label in fields:
            steps, values = _series(rows, field)
            if values:
                axis.plot(steps, values, label=label)
                plotted = True
        if zero:
            axis.axhline(0.0, color="black", linewidth=1, alpha=0.45)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.25)
        if plotted:
            axis.legend()
            axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
        return plotted

    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    draw(
        axes[0],
        (("critic_loss", "Critic training loss"), ("target_critic_loss", "Target training loss")),
        "Objective",
        "Semi-gradient training losses, including enabled regularizers",
    )
    draw(
        axes[1],
        (
            ("critic_d_component", "0.5 mean(D^2)"),
            ("critic_d_prime_component", "0.5 mean(D-prime^2)"),
        ),
        "Component",
        "Critic-batch terms",
    )
    draw(
        axes[2],
        (
            ("target_d_component", "0.5 mean(D^2)"),
            ("target_d_prime_component", "0.5 mean(D-prime^2)"),
        ),
        "Component",
        "Target-batch terms",
    )
    axes[-1].set_xlabel("Environment step")
    created.append(_finish(figure, figures_directory / "symmetric_objective_terms.png"))

    if any(value > 0 for value in _series(rows, "q_regularizer_coefficient_effective")[1]):
        figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        draw(
            axes[0],
            (("q_regularizer_coefficient_effective", "Shared beta(t)"),),
            "Coefficient",
            "RMS-Q regularizer schedule",
        )
        draw(
            axes[1],
            (("critic_q_rms", "Critic RMS Q"), ("target_q_rms", "Target RMS Q")),
            "RMS Q",
            "Q magnitudes on each training batch",
        )
        draw(
            axes[2],
            (
                ("critic_bellman_component", "Critic Bellman"),
                ("target_bellman_component", "Target Bellman"),
                ("critic_q_regularizer_component", "Critic beta RMS Q"),
                ("target_q_regularizer_component", "Target beta RMS Q"),
            ),
            "Loss component",
            "Bellman and RMS-Q regularizer contributions",
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "q_rms_regularization.png"))

    if _series(rows, "critic_q_entropy")[1] or _series(rows, "target_q_entropy")[1]:
        figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        draw(
            axes[0],
            (("critic_q_entropy", "Critic H"), ("target_q_entropy", "Target H")),
            "Entropy (nats)",
            "Boltzmann entropy over candidate actions within each state",
        )
        draw(
            axes[1],
            (
                ("critic_q_entropy_normalized", "Critic H / log(K)"),
                ("target_q_entropy_normalized", "Target H / log(K)"),
            ),
            "Normalized entropy",
            "Candidate-action entropy relative to its maximum",
        )
        draw(
            axes[2],
            (
                ("critic_bellman_component", "Critic Bellman term"),
                ("target_bellman_component", "Target Bellman term"),
                ("critic_q_entropy_component", "Critic -beta H"),
                ("target_q_entropy_component", "Target -beta H"),
            ),
            "Loss component",
            "Bellman and entropy contributions to training",
            zero=True,
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "q_action_entropy.png"))

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    draw(
        axes[0, 0],
        (("critic_d_mean", "D mean"), ("critic_d_prime_mean", "D-prime mean")),
        "Signed residual",
        "Critic batch: signed residuals",
        zero=True,
    )
    draw(
        axes[0, 1],
        (("target_d_mean", "D mean"), ("target_d_prime_mean", "D-prime mean")),
        "Signed residual",
        "Target batch: signed residuals",
        zero=True,
    )
    draw(
        axes[1, 0],
        (("critic_d_rms", "D RMS"), ("critic_d_prime_rms", "D-prime RMS")),
        "RMS residual",
        "Critic batch: residual magnitudes",
    )
    draw(
        axes[1, 1],
        (("target_d_rms", "D RMS"), ("target_d_prime_rms", "D-prime RMS")),
        "RMS residual",
        "Target batch: residual magnitudes",
    )
    axes[1, 0].set_xlabel("Environment step")
    axes[1, 1].set_xlabel("Environment step")
    created.append(_finish(figure, figures_directory / "symmetric_residuals.png"))

    for prefix, label in (("critic", "Critic batch"), ("target", "Target batch")):
        figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        draw(
            axes[0],
            (
                (f"{prefix}_q_critic_current_mean", "Critic Q current"),
                (f"{prefix}_q_target_current_mean", "Target Q current"),
            ),
            "Mean Q",
            f"{label}: current-state outputs",
            zero=True,
        )
        draw(
            axes[1],
            (
                (f"{prefix}_q_critic_next_mean", "Critic Q next"),
                (f"{prefix}_q_target_next_mean", "Target Q next"),
            ),
            "Mean Q",
            f"{label}: next-state policy outputs",
            zero=True,
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / f"{prefix}_batch_q_outputs.png"))

    residual_actor = bool(_series(rows, "actor_residual_mean")[1])
    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    draw(
        axes[0],
        (
            (
                ("actor_q_critic_next_mean", "Critic Q plus"),
                ("actor_q_target_next_mean", "Target Q plus"),
                ("actor_q_next_average_mean", "Mean Q plus"),
            )
            if residual_actor
            else (
                ("actor_q_critic_mean", "Critic Q"),
                ("actor_q_target_mean", "Target Q"),
                ("actor_q_average_mean", "Actor mean Q"),
                ("actor_objective_drive", "Conservative Actor drive"),
            )
        ),
        "Mean Q",
        "Actor next-state policy Q outputs" if residual_actor else "Actor objective inputs",
        zero=True,
    )
    draw(
        axes[1],
        (
            (
                ("actor_d_mean", "Mean D"),
                ("actor_d_prime_mean", "Mean D-prime"),
                ("actor_residual_mean", "Mean (D + D-prime) / 2"),
                ("actor_loss", "Actor loss (negative objective)"),
            )
            if residual_actor
            else (
                ("actor_loss", "Actor loss"),
                ("actor_q_gap_abs_mean", "Absolute Q gap"),
                ("actor_disagreement_penalty", "Weighted disagreement penalty"),
            )
        ),
        "Value",
        (
            "Actor signed residual objective"
            if residual_actor
            else "Actor loss and Q-network disagreement"
        ),
        zero=True,
    )
    draw(
        axes[2],
        (
            ("actor_action_abs_mean", "Mean absolute normalized action"),
            ("actor_action_saturation_fraction", "Fraction |action| > 0.95"),
            ("actor_action_dimension_std_min", "Minimum dimension std"),
        ),
        "Action statistic",
        "Actor saturation and across-state variation",
    )
    axes[-1].set_xlabel("Environment step")
    actor_figure = (
        "actor_mean_residual_objective.png" if residual_actor else "actor_mean_q_objective.png"
    )
    created.append(_finish(figure, figures_directory / actor_figure))

    if _series(rows, "actor_policy_std_mean")[1]:
        figure, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        draw(
            axes[0],
            (
                ("actor_policy_std_mean", "Mean std"),
                ("actor_policy_std_min", "Minimum std"),
                ("actor_policy_std_max", "Maximum std"),
            ),
            "Pre-tanh std",
            "Learned state-dependent exploration",
        )
        draw(
            axes[1],
            (("actor_policy_entropy_mc", "Sample estimate of -log pi"),),
            "Nats (action units)",
            "Squashed-policy entropy (differential entropy can be negative)",
            zero=True,
        )
        draw(
            axes[2],
            (
                ("actor_action_saturation_fraction", "Deterministic tanh(mean)"),
                ("actor_sample_saturation_fraction", "Sampled policy action"),
                ("actor_mean_tanh_slope", "Mean tanh derivative"),
            ),
            "Fraction / slope",
            "Mean-policy and sampled-action saturation",
        )
        draw(
            axes[3],
            (("actor_mean_abs_logit", "Mean absolute pre-tanh mean"),),
            "Absolute logit",
            "Mean-head saturation pressure",
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "stochastic_actor_exploration.png"))

    if _series(rows, "policy_entropy_alpha")[1]:
        figure, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        draw(
            axes[0],
            (("policy_entropy_alpha", "Alpha used by Actor and Q targets"),),
            "Temperature",
            "Automatic entropy temperature",
        )
        draw(
            axes[1],
            (
                ("actor_policy_entropy_mc", "Measured policy entropy"),
                ("policy_entropy_target", "Target entropy"),
            ),
            "Nats (action units)",
            "Entropy regulation",
            zero=True,
        )
        draw(
            axes[2],
            (
                ("actor_policy_lower_clamp_fraction", "At lower log-std bound"),
                ("actor_policy_upper_clamp_fraction", "At upper log-std bound"),
            ),
            "Fraction",
            "Log-std clipping diagnostics",
        )
        draw(
            axes[3],
            (("actor_std_head_gradient_norm", "Std-head gradient norm"),),
            "L2 norm",
            "Direct learning signal for state-dependent std",
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "policy_entropy_control.png"))
        figure, axis = plt.subplots(figsize=(10, 5))
        draw(
            axis,
            (
                ("evaluation_return_mean", "Deterministic evaluation"),
                ("stochastic_evaluation_return_mean", "Stochastic evaluation"),
            ),
            "Episode return",
            "Evaluation with and without policy sampling",
        )
        axis.set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "policy_evaluation_modes.png"))

    figure, axis = plt.subplots(figsize=(10, 5))
    draw(
        axis,
        (
            ("critic_gradient_norm", "Critic"),
            ("target_critic_gradient_norm", "Target Critic"),
            ("actor_gradient_norm", "Actor"),
        ),
        "L2 gradient norm",
        "Network gradient norms",
    )
    axis.set_xlabel("Environment step")
    created.append(_finish(figure, figures_directory / "gradient_norms.png"))

    if _series(rows, "stability_predicted_sgd_delta")[1]:
        figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        draw(
            axes[0],
            (
                ("stability_critic_descent", "Critic descent"),
                ("stability_target_descent", "Target descent"),
                ("stability_actor_pressure", "Actor pressure"),
            ),
            "First-order term",
            "Held-out board-inequality terms",
            zero=True,
        )
        draw(
            axes[1],
            (
                ("stability_predicted_sgd_delta", "Predicted delta J"),
                ("stability_sgd_margin", "Margin"),
            ),
            "Delta J",
            "Raw-gradient inequality",
            zero=True,
        )
        draw(
            axes[2],
            (("stability_sgd_condition_satisfied", "Condition satisfied"),),
            "0 or 1",
            "Inequality indicator",
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "stability_inequality.png"))

        figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        draw(
            axes[0],
            (
                ("stability_objective_before", "J before"),
                ("stability_objective_after", "J after"),
            ),
            "Held-out J",
            "Diagnostic objective around the actual Adam update",
        )
        draw(
            axes[1],
            (
                ("stability_predicted_sgd_delta", "Raw-SGD prediction"),
                ("stability_predicted_adam_delta", "Adam first-order prediction"),
                ("stability_actual_delta", "Measured delta J"),
            ),
            "Delta J",
            "Predicted versus measured change",
            zero=True,
        )
        draw(
            axes[2],
            (
                ("stability_adam_critic_contribution", "Critic"),
                ("stability_adam_target_contribution", "Target"),
                ("stability_adam_actor_contribution", "Actor"),
            ),
            "Directional product",
            "Actual Adam-step contributions",
            zero=True,
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "stability_actual_vs_predicted.png"))

        figure, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        draw(
            axes[0],
            (
                ("stability_critic_alignment", "Critic"),
                ("stability_target_alignment", "Target"),
                ("stability_actor_alignment", "Actor"),
            ),
            "Gradient dot product",
            "Training alignment with held-out objective",
            zero=True,
        )
        draw(
            axes[1],
            (
                ("stability_critic_cosine", "Critic"),
                ("stability_target_cosine", "Target"),
                ("stability_actor_cosine", "Actor"),
            ),
            "Cosine",
            "Gradient-direction cosine similarity",
            zero=True,
        )
        draw(
            axes[2],
            (
                ("stability_critic_cosine_valid", "Critic cosine valid"),
                ("stability_target_cosine_valid", "Target cosine valid"),
                ("stability_actor_cosine_valid", "Actor cosine valid"),
            ),
            "0 or 1",
            "Cosine validity (zero gradient makes cosine undefined)",
        )
        draw(
            axes[3],
            (
                ("stability_required_shared_q_to_actor_ratio", "Required shared Q/Actor"),
                ("stability_current_critic_to_actor_ratio", "Current Critic/Actor"),
                ("stability_current_target_to_actor_ratio", "Current Target/Actor"),
            ),
            "Learning-rate ratio",
            "Required and current learning-rate ratios",
        )
        axes[-1].set_xlabel("Environment step")
        created.append(_finish(figure, figures_directory / "stability_alignment_and_ratios.png"))

    figure, axis = plt.subplots(figsize=(9, 5))
    steps, means = _series(rows, "evaluation_return_mean")
    _, deviations = _series(rows, "evaluation_return_std")
    axis.plot(steps, means, marker="o", label="Mean deterministic return")
    if len(deviations) == len(means):
        lower = [mean - std for mean, std in zip(means, deviations, strict=True)]
        upper = [mean + std for mean, std in zip(means, deviations, strict=True)]
        axis.fill_between(steps, lower, upper, alpha=0.2, label="+/- 1 population std")
    axis.set_xlabel("Environment step")
    axis.set_ylabel("Undiscounted episode return")
    axis.set_title("Deterministic evaluation return")
    axis.grid(alpha=0.25)
    axis.legend()
    created.append(_finish(figure, figures_directory / "evaluation_return.png"))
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
