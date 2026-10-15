"""Publication-readable plots regenerated directly from metrics.csv."""

from __future__ import annotations

import math
from pathlib import Path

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


def generate_figures(metrics_csv: str | Path, figures_directory: str | Path) -> list[Path]:
    """Create all required figures without rerunning training."""
    rows = read_metrics(metrics_csv)
    if not rows:
        raise ValueError("metrics.csv contains no data rows")
    figures_directory = Path(figures_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    component_fields = (
        ("critic_td_component", "Critic: TD component"),
        ("critic_agreement_component", "Critic: agreement component"),
        ("target_td_component", "Target critic: TD component"),
        ("target_consistency_component", "Target critic: consistency component"),
        ("target_value_component", "Target critic: value component"),
    )
    figure, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True)
    for axis, (field, title) in zip(axes.flat, component_fields, strict=False):
        steps, values = _series(rows, field)
        axis.plot(steps, values, label=field.replace("_", " "))
        axis.set_ylabel("Raw mean-reduced value")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
    axes.flat[-1].remove()
    for axis in axes[-1]:
        if axis in figure.axes:
            axis.set_xlabel("Environment step")
    figure.suptitle("Objective components (independent raw scales)")
    created.append(_finish(figure, figures_directory / "objective_components.png"))

    objective_fields = (
        ("actor_loss", "Actor objective"),
        ("critic_loss", "Critic loss"),
        ("target_critic_loss", "Target critic loss"),
    )
    figure, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for axis, (field, title) in zip(axes, objective_fields, strict=True):
        steps, values = _series(rows, field)
        axis.plot(steps, values, label=field.replace("_", " "))
        axis.set_ylabel("Mean-reduced value")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[-1].set_xlabel("Environment step")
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
    return created
