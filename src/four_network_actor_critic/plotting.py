"""Plots for the two policies and their independently trained critics."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def generate_figures(run_directory: Path) -> tuple[Path, ...]:
    with (run_directory / "metrics.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    specifications = (
        (
            "returns",
            "Deterministic evaluation return",
            ("evaluation_return_mean", "target_actor_evaluation_return_mean"),
        ),
        ("critic_losses", "Critic loss", ("critic_loss", "target_critic_loss")),
        ("actor_losses", "Actor objective loss", ("actor_loss", "target_actor_loss")),
        (
            "policy_std",
            "Policy standard deviation before tanh",
            ("actor_policy_std_mean", "target_actor_policy_std_mean"),
        ),
        (
            "saturation",
            "Fraction of deterministic actions with |a_normalized| > 0.95",
            ("actor_action_saturation_fraction", "target_actor_action_saturation_fraction"),
        ),
        (
            "gradient_norms",
            "Gradient norms",
            tuple(
                f"{n}_gradient_norm" for n in ("critic", "target_critic", "actor", "target_actor")
            ),
        ),
        ("q_values", "Replay-action Q mean", ("critic_q_mean", "target_critic_q_mean")),
    )
    if rows and "actor_action_step_rms" in rows[0]:
        specifications = tuple(
            (
                (
                    "exploration_noise",
                    "Collection noise (normalized action units)",
                    ("actor_exploration_std", "target_actor_exploration_std"),
                )
                if name == "policy_std"
                else (name, title, keys)
                for name, title, keys in specifications
            )
        )
        specifications += (
            (
                "action_step",
                "Accepted policy action change (RMS)",
                ("actor_action_step_rms", "target_actor_action_step_rms"),
            ),
            (
                "bootstrap_memory",
                "Cached and live own-policy bootstrap values",
                (
                    "critic_reference_mean",
                    "critic_live_bootstrap_mean",
                    "target_critic_reference_mean",
                    "target_critic_live_bootstrap_mean",
                ),
            ),
        )
    paths = []
    for name, title, keys in specifications:
        fig, ax = plt.subplots(figsize=(8, 4))
        for key in keys:
            data = [
                (float(row["environment_step"]), float(row[key]))
                for row in rows
                if row.get(key) not in (None, "")
            ]
            if data:
                ax.plot(*zip(*data, strict=True), label=key)
        ax.set(xlabel="Environment steps", title=title)
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend(fontsize=8)
        fig.tight_layout()
        destination = run_directory / "figures" / f"{name}.png"
        fig.savefig(destination, dpi=140)
        plt.close(fig)
        paths.append(destination)
    return tuple(paths)
