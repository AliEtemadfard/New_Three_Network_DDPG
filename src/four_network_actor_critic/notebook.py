"""Notebook-only progress, live plots and trusted saved-model playback."""

from __future__ import annotations

import csv
import html
import time
from pathlib import Path
from typing import Any

import torch
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

from three_network_ddpg.evaluation import PolicyPreview

from .config import ExperimentConfig
from .trainer import NETWORKS, Trainer


def training_dashboard(run_directory: str | Path):
    """Plot persisted metrics only; no evaluation, sampling, or model updates."""
    with (Path(run_directory) / "metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    panels = (
        ("Evaluation return", ("evaluation_return_mean", "target_actor_evaluation_return_mean")),
        ("Critic loss", ("critic_loss", "target_critic_loss")),
        ("Actor objective loss", ("actor_loss", "target_actor_loss")),
        ("Replay-action Q mean", ("critic_q_mean", "target_critic_q_mean")),
        ("Policy std before tanh", ("actor_policy_std_mean", "target_actor_policy_std_mean")),
        (
            "Deterministic action saturation",
            ("actor_action_saturation_fraction", "target_actor_action_saturation_fraction"),
        ),
    )
    memory = bool(rows and "actor_action_step_rms" in rows[0])
    if memory:
        panels = tuple(
            (
                (
                    "Collection noise (normalized action units)",
                    ("actor_exploration_std", "target_actor_exploration_std"),
                )
                if title == "Policy std before tanh"
                else (title, keys)
                for title, keys in panels
            )
        )
        panels += (
            (
                "Policy action change per update (RMS)",
                ("actor_action_step_rms", "target_actor_action_step_rms"),
            ),
            (
                "Cached and live bootstrap values",
                (
                    "critic_reference_mean",
                    "critic_live_bootstrap_mean",
                    "target_critic_reference_mean",
                    "target_critic_live_bootstrap_mean",
                ),
            ),
        )
    fig, axes = plt.subplots(4 if memory else 3, 2, figsize=(12, 13 if memory else 10))
    for ax, (title, keys) in zip(axes.flat, panels, strict=True):
        for key in keys:
            points = [(int(r["environment_step"]), float(r[key])) for r in rows if r.get(key)]
            if points:
                ax.plot(*zip(*points, strict=True), label=key, linewidth=1.5)
        ax.set(title=title, xlabel="Environment steps")
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend(fontsize=7)
        if title == "Critic loss" and ax.lines:
            ax.set_yscale("symlog", linthresh=0.001)
        if title == "Deterministic action saturation":
            ax.set_ylim(0, 1)
    fig.tight_layout()
    return fig


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--:--"
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class NotebookTrainingMonitor:
    """Update one progress display and one plot display, without output flooding."""

    def __init__(self, *, plot_frequency: int = 50000) -> None:
        if type(plot_frequency) is not int or plot_frequency <= 0:
            raise ValueError("plot_frequency must be a positive integer")
        self.plot_frequency = plot_frequency
        self._progress_handle = None
        self._plot_handle = None
        self._last_plot_step: int | None = None
        self._start_step: int | None = None
        self._started_at = time.perf_counter()

    def __call__(self, event: dict[str, Any]) -> None:
        from IPython.display import HTML, display

        step, total = (event["environment_step"], event["total_environment_steps"])
        if self._start_step is None:
            self._start_step = step
            self._started_at = time.perf_counter()
        elapsed = time.perf_counter() - self._started_at
        rate = (step - self._start_step) / elapsed if elapsed > 0 else 0
        eta = (total - step) / rate if rate > 0 else None
        metrics = event["latest_metrics"]
        returns = event["last_evaluation_returns"]
        mean = sum(returns) / len(returns) if returns else None
        best = event["best_evaluation_return_mean"]
        details = " | ".join(
            f"{name}: {metrics[name + '_loss']:.5g}"
            for name in NETWORKS
            if name + "_loss" in metrics
        )
        content = HTML(
            f'<progress value="{step}" max="{total}" style="width:100%"></progress>'
            f"<b>{step:,}/{total:,} ({100 * step / total:.1f}%)</b> | "
            f"updates: {event['update_step']:,} | {html.escape(event['status'])}<br>"
            f"Elapsed: {_duration(event['runtime_seconds'])} | ETA: {_duration(eta)} | "
            f"{rate:.1f} steps/s<br>"
            f"Main evaluation: {mean if mean is not None else 'pending'} | "
            f"Best: {best if best is not None else 'pending'}<br>"
            f"{html.escape(details)}<br><small>{html.escape(str(event['run_directory']))}</small>"
        )
        if self._progress_handle is None:
            self._progress_handle = display(content, display_id=True)
        else:
            self._progress_handle.update(content)
        if (
            self._last_plot_step is None
            or step - self._last_plot_step >= self.plot_frequency
            or event["finished"]
        ):
            fig = training_dashboard(event["run_directory"])
            try:
                if self._plot_handle is None:
                    self._plot_handle = display(fig, display_id=True)
                else:
                    self._plot_handle.update(fig)
            finally:
                plt.close(fig)
            self._last_plot_step = step


def load_trained_run(
    run_directory: str | Path,
    *,
    checkpoint: str | Path = "checkpoints/best.pt",
    device: str = "cpu",
) -> tuple[Trainer, dict[str, Any]]:
    """Load weights/config from a trusted local checkpoint for viewing, not resume."""
    run = Path(run_directory).resolve()
    selected = Path(checkpoint)
    path = selected.resolve() if selected.is_absolute() else (run / selected).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("checkpoint_format") != "four_network_actor_critic_v1":
        raise ValueError("Not a four-network checkpoint")
    config = ExperimentConfig.from_mapping({**payload["config"], "device": device})
    saved = payload["algorithm"]
    for key in ("algorithm_variant", "q_objective", "actor_objective"):
        if saved.get(key) != getattr(config, key):
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    if set(saved.get("networks", {})) != set(NETWORKS):
        raise ValueError("Checkpoint must contain exactly four networks")
    trainer = Trainer(config).build()
    algorithm, _ = trainer._require_build()
    algorithm.load_state_dict(saved)
    trainer._fresh = False
    return (
        trainer,
        {
            "run_directory": run,
            "checkpoint_path": path,
            "environment_step": payload["run_state"]["environment_step"],
            "best_evaluation_return_mean": payload["run_state"]["best_evaluation_return_mean"],
        },
    )


def preview_animation(preview: PolicyPreview, *, frame_stride: int = 5):
    """Return an embedded JS player; no ffmpeg install or video-file export needed."""
    from IPython.display import HTML

    if not preview.frames:
        raise ValueError("Preview has no frames")
    if type(frame_stride) is not int or frame_stride <= 0:
        raise ValueError("frame_stride must be a positive integer")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")
    artist = ax.imshow(preview.frames[0])

    def update(index):
        artist.set_data(preview.frames[index])
        return (artist,)

    fps = max(1.0, preview.suggested_fps / frame_stride)
    animation = FuncAnimation(
        fig, update, frames=len(preview.frames), interval=1000 / fps, blit=True
    )
    try:
        return HTML(animation.to_jshtml(fps=fps, default_mode="loop"))
    finally:
        plt.close(fig)
