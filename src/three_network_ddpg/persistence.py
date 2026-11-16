"""Predictable run directories and atomic final artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .config import ExperimentConfig


def create_run_directory(config: ExperimentConfig) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{timestamp}_seed-{config.training_seed}"
    run_directory = Path(config.output_root) / config.experiment_name / run_id
    (run_directory / "figures").mkdir(parents=True, exist_ok=False)
    (run_directory / "checkpoints").mkdir()
    return run_directory


def latest_run_directory(config: ExperimentConfig) -> Path:
    """Return the newest run for this experiment that has a resumable checkpoint."""
    experiment_directory = Path(config.output_root) / config.experiment_name
    candidates = (
        sorted(
            (
                path
                for path in experiment_directory.iterdir()
                if path.is_dir() and (path / "checkpoints" / "last.pt").is_file()
            ),
            key=lambda path: path.name,
        )
        if experiment_directory.is_dir()
        else []
    )
    if not candidates:
        raise FileNotFoundError(
            f"No resumable run with checkpoints/last.pt under {experiment_directory}"
        )
    return candidates[-1]


def resolve_resume_paths(
    config: ExperimentConfig,
    run_directory: str | Path | None,
    checkpoint: str | Path | None,
) -> tuple[Path, Path]:
    """Resolve notebook-friendly run and checkpoint selections."""
    resolved_run = latest_run_directory(config) if run_directory is None else Path(run_directory)
    resolved_run = resolved_run.expanduser().resolve()
    if not resolved_run.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {resolved_run}")

    if checkpoint is None:
        resolved_checkpoint = resolved_run / "checkpoints" / "last.pt"
    else:
        selected = Path(checkpoint).expanduser()
        resolved_checkpoint = selected if selected.is_absolute() else resolved_run / selected
        resolved_checkpoint = resolved_checkpoint.resolve()
    if not resolved_checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {resolved_checkpoint}")
    return resolved_run, resolved_checkpoint


def load_run_config(run_directory: str | Path, *, device: str | None = None) -> ExperimentConfig:
    """Load the resolved configuration saved with one run."""
    path = Path(run_directory).expanduser().resolve() / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run configuration does not exist: {path}")
    with path.open(encoding="utf-8") as file:
        values = json.load(file)
    values.pop("resolved_device", None)
    if device is not None:
        values["device"] = device
    return ExperimentConfig.from_mapping(values)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def atomic_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
