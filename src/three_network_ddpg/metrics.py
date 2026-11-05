"""Incremental scalar-metric storage."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

METRIC_FIELDS = (
    "environment_step",
    "update_step",
    "critic_updates",
    "target_critic_updates",
    "actor_updates",
    "evaluation_return_mean",
    "evaluation_return_std",
    "actor_loss",
    "critic_loss",
    "target_critic_loss",
    "critic_td_component",
    # REMOVED CRITIC AGREEMENT TERM:
    # "critic_agreement_component",
    "critic_value_component",
    "critic_value_coefficient_effective",
    "target_consistency_coefficient_effective",
    "target_td_component",
    "target_consistency_component",
    "target_value_component",
    "reward_mean",
    "q_current_mean",
    "q_current_abs_mean",
    "q_target_current_mean",
    "q_current_next_mean",
    "q_target_next_mean",
    "actor_gradient_norm",
    "critic_gradient_norm",
    "target_critic_gradient_norm",
    "exploration_gaussian_std_fraction",
    "exploration_gaussian_action_distance",
    "exploration_gaussian_clip_fraction",
    "exploration_parameter_noise_std",
    "exploration_action_distance",
    "exploration_action_distance_target",
    "exploration_calibration_action_distance",
    "exploration_resample_attempts",
    "lr_stability_lyapunov",
    "lr_stability_actor_term",
    "lr_stability_critic_term",
    "lr_stability_target_term",
    "lr_stability_descent_term",
    "lr_stability_required_alpha",
    "lr_stability_required_alpha_valid",
    "lr_stability_critic_alpha",
    "lr_stability_target_alpha",
    "lr_stability_inequality_value",
    "lr_stability_margin",
    "lr_stability_condition_satisfied",
    "replay_size",
    "status",
)


class MetricsWriter:
    """Append and flush each row so interrupted runs retain valid CSV data."""

    def __init__(self, path: Path, *, append: bool = False) -> None:
        self.path = path
        if append and path.exists() and path.stat().st_size > 0:
            self._upgrade_schema(path)
        needs_header = not append or not path.exists() or path.stat().st_size == 0
        self._file = path.open("a" if append else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=METRIC_FIELDS)
        if needs_header:
            self._writer.writeheader()
        self._file.flush()

    @staticmethod
    def _upgrade_schema(path: Path) -> None:
        """Atomically add newly introduced metric columns to an older CSV."""
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            existing_fields = tuple(reader.fieldnames or ())
            if existing_fields == METRIC_FIELDS:
                return
            # Older runs may contain the now-removed agreement metric. Drop it
            # during the atomic schema upgrade instead of blocking resume.
            retired_fields = {"critic_agreement_component"}
            unknown_fields = set(existing_fields).difference(METRIC_FIELDS, retired_fields)
            if unknown_fields:
                names = ", ".join(sorted(unknown_fields))
                raise ValueError(f"Cannot migrate metrics.csv with unknown fields: {names}")
            rows = list(reader)

        temporary_path = path.with_name(f".{path.name}.schema.tmp")
        try:
            with temporary_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
                writer.writeheader()
                for row in rows:
                    writer.writerow({field: row.get(field, "") for field in METRIC_FIELDS})
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def append(self, values: dict[str, Any]) -> None:
        row = {field: values.get(field, "") for field in METRIC_FIELDS}
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> MetricsWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def all_finite(values: dict[str, Any]) -> bool:
    for value in values.values():
        if isinstance(value, float) and not math.isfinite(value):
            return False
    return True


def read_metrics(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def append_metric_row(path: str | Path, values: dict[str, Any]) -> None:
    """Append one row to an existing metrics file, primarily for failure status."""
    path = Path(path)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow({field: values.get(field, "") for field in METRIC_FIELDS})
        file.flush()
